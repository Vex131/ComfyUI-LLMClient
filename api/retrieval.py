"""Opt-in external retrieval endpoints.

No model or persistence objects are created on module import.
"""
import asyncio
import concurrent.futures
import contextvars
import functools
import json
import math
import sqlite3
import tempfile
import threading
import time
import uuid
from pathlib import Path

from aiohttp import web

from ..core.security import credstore
from ..services import documents

_MAX_BODY = 1024 * 1024
_MAX_INPUTS = 128
_UPLOAD_SLOTS = threading.BoundedSemaphore(4)
_REQUEST_SLOTS = threading.BoundedSemaphore(16)
_IO_LOCK = threading.Lock()
_IO_EXECUTOR = None
_IO_SLOTS = threading.BoundedSemaphore(16)
_ENGINE_LOCK = threading.Lock()
_ENGINE_STATE = None
_JOB_SLOTS = threading.BoundedSemaphore(8)
_JOB_TASKS = set()
_STORAGE_LOCATION = contextvars.ContextVar("llm_retrieval_storage", default=None)


async def _io_task(function, *args):
    # Inference has its own single CPU worker. Keeping bounded metadata I/O
    # separate lets clients inspect and cancel jobs while inference is running.
    global _IO_EXECUTOR
    if not _IO_SLOTS.acquire(blocking=False):
        raise RuntimeError("Service busy.")
    try:
        with _IO_LOCK:
            if _IO_EXECUTOR is None:
                _IO_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
                    max_workers=2, thread_name_prefix="llm-retrieval-io")
            context = contextvars.copy_context()
            future = _IO_EXECUTOR.submit(context.run, functools.partial(function, *args))
    except BaseException:
        _IO_SLOTS.release()
        raise
    future.add_done_callback(lambda _: _IO_SLOTS.release())
    return await asyncio.wrap_future(future)


def _registry(config):
    from ..services.retrieval.models import DEFAULT_REGISTRY
    from ..services.retrieval.multimodal import MEDIA_PROFILES
    registry = DEFAULT_REGISTRY
    registry.profiles.update(MEDIA_PROFILES)
    return registry.refresh(root=documents.model_root().parent)


def _authenticate(authorization, permission):
    from ..services.retrieval import provider
    config = provider.load_config()
    if permission == "discovery":
        # A caller with any enabled operation may inspect read-only metadata.
        for grant in ("inference", "collections", "admin"):
            owner = provider.authenticate(config, authorization, credstore.get_secret, grant)
            if owner is not None:
                return config, owner
        return config, None
    return config, provider.authenticate(config, authorization, credstore.get_secret, permission)


async def _admit(request, permission):
    try:
        config, owner = await _io_task(
            _authenticate, request.headers.get("Authorization"), permission)
    except RuntimeError:
        raise web.HTTPServiceUnavailable(text="Service busy.")
    if not config["enabled"]:
        raise web.HTTPNotFound()
    if owner is None:
        raise web.HTTPUnauthorized(headers={"WWW-Authenticate": "Bearer"})
    location = request.query.get("storage")
    if location is not None:
        # Only stable operator-approved IDs, never request-supplied paths.
        if (not location or len(location) > 64
                or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for c in location)
                or location in (".", "..")):
            raise web.HTTPBadRequest(text="Invalid storage location ID.")
        try:
            from ..services.retrieval.storage_policy import resolve_storage
            await _io_task(resolve_storage, location)
        except (ValueError, OSError):
            raise web.HTTPBadRequest(text="Storage location is unavailable or not approved.")
    _STORAGE_LOCATION.set(location)
    return config, owner


async def _body(request):
    if request.content_type != "application/json":
        raise web.HTTPUnsupportedMediaType()
    if request.content_length is not None and request.content_length > _MAX_BODY:
        raise web.HTTPRequestEntityTooLarge(max_size=_MAX_BODY, actual_size=request.content_length)
    data = bytearray()
    async for part in request.content.iter_chunked(65536):
        data.extend(part)
        if len(data) > _MAX_BODY:
            raise web.HTTPRequestEntityTooLarge(max_size=_MAX_BODY, actual_size=len(data))
    try:
        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("Duplicate field.")
                result[key] = value
            return result
        def reject_constant(_):
            raise ValueError("Non-finite number.")
        result = json.loads(data, object_pairs_hook=unique_object, parse_constant=reject_constant)
        pending = [(result, 0)]
        count = 0
        while pending:
            value, depth = pending.pop()
            count += 1
            if depth > 32 or count > 10000:
                raise ValueError("JSON structure is too large.")
            if isinstance(value, str):
                value.encode("utf-8")
            elif isinstance(value, dict):
                pending.extend((item, depth + 1) for pair in value.items() for item in pair)
            elif isinstance(value, list):
                pending.extend((item, depth + 1) for item in value)
    except (ValueError, UnicodeError, RecursionError):
        raise web.HTTPBadRequest(text="Invalid JSON.")
    if not isinstance(result, dict):
        raise web.HTTPBadRequest(text="Expected a JSON object.")
    return result


def _schema(body, required, optional=()):
    if not required <= body.keys() or set(body) - required - set(optional):
        raise web.HTTPBadRequest(text="Invalid request fields.")


def _execution_config(value):
    """Only request-scoped execution selectors, never operator policy or paths."""
    if (not isinstance(value, dict) or set(value) - {"device", "precision", "execution_profile"}
            or any(not isinstance(item, str) or not item or len(item) > 128
                   for item in value.values())):
        raise web.HTTPBadRequest(text="Invalid execution config; use device, precision or execution_profile.")
    return dict(value)


def _context_metadata(value):
    if not isinstance(value, dict):
        raise web.HTTPBadRequest(text="context must be a bounded metadata object.")
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError, RecursionError):
        raise web.HTTPBadRequest(text="Invalid context metadata.")
    if len(encoded) > 8192:
        raise web.HTTPBadRequest(text="context exceeds its byte limit.")
    return value


def _request_execution(provider_config, model, kind, options):
    from ..services.retrieval.settings import resolve_execution
    return resolve_execution(model, kind, options, external=True, provider_config=provider_config)


def _external_execution(function):
    @functools.wraps(function)
    def execute(*args, **kwargs):
        from ..services.retrieval.runtime import external_inference
        with external_inference():
            return function(*args, **kwargs)
    return execute


@_external_execution
def _inference(config, model, inputs, dimensions, cancel, execution=None):
    engine, _ = _engines(config)
    resolved = _request_execution(config, model, "embedding", execution or {})
    return engine.embed(
        model, inputs, purpose="raw", device=resolved["device"],
        dimensions=dimensions, cancel=cancel, config=resolved)


def _engines(config):
    global _ENGINE_STATE
    with _ENGINE_LOCK:
        registry = _registry(config)
        key = tuple((model, repr(registry.profiles.get(model)))
                    for model in config["models"])
        if _ENGINE_STATE is None or _ENGINE_STATE[0] != key:
            from ..services.retrieval.embeddings import EmbeddingEngine
            from ..services.retrieval.reranking import RerankingEngine
            _ENGINE_STATE = (key, EmbeddingEngine(registry=registry), RerankingEngine(registry=registry))
        return _ENGINE_STATE[1:]


def _validated_embeddings(result, model, count, dimensions):
    if not isinstance(result, dict) or result.get("model") != model:
        raise ValueError("Invalid model output.")
    data = result.get("data")
    if not isinstance(data, list) or len(data) != count:
        raise ValueError("Invalid embedding count.")
    output = []
    width = None
    for index, row in enumerate(data):
        if not isinstance(row, dict) or type(row.get("index")) is not int or row["index"] != index:
            raise ValueError("Invalid embedding indices.")
        vector = row.get("embedding")
        if not isinstance(vector, list) or not vector:
            raise ValueError("Invalid embedding.")
        if any(type(x) not in (float, int) or not math.isfinite(x) for x in vector):
            raise ValueError("Invalid embedding value.")
        if not any(vector):
            raise ValueError("Zero-norm embedding.")
        width = len(vector) if width is None else width
        if len(vector) != width or (dimensions is not None and width != dimensions):
            raise ValueError("Invalid embedding dimensions.")
        output.append({"object": "embedding", "index": index, "embedding": [float(x) for x in vector]})
    response = {"object": "list", "model": model, "data": output, "usage": result.get("usage", {})}
    for field in ("revision", "identity", "device", "execution_identity", "canonical_model",
                  "requested_device", "requested_precision", "actual_precision"):
        if isinstance(result.get(field), str) and len(result[field]) <= 256:
            response[field] = result[field]
    return response


async def embeddings(request):
    config, _ = await _admit(request, "inference")
    body = await _body(request)
    _schema(body, {"model", "input"}, {"dimensions", "encoding_format", "config"})
    execution = _execution_config(body["config"]) if "config" in body else None
    model, inputs = body["model"], body["input"]
    if not isinstance(model, str) or model not in config["models"]:
        raise web.HTTPBadRequest(text="Model is not enabled.")
    if isinstance(inputs, str):
        inputs = [inputs]
    if (not isinstance(inputs, list) or not inputs or len(inputs) > _MAX_INPUTS
            or any(not isinstance(x, str) or not x for x in inputs)):
        raise web.HTTPBadRequest(text="input must be a nonempty string or list of strings.")
    dimensions = body.get("dimensions")
    if dimensions is not None and (type(dimensions) is not int or dimensions <= 0 or dimensions > 65536):
        raise web.HTTPBadRequest(text="Invalid dimensions.")
    if body.get("encoding_format", "float") != "float":
        raise web.HTTPBadRequest(text="Only float encoding is supported.")
    cancelled = threading.Event()
    try:
        args = (config, model, inputs, dimensions, cancelled)
        result = await documents.run_cpu_task(_inference, *args, *(() if execution is None else (execution,)))
    except asyncio.CancelledError:
        cancelled.set()
        raise
    except ValueError:
        raise web.HTTPBadRequest(text="Model or input is unsupported.")
    except RuntimeError:
        raise web.HTTPServiceUnavailable(text="Inference unavailable or busy.")
    try:
        return web.json_response(_validated_embeddings(result, model, len(inputs), dimensions))
    except (ValueError, OverflowError):
        raise web.HTTPBadGateway(text="Invalid model output.")


@_external_execution
def _rerank(config, model, query, texts, top_n, cancel, instruction=None, execution=None, context=None):
    _, engine = _engines(config)
    resolved = _request_execution(config, model, "reranking", execution or {})
    options = {"config": resolved}
    if context is not None:
        options["context"] = context
    return engine.rerank(
        model, query, texts, top_n=top_n, device=resolved["device"],
        cancel=cancel, instruction=instruction, **options)


async def rerank(request):
    config, _ = await _admit(request, "inference")
    body = await _body(request)
    _schema(body, {"model", "query", "documents"}, {"top_n", "instruction", "config", "context"})
    execution = _execution_config(body["config"]) if "config" in body else None
    if "context" in body:
        _context_metadata(body["context"])
    model, query, texts = body["model"], body["query"], body["documents"]
    top_n = body.get("top_n")
    if not isinstance(model, str) or model not in config["models"]:
        raise web.HTTPBadRequest(text="Model is not enabled.")
    if (not isinstance(query, str) or not query or not isinstance(texts, list)
            or not texts or len(texts) > _MAX_INPUTS
            or any(not isinstance(text, str) or not text for text in texts)):
        raise web.HTTPBadRequest(text="Invalid reranking input.")
    if top_n is not None and (type(top_n) is not int or not 1 <= top_n <= len(texts)):
        raise web.HTTPBadRequest(text="Invalid top_n.")
    from ..services.retrieval.reranking import validate_instruction, RerankingInputError
    try:
        if "instruction" in body and body["instruction"] is None:
            raise RerankingInputError("instruction must be a nonempty string when supplied.")
        validate_instruction(body.get("instruction"))
    except RerankingInputError as exc:
        return web.json_response({"error": {"code": "invalid_reranking_input", "message": str(exc)}}, status=400)
    cancelled = threading.Event()
    try:
        args = (config, model, query, texts, top_n, cancelled, body.get("instruction"))
        extra = (execution, body.get("context")) if execution is not None or "context" in body else ()
        result = await documents.run_cpu_task(_rerank, *args, *extra)
    except asyncio.CancelledError:
        cancelled.set()
        raise
    except RerankingInputError as exc:
        return web.json_response({"error": {"code": "invalid_reranking_input", "message": str(exc)}}, status=400)
    except ValueError:
        raise web.HTTPBadRequest(text="Model or input is unsupported.")
    except RuntimeError:
        raise web.HTTPServiceUnavailable(text="Inference unavailable or busy.")
    rows = result.get("results") if isinstance(result, dict) and result.get("model") == model else None
    expected = top_n or len(texts)
    if not isinstance(rows, list) or len(rows) != expected:
        raise web.HTTPBadGateway(text="Invalid model output.")
    seen = set()
    previous = None
    for row in rows:
        score = row.get("relevance_score") if isinstance(row, dict) else None
        try:
            finite = type(score) in (int, float) and math.isfinite(score)
        except OverflowError:
            finite = False
        if (not isinstance(row, dict) or type(row.get("index")) is not int
                or not 0 <= row["index"] < len(texts) or row["index"] in seen
                or not finite):
            raise web.HTTPBadGateway(text="Invalid model output.")
        seen.add(row["index"])
        order = (-score, row["index"])
        if previous is not None and order < previous:
            raise web.HTTPBadGateway(text="Invalid model output.")
        previous = order
    response = {"model": model, "results": [
        {"index": row["index"], "relevance_score": float(row["relevance_score"])} for row in rows]}
    # Only documented metadata; never forward arbitrary backend objects or local paths.
    for field in ("canonical_model", "revision", "identity", "device", "requested_device",
                  "requested_precision", "actual_precision", "score_semantics", "execution_identity"):
        value = result.get(field)
        if value is None or isinstance(value, str) and len(value) <= 256:
            response[field] = value
    for field in ("instruction_supported", "custom_instruction_applied"):
        if type(result.get(field)) is bool:
            response[field] = result[field]
    for field, names in (("physical_device", ("name", "uuid")),
                         ("usage", ("input_tokens",)), ("timing", ("seconds", "inference_seconds")),
                         ("memory", ("free_bytes", "total_bytes", "allocated_bytes", "reserved_bytes",
                                     "peak_allocated_bytes", "peak_reserved_bytes"))):
        value = result.get(field)
        if isinstance(value, dict):
            safe = {}
            for name in names:
                entry = value.get(name)
                if entry is None or (field == "physical_device" and isinstance(entry, str) and len(entry) <= 256):
                    safe[name] = entry
                elif type(entry) in (int, float) and 0 <= entry < float("inf"):
                    safe[name] = entry
            response[field] = safe
        elif value is None:
            response[field] = None
    batches = result.get("batches")
    if isinstance(batches, list) and len(batches) <= len(texts) and all(
            isinstance(b, dict) and all(type(b.get(k)) is int and b[k] > 0
                                       for k in ("candidates", "padded_tokens")) for b in batches):
        response["batches"] = [{k: b[k] for k in ("candidates", "padded_tokens")} for b in batches]
    return web.json_response(response)


def _verification_config(value):
    allowed = {"profile", "instruction", "max_candidates", "context",
               "include_explanation", "accepted_classes", "evidence_policy"}
    if (not isinstance(value, dict) or set(value) - allowed
            or not isinstance(value.get("profile"), str) or not value["profile"].strip()
            or len(value["profile"]) > 128):
        raise web.HTTPBadRequest(text="Verification requires a named operator-approved profile.")
    maximum = value.get("max_candidates", 32)
    if type(maximum) is not int or not 1 <= maximum <= 32:
        raise web.HTTPBadRequest(text="Invalid verification candidate budget.")
    if value.get("evidence_policy", "classification") not in ("classification", "strict"):
        raise web.HTTPBadRequest(text="Invalid evidence policy.")
    from ..services.retrieval.settings import load_settings
    trusted = load_settings().get("verification", {})
    definition = trusted.get("profiles", {}).get(value["profile"])
    if not isinstance(definition, dict) or definition.get("external_enabled") is not True:
        raise web.HTTPBadRequest(text="Verification profile is not externally enabled.")
    ceiling = trusted.get("limits", {}).get("max_candidates", 32)
    if "max_candidates" in value and maximum > ceiling:
        raise web.HTTPBadRequest(text="Verification budget exceeds operator limit.")
    return {**value, "max_candidates": value.get("max_candidates", ceiling)}


async def _verify_evidence(query, candidates, options, cancel=None):
    from ..services.retrieval.verification import verify
    return await verify(query, candidates, options, cancel=cancel)


def _prepare_verification(query, candidates, options):
    from ..services.retrieval.verification import prepare_candidates
    return prepare_candidates(query, candidates, options)


def _transport_cancelled(request):
    transport = request.transport
    return lambda: transport is None or transport.is_closing() or request.transport is None


async def verify_evidence(request):
    """Standalone supplied-evidence assessment; no corpus or tools required."""
    await _admit(request, "inference")
    body = await _body(request)
    _schema(body, {"query", "candidates", "config"})
    options = _verification_config(body["config"])
    try:
        result = await _verify_evidence(body["query"], body["candidates"], options,
                                        cancel=_transport_cancelled(request))
    except ValueError:
        raise web.HTTPBadRequest(text="Invalid verification input or unavailable profile.")
    if result["status"] != "ok":
        return web.json_response(result, status=502 if result["status"] in ("malformed", "ungrounded") else 503)
    return web.json_response(result)


def _available_models(config):
    from dataclasses import asdict
    from ..services.retrieval.models import cached_model_identity, installation_status
    registry = _registry(config)
    ids = list(dict.fromkeys([*registry.profiles, *config["models"]]))
    result = []
    for model_id in ids:
        profile = registry.profiles.get(model_id)
        if profile is None:
            continue
        item = asdict(profile)
        path = item.pop("path", None)
        item.pop("devices", None)
        item["object"] = "model"
        item["installed"] = bool(path and installation_status(path, profile))
        item["externally_enabled"] = model_id in config["models"]
        item["revision"] = cached_model_identity(path) if item["installed"] and item["externally_enabled"] else None
        from ..services.retrieval.settings import resolve_execution
        default_execution = (resolve_execution(
            model_id, profile.kind, external=True, provider_config=config, admit=False)
            if item["externally_enabled"] else {"device": "CPU", "precision": "model-default"})
        item["requested_device"] = default_execution["device"]
        item["default_execution"] = default_execution
        item["supported_devices"] = ["CPU", "GPU"]
        item["devices"] = []
        if item["externally_enabled"]:
            for candidate_device in ("CPU", "GPU"):
                try:
                    resolve_execution(model_id, profile.kind, {"device": candidate_device},
                                      external=True, provider_config=config, admit=False)
                except ValueError:
                    continue
                item["devices"].append(candidate_device)
        if profile.backend in ("clip", "siglip", "clap", "whisper"):
            modalities = (["text", "audio"] if profile.backend == "clap" else
                          ["audio"] if profile.backend == "whisper" else ["text", "image"])
            item.update(input_modalities=modalities, query_modalities=modalities if profile.kind == "multimodal" else [],
                        roles=["audio_transcription"] if profile.kind == "transcription" else
                              ["audio_embedding", "text_audio_retrieval"] if profile.backend == "clap" else
                              ["image_embedding", "text_image_retrieval", "sampled_video_retrieval"],
                        embedding_space=profile.source or profile.id,
                        preprocessing="registered local processor; bounded PCM WAV/image/frame preparation",
                        native_temporal_video=False)
        else:
            item.update(input_modalities=["text"], query_modalities=["text"],
                         roles=["text_embedding"] if profile.kind == "embedding" else ["text_reranking"])
        if profile.kind == "reranking":
            from ..services.retrieval.settings import load_settings
            from ..services.retrieval.reranking import reranking_capabilities
            override = load_settings()["runtime"]["model_overrides"].get(model_id, {})
            item.update(reranking_capabilities(profile))
            item.update(configured_precision=default_execution["precision"],
                        configured_device=override.get("cuda_device", item["requested_device"]),
                        max_input_tokens=min(profile.max_tokens, override.get("max_input_tokens", 32768),
                                             override.get("max_batch_tokens", 8192)),
                        max_batch_size=override.get("max_batch_size", 4),
                        max_batch_tokens=override.get("max_batch_tokens", 8192),
                        identity=None,
                        identity_availability="actual precision and request instruction required")
        result.append(item)
    return result


def _configuration_capabilities():
    """Sanitized policy selectors, never secrets, filesystem roots or provider URLs."""
    from ..services.retrieval.settings import load_settings, discover_settings
    value = load_settings()
    runtime = value["runtime"]
    provenance = discover_settings()
    profiles = []
    for name, definition in runtime.get("execution_profiles", {}).items():
        profiles.append({"id": name, "externally_allowed": name in runtime.get("external_execution_profiles", []),
                        **{key: definition[key] for key in (
            "device", "precision") if key in definition},
            "availability": "validated_at_request", "inference_attested": False})
    verification = value.get("verification", {}).get("profiles", {})
    verification_limits = value.get("verification", {}).get("limits", {})
    retrieval_limits = value.get("retrieval", {}).get("limits", {})
    admission = {"concurrency": 1, "max_waiters": 4, "wait_seconds": 5}
    admission.update(value.get("verification", {}).get("admission", {}))
    return {
        "contract_version": "1",
        "source": provenance["source"],
        "retrieval_defaults": provenance["retrieval_defaults"],
        "retrieval_limits": provenance["retrieval_limits"],
        "execution_profiles": profiles,
        "execution_defaults": runtime.get("execution_defaults", {}),
        "model_defaults": runtime.get("model_defaults", {}),
        "request_fields": {
            "embeddings": ["config.device", "config.precision", "config.execution_profile"],
            "rerank": ["config.device", "config.precision", "config.execution_profile", "instruction", "context"],
            "search": ["config.embedding", "config.reranking", "config.retrieval", "config.verification"],
            "index": ["config.embedding", "config.retrieval.chunk_size", "config.retrieval.chunk_overlap"],
            "media_index": ["config.device", "config.execution_profile"],
            "media_search": ["config.device", "config.execution_profile"],
            "multimodal_embeddings": ["config.device", "config.execution_profile"],
        },
        "retrieval_methods": ["lexical", "semantic", "hybrid", "hybrid_rerank"],
        "effective_maxima": {
            "external_top_k": min(100, retrieval_limits.get("top_k", 1000)),
            "native_top_k": min(20, retrieval_limits.get("top_k", 1000)),
            "rerank_candidates": min(256, retrieval_limits.get("candidate_count", 1000),
                                     retrieval_limits.get("rerank_candidates", 256)),
        },
        "verification": {
            "implemented": True, "live_qualified": False, "modalities": ["text"],
            "profiles": [name for name, definition in verification.items()
                         if isinstance(definition, dict) and definition.get("external_enabled") is True],
            "max_candidates": verification_limits.get("max_candidates", 32),
            "max_candidate_bytes": verification_limits.get("candidate_bytes", 16384),
            "max_total_candidate_bytes": verification_limits.get("total_candidate_bytes", 65536),
            "context_bytes": verification_limits.get("context_bytes", 8192),
            "evidence_policies": ["classification", "strict"],
            "default_evidence_policy": "classification",
            "admission": admission,
            "failure_states": ["busy", "unavailable", "timeout", "failed", "malformed", "ungrounded"],
            "failure_is_rejection": False,
            "classifications": ["supporting", "contradictory", "contextual",
                                "topically_related", "unrelated", "ambiguous"],
        },
        "policy": {"external_gpu_mode": runtime["external_gpu_mode"],
                   "gpu_model_allowlist": runtime["external_gpu_models"],
                   "cross_process_gpu_lock": False, "request_persistence": True,
                   "request_persistence_scope": "index_job_effective_choices",
                   "query_and_verification_content_persisted": False},
    }


def _model_routing(config):
    from ..services.retrieval.settings import resolve_execution
    registry = _registry(config)
    return {model: resolve_execution(model, registry.profiles[model].kind, external=True,
                                     provider_config=config, admit=False)["device"]
            for model in config["models"] if model in registry.profiles}


async def models(request):
    config, _ = await _admit(request, "discovery")
    try:
        data = await documents.run_cpu_task(_available_models, config)
    except ValueError:
        raise web.HTTPServiceUnavailable(text="Retrieval configuration is invalid; validate operator settings.")
    except RuntimeError:
        raise web.HTTPServiceUnavailable(text="Service busy.")
    return web.json_response({"object": "list", "data": data})


async def capabilities(request):
    config, owner = await _admit(request, "discovery")
    from ..services.retrieval.runtime import device_capabilities
    try:
        routing = await _io_task(_model_routing, config)
    except ValueError:
        raise web.HTTPServiceUnavailable(text="Retrieval configuration is invalid; validate operator settings.")
    operations = config.get("operations", ("inference", "collections", "admin"))
    shared = config.get("auth_mode", "token") in ("anonymous", "proxy")
    grants = (config.get("permissions", ()) if shared else
              next((entry["permissions"] for entry in config["tokens"] if entry["owner"] == owner), ()))
    collections_enabled = "collections" in operations and "collections" in grants
    inference_enabled = "inference" in operations and "inference" in grants
    try:
        configuration = await _io_task(_configuration_capabilities)
    except ValueError:
        raise web.HTTPServiceUnavailable(text="Retrieval configuration is invalid; validate operator settings.")
    return web.json_response({"embeddings": inference_enabled, "rerank": inference_enabled,
                               "configuration": configuration,
                               "verification": inference_enabled and bool(configuration["verification"]["profiles"]),
                              "device": "operator_configured",
                              "devices": await _io_task(device_capabilities), "model_devices": routing,
                              "collections": collections_enabled, "index": collections_enabled and inference_enabled,
                              "search": collections_enabled, "jobs": collections_enabled,
                              "admin": "admin" in operations and "admin" in grants, "job_cancellation": "transactional",
                              "multimodal": {"input": ["text", "image", "audio"],
                                  "collections": ["text", "image", "sampled_video", "pcm_wav"],
                                  "native_temporal_video": False, "ocr": False, "caption_generation": False,
                                  "generation_attachment_dispatch": True,
                                  "native_agent_dispatch": {"image": "conditional", "sampled_video": "conditional",
                                                            "audio": False},
                                  "native_agent_dispatch_details": {
                                      "implemented": True,
                                      "available": "conditional",
                                      "requirements": ["native_agent", "include_media", "resolvable_evidence",
                                                       "provider_visual_compatibility"],
                                      "provider_compatible": "checked_per_request",
                                      "offline_verification": "fixture_only",
                                      "live_qualified": False},
                                  "external_generation_attachment_dispatch": False,
                                  "external_evidence": "references",
                                  "live_qualified": False},
                               "reranking": {"instruction_field": "instruction",
                                   "instruction_max_bytes": 4096, "instruction_max_tokens": 512,
                                   "precision_policy": "trusted operator; inspect models",
                                   "truncation": False, "inference_attested": False},
                               "limits": {"json_bytes": _MAX_BODY, "inputs": _MAX_INPUTS,
                                         "upload_bytes": documents.MAX_FILE_BYTES,
                                         "concurrent_uploads": 4, "concurrent_jobs": 8}})


def _runtime_status():
    with _ENGINE_LOCK:
        state = _ENGINE_STATE
    if state is None:
        from ..services.retrieval.runtime import SHARED_RUNTIME
        from ..services.retrieval.cache import SHARED_QUERY_CACHE
        engine = type("StatusView", (), {"runtime": SHARED_RUNTIME, "cache": SHARED_QUERY_CACHE})()
    else:
        engine = state[1]
    lock = getattr(engine.runtime, "_lock", None)
    acquired = lock is None or lock.acquire(blocking=False)
    if not acquired:
        runtime = {"busy": True}
    else:
        try:
            runtime = engine.runtime.stats()
        finally:
            if lock is not None:
                lock.release()
    return {"runtime": runtime, "cache": engine.cache.stats()}


async def status(request):
    config, _ = await _admit(request, "discovery")
    try:
        details = await _io_task(_runtime_status)
        details["configuration"] = await _io_task(_configuration_capabilities)
        routing = await _io_task(_model_routing, config)
    except ValueError:
        raise web.HTTPServiceUnavailable(text="Retrieval configuration is invalid; validate operator settings.")
    except RuntimeError:
        raise web.HTTPServiceUnavailable(text="Service busy.")
    from ..services.retrieval.runtime import device_capabilities
    from ..services.retrieval.storage_policy import resolve_storage
    import os
    location = _STORAGE_LOCATION.get()
    root = resolve_storage(location)
    storage_ready = root.is_dir() and os.access(root, os.R_OK | os.W_OK)
    return web.json_response({"status": "configured", "device": "operator_configured",
                              "devices": await _io_task(device_capabilities),
                               "model_devices": routing,
                              "storage": {"location": location or "default", "available": storage_ready,
                                          "initialized": (root / "collections.sqlite3").is_file()},
                              "inference_ready": "model-specific; inspect /models installation status",
                              **details})


def _store_call(method, *args):
    from ..services.retrieval.storage import RetrievalStore
    path = _data_path("retrieval.sqlite3")
    if method != "create_collection" and not path.is_file():
        if method == "list_collections":
            return []
        raise KeyError("collection not found")
    store = RetrievalStore(path)
    try:
        return getattr(store, method)(*args)
    finally:
        store.close()


def _data_path(name):
    from ..services.retrieval.native import storage_path
    location = _STORAGE_LOCATION.get()
    path = storage_path(location=location) if location is not None else storage_path()
    return path if name == "retrieval.sqlite3" else path.parent / name


def _job_connection(initialize=True):
    # Job state and active_build must share one SQLite transaction.
    path = _data_path("retrieval.sqlite3")
    if not initialize and not path.is_file():
        raise KeyError("job not found")
    db = sqlite3.connect(str(path), timeout=10)
    db.row_factory = sqlite3.Row
    exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='external_jobs'").fetchone()
    if exists is None and not initialize:
        db.close()
        raise KeyError("job not found")
    if exists is None:
        db.execute("""CREATE TABLE external_jobs (
        id TEXT PRIMARY KEY, owner TEXT NOT NULL, collection_id TEXT NOT NULL,
        model TEXT NOT NULL, state TEXT NOT NULL, cancel_requested INTEGER NOT NULL DEFAULT 0,
        created REAL NOT NULL, updated REAL NOT NULL, build_id TEXT, options TEXT)""")
    elif initialize:
        columns = {row[1] for row in db.execute("PRAGMA table_info(external_jobs)")}
        if "options" not in columns:
            db.execute("ALTER TABLE external_jobs ADD COLUMN options TEXT")
    return db


def _job_create(owner, collection_id, model, options=None):
    _store_call("get_collection", owner, collection_id)
    db = _job_connection()
    try:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM collections WHERE id=? AND owner=?",
                      (collection_id, owner)).fetchone() is None:
            raise KeyError("collection not found")
        count = db.execute("SELECT count(*) FROM external_jobs WHERE owner=?", (owner,)).fetchone()[0]
        if count >= 1000:
            # Reclaim only this owner's oldest terminal records, never live jobs.
            db.execute("""DELETE FROM external_jobs WHERE id IN (
                SELECT id FROM external_jobs WHERE owner=?
                AND state IN ('completed','cancelled','failed','interrupted')
                ORDER BY updated,id LIMIT ?)""", (owner, count - 999))
            count = db.execute("SELECT count(*) FROM external_jobs WHERE owner=?", (owner,)).fetchone()[0]
        if count >= 1000:
            raise ValueError("Job quota exceeded.")
        ident = uuid.uuid4().hex
        now = time.time()
        db.execute("INSERT INTO external_jobs "
                   "(id,owner,collection_id,model,state,cancel_requested,created,updated,build_id,options) "
                   "VALUES(?,?,?,?,?,0,?,?,NULL,?)",
                   (ident, owner, collection_id, model, "queued", now, now,
                    json.dumps(options or {})))
        db.commit()
        return ident
    finally:
        db.close()


def _job_options(owner, ident):
    db = _job_connection(initialize=False)
    try:
        columns = {row[1] for row in db.execute("PRAGMA table_info(external_jobs)")}
        if "options" not in columns:
            row = db.execute("SELECT id FROM external_jobs WHERE id=? AND owner=?", (ident, owner)).fetchone()
            if row is None:
                raise KeyError("job not found")
            return {}
        row = db.execute("SELECT options FROM external_jobs WHERE id=? AND owner=?", (ident, owner)).fetchone()
        if row is None:
            raise KeyError("job not found")
        return json.loads(row[0] or "{}")
    finally:
        db.close()


def _index_identity(config, model, execution):
    engine, _ = _engines(config)
    return engine.compatibility_identity(model, device=execution["device"], config=execution)


def _media_job_identity(config, model, operation):
    engine = _media_engine(config)
    if operation != "transcribe":
        return engine.compatibility_identity(model)
    from ..services.retrieval.models import model_identity, profile_identity
    profile = engine.registry.lookup(model)
    if profile.kind != "transcription" or profile.backend != "whisper":
        raise ValueError("Model is not a transcription model.")
    return profile_identity(model_identity(profile.path), profile,
                            {"media_policy": 1, "timestamps": True})


def _job_current_config(owner, model):
    from ..services.retrieval import provider
    config = provider.load_config()
    required = {"inference", "collections"}
    operations = set(config.get("operations", ("inference", "collections", "admin")))
    if config.get("auth_mode", "token") in ("anonymous", "proxy"):
        grants = set(config.get("permissions", ())) if owner == provider.SHARED_OWNER else set()
    else:
        grants = set(next((entry["permissions"] for entry in config.get("tokens", ())
                           if entry["owner"] == owner), ()))
    if (not config.get("enabled") or model not in config.get("models", ())
            or not required <= operations or not required <= grants):
        raise ValueError("Job authorization no longer permits indexing.")
    return config


def _job_read(owner, ident, cancel=False):
    db = _job_connection(initialize=False)
    try:
        if cancel:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""UPDATE external_jobs SET state='cancelled',cancel_requested=1,updated=?
                          WHERE id=? AND owner=? AND state IN ('queued','running')""",
                       (time.time(), ident, owner))
        row = db.execute("SELECT id,collection_id,model,state,cancel_requested,created,updated,build_id "
                         "FROM external_jobs WHERE id=? AND owner=?", (ident, owner)).fetchone()
        if row is None:
            raise KeyError("job not found")
        result = dict(row)
        if not cancel and result["state"] in ("queued", "running") and time.time() - result["updated"] > 3600:
            db.execute("""UPDATE external_jobs SET state='interrupted',updated=?
                          WHERE id=? AND owner=? AND state IN ('queued','running') AND updated<?""",
                       (time.time(), ident, owner, time.time() - 3600))
            db.commit()
            row = db.execute("SELECT id,collection_id,model,state,cancel_requested,created,updated,build_id "
                             "FROM external_jobs WHERE id=? AND owner=?", (ident, owner)).fetchone()
            result = dict(row)
        if cancel:
            db.commit()
        return result
    finally:
        db.close()


def _job_update(owner, ident, state, build_id=None):
    if state not in ("running", "failed"):
        raise ValueError("Invalid job transition.")
    db = _job_connection(initialize=False)
    try:
        allowed = ("queued",) if state == "running" else ("queued", "running")
        placeholders = ",".join("?" for _ in allowed)
        result = db.execute("UPDATE external_jobs SET state=?,updated=?,build_id=? "
                            "WHERE id=? AND owner=? AND state IN (" + placeholders + ")",
                            (state, time.time(), build_id, ident, owner, *allowed))
        db.commit()
        return bool(result.rowcount)
    finally:
        db.close()


def _job_touch(owner, ident):
    db = _job_connection(initialize=False)
    try:
        db.execute("UPDATE external_jobs SET updated=? WHERE id=? AND owner=? "
                   "AND state IN ('queued','running')", (time.time(), ident, owner))
        db.commit()
    finally:
        db.close()


@_external_execution
def _build_job(config, owner, ident, collection_id, model):
    from ..services.retrieval.indexing import build_index
    from ..services.retrieval.storage import RetrievalStore
    last_poll = None
    is_cancelled = False
    def cancelled():
        nonlocal last_poll, is_cancelled
        now = time.monotonic()
        if last_poll is None or now - last_poll >= .25:
            is_cancelled = _job_read(owner, ident)["state"] != "running"
            last_poll = now
        return is_cancelled
    if not _job_update(owner, ident, "running"):
        return
    try:
        if cancelled():
            return
        def publish_fence(store, build_id):
            current = _job_current_config(owner, model)
            current_execution = _request_execution(current, model, "embedding", resolved)
            current_retrieval = resolve_retrieval({
                key: retrieval[key] for key in ("chunk_size", "chunk_overlap")})
            if (current_execution != resolved
                    or execution_route_policy(model, current_execution) != route_policy
                    or any(current_retrieval[key] != retrieval[key]
                           for key in ("chunk_size", "chunk_overlap"))
                    or _index_identity(current, model, current_execution) != session_identity):
                raise ValueError("Index policy or model identity changed.")
            result = store.db.execute(
                """UPDATE external_jobs SET state='completed',updated=?,build_id=?
                   WHERE id=? AND owner=? AND collection_id=? AND state='running'
                   AND cancel_requested=0""",
                (time.time(), build_id, ident, owner, collection_id))
            if result.rowcount != 1:
                raise RuntimeError("Job cancelled or interrupted.")
        from ..services.retrieval.settings import resolve_retrieval, execution_route_policy
        choices = _job_options(owner, ident)
        config = _job_current_config(owner, model)
        retrieval = resolve_retrieval(choices.get("retrieval", {}))
        resolved = _request_execution(config, model, "embedding", choices.get("embedding", {}))
        route_policy = execution_route_policy(model, resolved)
        engine, _ = _engines(config)
        identity = choices.get("identity")
        if identity is not None and _index_identity(config, model, resolved) != identity:
            raise ValueError("Index model identity changed.")
        device = resolved["device"]
        with engine.session(model, device=device, purpose="document", cancel=cancelled,
                            config=resolved) as session:
            if identity is not None and session.identity != identity:
                raise ValueError("Index model identity changed.")
            session_identity = session.identity
            store = RetrievalStore(_data_path("retrieval.sqlite3"))
            try:
                build_id = build_index(store, owner, collection_id, session.embed, model, session.count,
                                       max_tokens=min(256, session.max_tokens), device=device,
                                        cancel=cancelled, model_revision=session.identity,
                                        target_chars=retrieval["chunk_size"], overlap_chars=retrieval["chunk_overlap"],
                                        before_publish=publish_fence)
            finally:
                store.close()
    except Exception:
        _job_update(owner, ident, "failed")


async def _run_job(config, owner, ident, collection_id, model):
    async def heartbeat():
        while True:
            await asyncio.sleep(30)
            await _io_task(_job_touch, owner, ident)
    pulse = asyncio.create_task(heartbeat())
    try:
        await documents.run_cpu_task(_build_job, config, owner, ident, collection_id, model)
    except Exception:
        await _io_task(_job_update, owner, ident, "failed")
    finally:
        pulse.cancel()
        try:
            await pulse
        except (asyncio.CancelledError, Exception):
            pass
        _JOB_SLOTS.release()


async def create_index(request):
    config, owner = await _admit(request, "collections")
    _, inference_owner = await _admit(request, "inference")
    if inference_owner != owner:
        raise web.HTTPUnauthorized(headers={"WWW-Authenticate": "Bearer"})
    body = await _body(request)
    _schema(body, {"model"}, {"config"})
    model = body["model"]
    if not isinstance(model, str) or model not in config["models"]:
        raise web.HTTPBadRequest(text="Model is not enabled.")
    try:
        from ..services.retrieval.settings import resolve_retrieval
        options = body.get("config", {})
        if not isinstance(options, dict) or set(options) - {"embedding", "retrieval"}:
            raise ValueError("Invalid index config.")
        execution = _execution_config(options.get("embedding", {}))
        retrieval = options.get("retrieval", {})
        if not isinstance(retrieval, dict) or set(retrieval) - {"chunk_size", "chunk_overlap"}:
            raise ValueError("Invalid index retrieval config.")
        effective = resolve_retrieval(retrieval)
        execution = _request_execution(config, model, "embedding", execution)
        identity = await _io_task(_index_identity, config, model, execution)
        options = {"embedding": execution, "retrieval": {
            key: effective[key] for key in ("chunk_size", "chunk_overlap")}, "identity": identity}
    except (ValueError, OSError):
        raise web.HTTPBadRequest(text="Invalid index configuration.")
    except RuntimeError:
        raise web.HTTPServiceUnavailable(text="Index model unavailable.")
    if not _JOB_SLOTS.acquire(blocking=False):
        raise web.HTTPServiceUnavailable(text="Job capacity exhausted.")
    try:
        ident = await _io_task(_job_create, owner, request.match_info["collection_id"], model, options)
    except KeyError:
        _JOB_SLOTS.release()
        raise web.HTTPNotFound()
    except ValueError:
        _JOB_SLOTS.release()
        raise web.HTTPBadRequest(text="Job quota exceeded.")
    except (RuntimeError, sqlite3.OperationalError):
        _JOB_SLOTS.release()
        raise web.HTTPServiceUnavailable(text="Service busy.")
    except BaseException:
        _JOB_SLOTS.release()
        raise
    task = asyncio.create_task(_run_job(config, owner, ident, request.match_info["collection_id"], model))
    _JOB_TASKS.add(task)
    def completed(done):
        _JOB_TASKS.discard(done)
        if not done.cancelled():
            done.exception()
    task.add_done_callback(completed)
    return web.json_response({"id": ident, "state": "queued"}, status=202)


async def job(request):
    _, owner = await _admit(request, "collections")
    try:
        result = await _io_task(_job_read, owner, request.match_info["job_id"],
                                request.method in ("DELETE", "POST"))
    except KeyError:
        raise web.HTTPNotFound()
    except (RuntimeError, sqlite3.OperationalError):
        raise web.HTTPServiceUnavailable(text="Service busy.")
    return web.json_response(result)


@_external_execution
def _search(config, owner, collection_id, body):
    from ..services.retrieval.search import search
    from ..services.retrieval.storage import RetrievalStore
    engine, reranker = _engines(config)
    path = _data_path("retrieval.sqlite3")
    if not path.is_file():
        raise KeyError("collection not found")
    store = RetrievalStore(path)
    try:
        store.db.execute("BEGIN")
        mode = body.get("mode", "hybrid")
        limit = body.get("limit", 5)
        filters = body.get("filters", {})
        kwargs = {name: body[name] for name in (
            "neighbors", "lexical_candidates", "semantic_candidates", "exact_phrase",
            "relevance_threshold", "context_bytes", "context_tokens", "passage_limit") if name in body}
        if "_candidate_count" in body:
            kwargs["candidate_limit"] = body["_candidate_count"]
        kwargs.update(filters)
        if body.get("_primary_only"):
            for field in ("neighbors", "context_bytes", "context_tokens", "passage_limit"):
                kwargs.pop(field, None)
            kwargs["primary_only"] = True
        execution = body.get("config", {}).get("embedding", {})
        resolved = (_request_execution(config, body["model"], "embedding", execution)
                    if body.get("model") else {"device": "CPU"})
        device = resolved["device"]
        embed_options = {"config": resolved}
        if "context_tokens" in body and not body.get("_primary_only"):
            model = body["model"]
            kwargs["token_count"] = lambda text: engine.token_count(
                model, [text], purpose="document", device=device, **embed_options)["counts"][0]
        if mode == "hybrid_rerank":
            def rank(query, texts):
                execution = body.get("config", {}).get("reranking", {})
                resolved = _request_execution(config, body["rerank_model"], "reranking", execution)
                device = resolved["device"]
                options = {"config": resolved}
                if "instruction" in body:
                    options["instruction"] = body["instruction"]
                if "context" in body:
                    options["context"] = body["context"]
                return reranker.rerank(
                    body["rerank_model"], query, texts, device=device, **options)
            kwargs["rerank"] = rank
            kwargs["rerank_candidates"] = body.get("rerank_candidates", max(limit, 40))
        collection = store.get_collection(owner, collection_id)
        source_diagnostics = {}
        text_available = bool(store.db.execute(
            "SELECT 1 FROM documents WHERE collection_id=? LIMIT 1", (collection_id,)).fetchone())
        if "media_queries" in body and not text_available:
            rows, build = [], None
        else:
            rows = search(store, owner, collection_id, body["query"],
                          mode="hybrid" if mode == "hybrid_rerank" else mode,
                           limit=limit, embed=functools.partial(engine.embed, **embed_options),
                           model=body.get("model"),
                          device=device, diagnostics=source_diagnostics, **kwargs)
            build = store.get_build(owner, collection_id, collection["active_build"])
        response = {"data": rows, "collection": {"id": collection_id, "revision": collection["revision"]},
                "index": ({"id": build["id"], "revision": build["revision"], "state": build["state"],
                           "ready": build["state"] == "ready" and build["revision"] == collection["revision"],
                           "coverage": build["coverage"]} if build else None),
                "source_coverage": source_diagnostics,
                "coverage": collection.get("extraction_coverage") or
                            "Top-k selection is not comprehensive document coverage."}
        if "media_queries" in body:
            from ..services.retrieval.evidence import select_evidence
            media_budget = body.get("context_bytes", 16000)
            media_rows = (_media_search(config, owner, collection_id, {
                "queries": body["media_queries"], "limit": min(limit, 16),
                "context_bytes": media_budget}, store=store) if media_budget >= 256 else [])
            selected = select_evidence(rows, media_rows, collection_id=collection_id, limit=limit,
                                       context_bytes=body.get("context_bytes", 16000),
                                       context_tokens=body.get("context_tokens"),
                                       token_count=kwargs.get("token_count"))
            response["data"] = selected["results"]
            response.update(media=selected["media"], evidence=selected["evidence"],
                            selection=selected["selection"])
        return response
    finally:
        store.close()


def _search_configuration(body):
    """Normalize additive search config; reject legacy/nested value conflicts."""
    result = dict(body)
    options = body.get("config", {})
    if not isinstance(options, dict) or set(options) - {"embedding", "reranking", "retrieval", "verification"}:
        raise web.HTTPBadRequest(text="Invalid search config.")
    for field in ("embedding", "reranking"):
        if field in options:
            _execution_config(options[field])
    requested = options.get("retrieval", {})
    mapping = {"retrieval": "mode", "top_k": "limit", "neighbor_count": "neighbors",
                "context_bytes": "context_bytes", "context_tokens": "context_tokens",
                "exact_phrase": "exact_phrase", "relevance_threshold": "relevance_threshold"}
    stages = ("lexical_candidates", "semantic_candidates", "rerank_candidates")
    if not isinstance(requested, dict) or set(requested) - set(mapping) - {"candidate_count", *stages}:
        raise web.HTTPBadRequest(text="Invalid retrieval config.")
    canonical = {}
    for key, legacy in mapping.items():
        if key in requested and legacy in body and requested[key] != body[legacy]:
            raise web.HTTPBadRequest(text="Conflicting retrieval fields: " + legacy)
        if key in requested or legacy in body:
            canonical[key] = requested.get(key, body.get(legacy))
    if "candidate_count" in requested:
        canonical["candidate_count"] = requested["candidate_count"]
    for key in stages:
        if key in requested and key in body and requested[key] != body[key]:
            raise web.HTTPBadRequest(text="Conflicting candidate fields.")
        if key in requested or key in body:
            canonical[key] = requested.get(key, body.get(key))
    # The pre-existing API default remains hybrid. Persistent defaults can
    # supply another method; explicit legacy and additive fields both win.
    from ..services.retrieval.settings import resolve_retrieval, load_settings
    trusted = load_settings().get("retrieval", {})
    trusted_defaults = trusted.get("defaults", {})
    if "retrieval" not in canonical and "retrieval" not in trusted_defaults:
        canonical["retrieval"] = "hybrid"
    resolved = resolve_retrieval(canonical)
    result["_candidate_count"] = resolved["candidate_count"]
    for key, legacy in mapping.items():
        if key in resolved and resolved[key] is not None and (
                key in requested or legacy in body or key in trusted_defaults
                or key in ("retrieval", "top_k", "neighbor_count", "context_bytes")):
            result[legacy] = resolved[key]
    for field in ("lexical_candidates", "semantic_candidates"):
        result[field] = resolved[field]
    if "context_tokens" not in result:
        if result.get("model"):
            result["context_tokens"] = resolved["context_tokens"]
        elif resolved["context_tokens"] and (
                "context_tokens" in trusted.get("limits", {})
                or "context_tokens" in trusted_defaults):
            raise ValueError("Configured token budget requires an embedding model.")
        else:
            # A zero token budget permits no text; absent an operator token
            # policy, retain a bounded byte-only lexical default.
            result["context_bytes"] = min(result["context_bytes"], resolved["context_tokens"])
    if result.get("mode") == "hybrid_rerank":
        result["rerank_candidates"] = resolved["rerank_candidates"]
    elif "rerank_candidates" in requested:
        raise web.HTTPBadRequest(text="Reranking options require hybrid_rerank.")
    return result


@_external_execution
def _finalize_verified(config, owner, collection_id, body, candidates, index_id, assessments=None):
    from ..services.retrieval.search import finalize_results
    from ..services.retrieval.storage import RetrievalStore
    store = RetrievalStore(_data_path("retrieval.sqlite3"))
    try:
        store.db.execute("BEGIN")
        options = {key: body[key] for key in ("context_bytes", "context_tokens", "passage_limit")
                   if key in body}
        if "context_tokens" in options:
            engine, _ = _engines(config)
            model = body["model"]
            execution = _request_execution(config, model, "embedding",
                                           body.get("config", {}).get("embedding", {}))
            options["token_count"] = lambda text: engine.token_count(
                model, [text], purpose="document", device=execution["device"],
                config=execution)["counts"][0]
        return finalize_results(store, owner, collection_id, candidates,
                                limit=body["limit"], neighbors=body.get("neighbors", 0),
                                index_id=index_id, assessments=assessments, **options)
    finally:
        store.close()


async def search_collection(request):
    config, owner = await _admit(request, "collections")
    body = await _body(request)
    _schema(body, {"query"}, {"model", "mode", "limit", "rerank_model", "rerank_candidates",
                             "filters", "neighbors", "lexical_candidates", "semantic_candidates",
                             "exact_phrase", "relevance_threshold", "context_bytes", "context_tokens",
                             "passage_limit", "media_queries", "config", "instruction", "context"})
    try:
        body = _search_configuration(body)
    except ValueError:
        raise web.HTTPBadRequest(text="Invalid retrieval configuration.")
    mode, limit = body.get("mode", "hybrid"), body.get("limit", 5)
    verification = None
    if "verification" in body.get("config", {}):
        verification = _verification_config(body["config"]["verification"])
        from ..services.retrieval.settings import load_settings
        ceiling = load_settings()["retrieval"].get("limits", {}).get("candidate_count", 1000)
        if ("max_candidates" in body["config"]["verification"]
                and verification["max_candidates"] > ceiling):
            raise web.HTTPBadRequest(text="Verification shortlist exceeds operator candidate limit.")
        verification["max_candidates"] = min(verification["max_candidates"], ceiling)
        if "media_queries" in body:
            raise web.HTTPBadRequest(text="Evidence verification currently accepts text passages only.")
    model = body.get("model")
    if (not isinstance(body["query"], str) or not body["query"]
            or mode not in ("lexical", "semantic", "hybrid", "hybrid_rerank")
            or type(limit) is not int or not 1 <= limit <= 100
            or ((mode != "lexical" or "context_tokens" in body) and
                (not isinstance(model, str) or model not in config["models"]))
            or (model is not None and (not isinstance(model, str) or model not in config["models"]))):
        raise web.HTTPBadRequest(text="Invalid search.")
    for key, minimum, maximum in (("neighbors", 0, 5), ("lexical_candidates", 1, 1000),
                                  ("semantic_candidates", 1, 1000), ("context_bytes", 0, _MAX_BODY),
                                  ("context_tokens", 0, 32768), ("passage_limit", 0, 1000),
                                  ("rerank_candidates", 1, 256)):
        if key in body and (type(body[key]) is not int or not minimum <= body[key] <= maximum):
            raise web.HTTPBadRequest(text="Invalid search bounds.")
    if "exact_phrase" in body and type(body["exact_phrase"]) is not bool:
        raise web.HTTPBadRequest(text="Invalid exact_phrase.")
    filters = body.get("filters", {})
    if (not isinstance(filters, dict) or set(filters) - {"source", "document_id", "page"}
            or any(not isinstance(filters[key], str) or not filters[key] or len(filters[key]) > 256
                   for key in ("source", "document_id") if key in filters)
            or ("page" in filters and (type(filters["page"]) is not int
                                       or not 1 <= filters["page"] <= 2147483647))):
        raise web.HTTPBadRequest(text="Invalid search filters.")
    if "relevance_threshold" in body:
        threshold = body["relevance_threshold"]
        if (mode == "lexical" or type(threshold) not in (int, float)
                or not -1 <= threshold <= 1):
            raise web.HTTPBadRequest(text="Invalid relevance threshold.")
    if mode == "hybrid_rerank":
        if not isinstance(body.get("rerank_model"), str) or body["rerank_model"] not in config["models"]:
            raise web.HTTPBadRequest(text="Reranking model is not enabled.")
        if "context" in body:
            _context_metadata(body["context"])
    elif ("rerank_model" in body or "rerank_candidates" in body or "instruction" in body
          or "context" in body or "reranking" in body.get("config", {})):
        raise web.HTTPBadRequest(text="Reranking options require hybrid_rerank.")
    if "media_queries" in body:
        _validate_media_queries(body["media_queries"], config)
    if mode != "lexical" or "context_tokens" in body or "media_queries" in body or verification is not None:
        _, inference_owner = await _admit(request, "inference")
        if inference_owner != owner:
            raise web.HTTPUnauthorized(headers={"WWW-Authenticate": "Bearer"})
    try:
        work = dict(body)
        if verification is not None:
            work["limit"] = verification.get("max_candidates", 32)
            work["_primary_only"] = True
        result = await documents.run_cpu_task(_search, config, owner, request.match_info["collection_id"], work)
    except KeyError:
        raise web.HTTPNotFound()
    except ValueError:
        raise web.HTTPBadRequest(text="Invalid search or model mismatch.")
    except (RuntimeError, sqlite3.OperationalError):
        raise web.HTTPServiceUnavailable(text="Search unavailable or busy.")
    if verification is not None:
        from ..services.retrieval.verification import VerificationBudgetError
        candidates = result["data"]
        try:
            prepared, coverage = _prepare_verification(
                body["query"], [{"index": i, "text": row["text"]}
                                for i, row in enumerate(candidates)], verification)
            assessed = await _verify_evidence(
                body["query"], prepared, verification, cancel=_transport_cancelled(request))
        except VerificationBudgetError as exc:
            raise web.HTTPBadRequest(text=str(exc))
        except ValueError:
            raise web.HTTPBadRequest(text="Invalid verification input or unavailable profile.")
        assessed["coverage"] = coverage
        if assessed["status"] != "ok":
            return web.json_response({"verification": assessed}, status=(
                502 if assessed["status"] in ("malformed", "ungrounded") else 503))
        assessed["candidate_mapping"] = [
            {"index": i, **{key: row[key] for key in (
                "id", "passage_id", "document_id", "document_revision", "start", "end") if key in row}}
            for i, row in enumerate(candidates[:len(prepared)])]
        accepted = set(assessed["selected_indices"])
        classifications = {row["index"]: row for row in assessed["candidates"]}
        assessments = {candidates[index]["id"]: annotation
                       for index, annotation in classifications.items()
                       if type(index) is int and 0 <= index < len(prepared)}
        selected = [dict(row, verification=classifications[i], evidence_role="primary")
                    for i, row in enumerate(candidates) if i in accepted]
        try:
            result["data"] = await documents.run_cpu_task(
                _finalize_verified, config, owner, request.match_info["collection_id"],
                body, selected, (result.get("index") or {}).get("id"), assessments)
        except (KeyError, ValueError):
            raise web.HTTPBadRequest(text="Search index changed or evidence is invalid.")
        except (RuntimeError, sqlite3.OperationalError):
            raise web.HTTPServiceUnavailable(text="Search unavailable or busy.")
        result["verification"] = assessed
    return web.json_response(result)


async def _storage(method, *args):
    try:
        return await _io_task(_store_call, method, *args)
    except KeyError:
        raise web.HTTPNotFound()
    except ValueError:
        raise web.HTTPBadRequest(text="Invalid request or quota exceeded.")
    except (RuntimeError, sqlite3.OperationalError):
        raise web.HTTPServiceUnavailable(text="Service busy.")


async def collections(request):
    _, owner = await _admit(request, "collections")
    if request.method == "GET":
        return web.json_response({"data": await _storage("list_collections", owner)})
    body = await _body(request)
    _schema(body, {"name"})
    if not isinstance(body["name"], str) or not body["name"] or len(body["name"]) > 256:
        raise web.HTTPBadRequest(text="Invalid collection name.")
    ident = await _storage("create_collection", owner, body["name"])
    return web.json_response({"id": ident}, status=201)


async def collection(request):
    _, owner = await _admit(request, "collections")
    ident = request.match_info["collection_id"]
    if request.method == "GET":
        result = await _storage("get_collection", owner, ident)
        result.pop("owner", None)
        return web.json_response(result)
    await _storage("delete_collection", owner, ident)
    return web.json_response({"deleted": True})


def _extract_and_store(owner, collection_id, source, data, suffix, cancel):
    from ..services.retrieval.storage_policy import scratch_directory, reserve_temporary_bytes
    with reserve_temporary_bytes(len(data)), tempfile.TemporaryDirectory(
            prefix="llm-retrieval-", dir=scratch_directory()) as directory:
        path = Path(directory) / ("document" + suffix)
        path.write_bytes(data)
        pages = documents._pages(path, expected_size=len(data))
        if getattr(pages, "skipped_pages", ()) or cancel.is_set():
            raise ValueError("Incomplete or cancelled extraction.")
        normalized = [{"page": index, "text": item[1]}
                      for index, item in enumerate(pages, 1)]
        return _store_call("put_document", owner, collection_id, source, normalized)


async def collection_documents(request):
    _, owner = await _admit(request, "collections")
    collection_id = request.match_info["collection_id"]
    if request.method == "GET":
        return web.json_response({"data": await _storage("list_documents", owner, collection_id)})
    if request.content_type == "application/json":
        body = await _body(request)
        _schema(body, {"source", "text"})
        source, text = body["source"], body["text"]
        if (not isinstance(source, str) or not source or len(source) > 256
                or not isinstance(text, str) or not text):
            raise web.HTTPBadRequest(text="Invalid document.")
        ident = await _storage("put_document", owner, collection_id, source, [text])
        return web.json_response({"id": ident}, status=201)
    if request.content_type != "multipart/form-data":
        raise web.HTTPUnsupportedMediaType()
    if not _UPLOAD_SLOTS.acquire(blocking=False):
        raise web.HTTPServiceUnavailable(text="Upload capacity exhausted.")
    release_here = True
    try:
        reader = await request.multipart()
        part = await reader.next()
        if part is None or part.name != "file" or not part.filename:
            raise web.HTTPBadRequest(text="Expected one file.")
        # The client filename is metadata only; extraction always uses a generated path.
        source = part.filename.replace("\\", "/").split("/")[-1]
        suffix = Path(source).suffix.lower()
        if not source or len(source) > 256 or suffix not in documents.SUPPORTED:
            raise web.HTTPBadRequest(text="Unsupported file.")
        data = bytearray()
        while True:
            block = await part.read_chunk()
            if not block:
                break
            data.extend(block)
            if len(data) > documents.MAX_FILE_BYTES:
                raise web.HTTPRequestEntityTooLarge(max_size=documents.MAX_FILE_BYTES, actual_size=len(data))
        if not data or await reader.next() is not None:
            raise web.HTTPBadRequest(text="Expected one nonempty file.")
        cancelled = threading.Event()
        task = asyncio.create_task(documents.run_cpu_task(
            _extract_and_store, owner, collection_id, source, bytes(data), suffix, cancelled))
        def finished(done):
            _UPLOAD_SLOTS.release()
            if not done.cancelled():
                done.exception()
        task.add_done_callback(finished)
        release_here = False
        try:
            ident = await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        except KeyError:
            raise web.HTTPNotFound()
        except ValueError:
            raise web.HTTPBadRequest(text="Document extraction failed.")
        except (RuntimeError, sqlite3.OperationalError):
            raise web.HTTPServiceUnavailable(text="Service busy.")
        return web.json_response({"id": ident}, status=201)
    finally:
        if release_here:
            _UPLOAD_SLOTS.release()


async def document(request):
    _, owner = await _admit(request, "collections")
    args = (owner, request.match_info["collection_id"], request.match_info["document_id"])
    if request.method == "GET":
        return web.json_response(await _storage("get_document", *args))
    if request.method == "PUT":
        body = await _body(request)
        _schema(body, {"source", "text"})
        source, text = body["source"], body["text"]
        if (not isinstance(source, str) or not source or len(source) > 256
                or not isinstance(text, str) or not text):
            raise web.HTTPBadRequest(text="Invalid document.")
        ident = await _storage("put_document", owner, args[1], source, [text], args[2])
        return web.json_response({"id": ident})
    await _storage("delete_document", *args)
    return web.json_response({"deleted": True})


def _administration(config, operation, body, owner):
    global _ENGINE_STATE
    if operation == "refresh":
        with _ENGINE_LOCK:
            _ENGINE_STATE = None
        # Discovery is local-only. Refresh does not download or load weights.
        return {"data": _available_models(config)}
    embedding, reranker = _engines(config)
    model = body.get("model")
    if model is not None and (not isinstance(model, str) or model not in config["models"]):
        raise ValueError("Model is not enabled.")
    if operation == "release":
        return embedding.runtime.release(model)
    if operation == "load":
        if model is None:
            raise ValueError("A model is required.")
        profile = embedding.registry.lookup(model)
        engine = embedding if profile.kind == "embedding" else reranker
        resolved = _request_execution(config, model, profile.kind, {})
        return engine.preload(model, device=resolved["device"], config=resolved)
    if operation == "cleanup":
        return _store_call("cleanup", owner)
    raise ValueError("Unknown administrative operation.")


async def administer(request):
    config, owner = await _admit(request, "admin")
    body = await _body(request)
    operation = request.match_info["operation"]
    if operation not in ("load", "release", "refresh", "cleanup"):
        raise web.HTTPNotFound()
    _schema(body, set(), {"model"} if operation in ("load", "release") else set())
    try:
        result = await documents.run_cpu_task(_administration, config, operation, body, owner)
    except KeyError:
        raise web.HTTPNotFound()
    except ValueError:
        raise web.HTTPBadRequest(text="Invalid administrative request or model.")
    except (RuntimeError, OSError, sqlite3.Error):
        raise web.HTTPServiceUnavailable(text="Administrative operation unavailable or busy.")
    return web.json_response(result)


def _media_engine(config):
    from ..services.retrieval.multimodal import MediaEmbeddingEngine
    embedding, _ = _engines(config)
    return MediaEmbeddingEngine(registry=embedding.registry, runtime=embedding.runtime)


def _media_call(config, operation, owner, collection_id, *args):
    from ..services.retrieval.storage import RetrievalStore
    from ..services.retrieval.multimodal import MultimodalService
    from ..services.retrieval.settings import load_settings
    path = _data_path("retrieval.sqlite3")
    if not path.is_file():
        if operation == "list":
            return []
        raise KeyError("collection not found")
    store = RetrievalStore(path)
    try:
        service = MultimodalService(store, _media_engine(config), limits=load_settings()["media"])
        if operation == "list":
            store._collection(owner, collection_id)
            if not service._has_schema():
                return []
            return [service.manifest(owner, collection_id, row["id"]) for row in store.db.execute(
                "SELECT id FROM retrieval_media_assets WHERE collection_id=? ORDER BY id", (collection_id,))]
        return getattr(service, operation)(owner, collection_id, *args)
    finally:
        store.close()


async def _media_upload(request):
    from ..services.retrieval.media import DEFAULT_LIMITS
    from ..services.retrieval.settings import load_settings
    limits = {**DEFAULT_LIMITS, **load_settings()["media"]}
    if request.content_type != "multipart/form-data":
        raise web.HTTPUnsupportedMediaType()
    reader = await request.multipart()
    part = await reader.next()
    if part is None or part.name != "file" or not part.filename:
        raise web.HTTPBadRequest(text="Expected one media file.")
    suffix = Path(part.filename.replace("\\", "/").split("/")[-1]).suffix.lower()
    from ..services.retrieval.native_media import EXTENSIONS
    kind = EXTENSIONS.get(suffix)
    if kind is None:
        raise web.HTTPBadRequest(text="Unsupported media type.")
    data = bytearray()
    while True:
        chunk = await part.read_chunk()
        if not chunk:
            break
        data.extend(chunk)
        if len(data) > limits["source_bytes"]:
            raise web.HTTPRequestEntityTooLarge(max_size=limits["source_bytes"], actual_size=len(data))
    if not data or await reader.next() is not None:
        raise web.HTTPBadRequest(text="Expected one nonempty media file.")
    return kind, bytes(data)


async def collection_media(request):
    config, owner = await _admit(request, "collections")
    collection_id = request.match_info["collection_id"]
    if request.method == "GET":
        try:
            return web.json_response({"data": await _io_task(
                _media_call, config, "list", owner, collection_id)})
        except KeyError:
            raise web.HTTPNotFound()
        except (RuntimeError, OSError, sqlite3.Error):
            raise web.HTTPServiceUnavailable(text="Media storage unavailable.")
    if not _UPLOAD_SLOTS.acquire(blocking=False):
        raise web.HTTPServiceUnavailable(text="Upload capacity exhausted.")
    try:
        kind, data = await _media_upload(request)
        # Upload data is persisted only by explicit collection ingestion.
        result = await documents.run_cpu_task(_media_call, config, "ingest_bytes", owner, collection_id, data, kind)
        return web.json_response(result, status=201)
    except KeyError:
        raise web.HTTPNotFound()
    except (ValueError, OSError):
        raise web.HTTPBadRequest(text="Invalid media or configured processing limit exceeded.")
    except (RuntimeError, sqlite3.Error):
        raise web.HTTPServiceUnavailable(text="Media ingestion unavailable.")
    finally:
        _UPLOAD_SLOTS.release()


async def media_asset(request):
    config, owner = await _admit(request, "collections")
    args = (config, "manifest", owner, request.match_info["collection_id"], request.match_info["asset_id"])
    try:
        if request.method == "DELETE":
            await _io_task(_media_call, config, "delete", owner, args[3], args[4])
            return web.Response(status=204)
        if request.method == "PUT":
            if not _UPLOAD_SLOTS.acquire(blocking=False):
                raise web.HTTPServiceUnavailable(text="Upload capacity exhausted.")
            try:
                kind, data = await _media_upload(request)
                revision = request.headers.get("If-Match")
                result = await documents.run_cpu_task(
                    _media_call, config, "replace_bytes", owner, args[3], args[4], data, kind, revision)
                return web.json_response(result)
            finally:
                _UPLOAD_SLOTS.release()
        manifest = await _io_task(_media_call, *args)
        if request.match_info.get("content"):
            if manifest["kind"] == "video":
                raise web.HTTPBadRequest(text="Whole-video delivery is not supported; use timestamped evidence.")
            data, mime = await documents.run_cpu_task(
                _media_call, config, "get_asset", owner, args[3], args[4])
            return web.Response(body=data, content_type=mime,
                                headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                                         "Content-Disposition": "attachment"})
        return web.json_response(manifest)
    except KeyError:
        raise web.HTTPNotFound()
    except (ValueError, OSError):
        raise web.HTTPBadRequest(text="Media source is unavailable, changed, or invalid.")
    except (RuntimeError, sqlite3.Error):
        raise web.HTTPServiceUnavailable(text="Media storage unavailable.")


@_external_execution
def _multimodal_embedding(config, owner, body, upload=None):
    from ..services.retrieval import media
    from ..services.retrieval.settings import load_settings
    limits = {**media.DEFAULT_LIMITS, **load_settings()["media"]}
    modality = body["modality"]
    values = body.get("input")
    if upload is not None:
        values = [upload]
    elif modality != "text":
        values = [_media_call(config, "get_asset", owner, ref["collection_id"], ref["asset_id"])[0]
                  for ref in values]
    if modality == "image":
        values = [media.image(data, limits) for data in values]
    elif modality == "audio":
        decoded = [media.audio(data, limits) for data in values]
        if any(duration > 10 for _, duration in decoded):
            raise ValueError("Audio embedding inputs must be at most 10 seconds.")
        values = [samples for samples, _ in decoded]
    resolved = _request_execution(config, body["model"], "multimodal", body.get("config", {}))
    return _media_engine(config).embed(body["model"], modality, values,
                                      device=resolved["device"], config=resolved)


async def multimodal_embeddings(request):
    config, owner = await _admit(request, "inference")
    uploaded = None
    if request.content_type == "multipart/form-data":
        if set(request.query) - {"model", "storage"}:
            raise web.HTTPBadRequest(text="Multipart execution configuration is not supported.")
        kind, uploaded = await _media_upload(request)
        body = {"model": request.query.get("model"), "modality": kind}
        if kind == "video":
            raise web.HTTPBadRequest(text="Use collection video indexing for sampled-frame retrieval.")
    else:
        body = await _body(request)
        _schema(body, {"model", "modality", "input"}, {"config"})
        if "config" in body:
            _execution_config(body["config"])
        values = body["input"]
        if (not isinstance(values, list) or not 1 <= len(values) <= 16
                or body["modality"] not in ("text", "image", "audio")):
            raise web.HTTPBadRequest(text="Invalid multimodal inputs.")
        if body["modality"] == "text":
            if any(not isinstance(v, str) or not v for v in values):
                raise web.HTTPBadRequest(text="Expected nonempty text inputs.")
        else:
            _, collection_owner = await _admit(request, "collections")
            if collection_owner != owner:
                raise web.HTTPUnauthorized()
            if any(not isinstance(v, dict) or set(v) != {"collection_id", "asset_id"}
                   or any(not isinstance(x, str) or not x or len(x) > 128 for x in v.values()) for v in values):
                raise web.HTTPBadRequest(text="Expected authorized collection/asset references.")
    if not isinstance(body["model"], str) or body["model"] not in config["models"]:
        raise web.HTTPBadRequest(text="Model is not enabled.")
    try:
        result = await documents.run_cpu_task(_multimodal_embedding, config, owner, body, uploaded)
        return web.json_response(result)
    except KeyError:
        raise web.HTTPNotFound()
    except (ValueError, OSError):
        raise web.HTTPBadRequest(text="Unsupported model/modality, changed source or media limit exceeded.")
    except (RuntimeError, sqlite3.Error):
        raise web.HTTPServiceUnavailable(text="Multimodal inference unavailable.")


@_external_execution
def _media_search(config, owner, collection_id, body, *, store=None):
    queries = []
    for query in body["queries"]:
        value = query["input"]
        if query["modality"] != "text":
            value = _media_call(config, "get_asset", owner, value["collection_id"], value["asset_id"])[0]
        queries.append(dict(query, input=value))
    # Each configured model is independently device-routed by this proxy.
    import copy
    engine = copy.copy(_media_engine(config))
    original = engine.embed
    def embed(model, modality, inputs, **kwargs):
        resolved = _request_execution(config, model, "multimodal", body.get("config", {}))
        kwargs.update(device=resolved["device"], config=resolved)
        return original(model, modality, inputs, **kwargs)
    engine.embed = embed
    from ..services.retrieval.storage import RetrievalStore
    from ..services.retrieval.multimodal import MultimodalService
    from ..services.retrieval.settings import load_settings
    owned = store is None
    store = store or RetrievalStore(_data_path("retrieval.sqlite3"))
    try:
        return MultimodalService(store, engine, load_settings()["media"]).search(
            owner, collection_id, queries, limit=body.get("limit", 4),
            filters=body.get("filters"), max_context_bytes=body.get("context_bytes", 65536),
            max_duration=body.get("duration_seconds", 120))
    finally:
        if owned:
            store.close()


async def search_media(request):
    config, owner = await _admit(request, "collections")
    _, inference_owner = await _admit(request, "inference")
    if owner != inference_owner:
        raise web.HTTPUnauthorized()
    body = await _body(request)
    _schema(body, {"queries"}, {"limit", "filters", "context_bytes", "duration_seconds", "config"})
    _validate_media_queries(body["queries"], config)
    execution = _execution_config(body.get("config", {}))
    try:
        from ..services.retrieval.settings import resolve_retrieval
        requested = {target: body[source] for source, target in (
            ("limit", "top_k"), ("context_bytes", "context_bytes")) if source in body}
        effective = resolve_retrieval(requested)
        body["limit"] = min(4, effective["top_k"]) if "limit" not in body else effective["top_k"]
        body["context_bytes"] = effective["context_bytes"]
        for query in body["queries"]:
            _request_execution(config, query["model"], "multimodal", execution)
    except ValueError:
        raise web.HTTPBadRequest(text="Invalid media execution configuration.")
    for field, minimum, maximum in (("limit", 1, 16), ("context_bytes", 0, _MAX_BODY),
                                    ("duration_seconds", 1, 3600)):
        if field in body and (type(body[field]) is not int or not minimum <= body[field] <= maximum):
            raise web.HTTPBadRequest(text="Invalid media context budget.")
    try:
        if body["context_bytes"] < 256:
            await _io_task(_store_call, "get_collection", owner, request.match_info["collection_id"])
            result = []
        else:
            result = await documents.run_cpu_task(_media_search, config, owner, request.match_info["collection_id"], body)
        return web.json_response({"data": result, "mode": "compatible_multimodal",
                                  "coverage": "Sampled evidence does not establish comprehensive media coverage."})
    except KeyError:
        raise web.HTTPNotFound()
    except (ValueError, OSError):
        raise web.HTTPBadRequest(text="Invalid media query, source or incompatible encoding profile.")
    except (RuntimeError, sqlite3.Error):
        raise web.HTTPServiceUnavailable(text="Media retrieval unavailable.")


def _validate_media_queries(queries, config):
    if not isinstance(queries, list) or not 1 <= len(queries) <= 4:
        raise web.HTTPBadRequest(text="Expected one to four modality queries.")
    for query in queries:
        if (not isinstance(query, dict) or set(query) != {"model", "modality", "input"}
                or not isinstance(query["model"], str) or query["model"] not in config["models"]
                or query["modality"] not in ("text", "image", "audio")):
            raise web.HTTPBadRequest(text="Invalid modality query.")
        value = query["input"]
        if query["modality"] == "text":
            valid = isinstance(value, str) and bool(value)
        else:
            valid = (isinstance(value, dict) and set(value) == {"collection_id", "asset_id"}
                     and all(isinstance(v, str) and 0 < len(v) <= 128 for v in value.values()))
        if not valid:
            raise web.HTTPBadRequest(text="Expected text or an authorized asset reference.")
@_external_execution
def _build_media_job(config, owner, ident, collection_id, asset_id, model, operation):
    from ..services.retrieval.storage import RetrievalStore
    from ..services.retrieval.multimodal import MultimodalService
    from ..services.retrieval.settings import load_settings, execution_route_policy
    if not _job_update(owner, ident, "running"):
        return
    def cancelled():
        return _job_read(owner, ident)["state"] != "running"
    def publish(store, selected):
        current = _job_current_config(owner, model)
        current_execution = _request_execution(current, model, kind, resolved)
        if (current_execution != resolved
                or execution_route_policy(model, current_execution) != route_policy
                or load_settings()["media"] != media_policy
                or _media_job_identity(current, model, operation) != identity):
            raise ValueError("Media policy or model identity changed.")
        result = store.db.execute(
            """UPDATE external_jobs SET state='completed',updated=?,build_id=?
               WHERE id=? AND owner=? AND collection_id=? AND state='running'
               AND cancel_requested=0""", (time.time(), selected, ident, owner, collection_id))
        if result.rowcount != 1:
            raise RuntimeError("Job cancelled or interrupted.")
    try:
        store = RetrievalStore(_data_path("retrieval.sqlite3"))
        try:
            kind = "transcription" if operation == "transcribe" else "multimodal"
            choices = _job_options(owner, ident)
            config = _job_current_config(owner, model)
            resolved = _request_execution(config, model, kind, choices.get("execution", {}))
            route_policy = execution_route_policy(model, resolved)
            import copy
            engine = copy.copy(_media_engine(config))
            identity = _media_job_identity(config, model, operation)
            if "identity" in choices and identity != choices["identity"]:
                raise ValueError("Media model identity changed.")
            method = "transcribe" if kind == "transcription" else "embed"
            original = getattr(engine, method)
            def infer(*args, **kwargs):
                kwargs.update(device=resolved["device"], config=resolved)
                return original(*args, **kwargs)
            setattr(engine, method, infer)
            media_policy = load_settings()["media"]
            service = MultimodalService(store, engine, media_policy)
            getattr(service, operation)(owner, collection_id, asset_id, model,
                                        device=resolved["device"],
                                        cancel=cancelled, before_publish=publish)
        finally:
            store.close()
    except Exception:
        _job_update(owner, ident, "failed")


async def _run_media_job(config, owner, ident, collection_id, asset_id, model, operation):
    try:
        await documents.run_cpu_task(
            _build_media_job, config, owner, ident, collection_id, asset_id, model, operation)
    except Exception:
        await _io_task(_job_update, owner, ident, "failed")
    finally:
        _JOB_SLOTS.release()


async def media_index(request):
    config, owner = await _admit(request, "collections")
    _, inference_owner = await _admit(request, "inference")
    if inference_owner != owner:
        raise web.HTTPUnauthorized()
    body = await _body(request)
    _schema(body, {"model"}, {"config"})
    model = body["model"]
    if not isinstance(model, str) or model not in config["models"]:
        raise web.HTTPBadRequest(text="Model is not enabled.")
    collection_id, asset_id = request.match_info["collection_id"], request.match_info["asset_id"]
    operation = request.match_info["operation"]
    if operation not in ("index", "reindex", "transcribe"):
        raise web.HTTPNotFound()
    execution = _execution_config(body.get("config", {}))
    try:
        execution = _request_execution(config, model,
                                       "transcription" if operation == "transcribe" else "multimodal",
                                       execution)
        identity = await _io_task(_media_job_identity, config, model, operation)
    except (ValueError, OSError):
        raise web.HTTPBadRequest(text="Invalid media execution configuration.")
    except RuntimeError:
        raise web.HTTPServiceUnavailable(text="Media model unavailable.")
    if not _JOB_SLOTS.acquire(blocking=False):
        raise web.HTTPServiceUnavailable(text="Indexing capacity exhausted.")
    try:
        await _io_task(_media_call, config, "manifest", owner, collection_id, asset_id)
        choices = {"execution": execution}
        choices["identity"] = identity
        ident = await _io_task(_job_create, owner, collection_id, model, choices)
    except KeyError:
        _JOB_SLOTS.release()
        raise web.HTTPNotFound()
    except (ValueError, OSError):
        _JOB_SLOTS.release()
        raise web.HTTPBadRequest(text="Invalid media index request.")
    except BaseException:
        _JOB_SLOTS.release()
        raise
    task = asyncio.create_task(_run_media_job(
        config, owner, ident, collection_id, asset_id, model, operation))
    _JOB_TASKS.add(task)
    def completed(done):
        _JOB_TASKS.discard(done)
        if not done.cancelled():
            done.exception()
    task.add_done_callback(completed)
    return web.json_response({"id": ident, "state": "queued", "asset_id": asset_id}, status=202)


def _bounded(handler):
    async def wrapped(request):
        if not _REQUEST_SLOTS.acquire(blocking=False):
            raise web.HTTPServiceUnavailable(text="Request capacity exhausted.")
        try:
            return await handler(request)
        finally:
            _REQUEST_SLOTS.release()
    return wrapped


async def shutdown_resources(app):
    """Close reconstructable resources after host request handlers drain."""
    def close():
        from ..services.retrieval.maintenance import stop
        from ..services.retrieval.connections import shutdown_connections
        from ..services.retrieval.lexical_cache import _CACHE
        from ..services.retrieval.native import _INDEX_CACHE, _INDEX_LOCK
        stop()
        with _INDEX_LOCK:
            _INDEX_CACHE.clear()
        _CACHE.clear()
        shutdown_connections()
    await asyncio.to_thread(close)


def register_routes(routes, app=None):
    if app is not None and shutdown_resources not in app.on_cleanup:
        app.on_cleanup.append(shutdown_resources)
    routes.get("/llmclient/v1/models")(models)
    routes.get("/llmclient/v1/capabilities")(capabilities)
    routes.get("/llmclient/v1/status")(status)
    routes.post("/llmclient/v1/embeddings")(_bounded(embeddings))
    routes.post("/llmclient/v1/rerank")(_bounded(rerank))
    routes.post("/llmclient/v1/verify")(_bounded(verify_evidence))
    routes.get("/llmclient/v1/collections")(collections)
    routes.post("/llmclient/v1/collections")(_bounded(collections))
    routes.get("/llmclient/v1/collections/{collection_id}")(collection)
    routes.delete("/llmclient/v1/collections/{collection_id}")(collection)
    routes.get("/llmclient/v1/collections/{collection_id}/documents")(collection_documents)
    routes.post("/llmclient/v1/collections/{collection_id}/documents")(_bounded(collection_documents))
    routes.get("/llmclient/v1/collections/{collection_id}/documents/{document_id}")(document)
    routes.put("/llmclient/v1/collections/{collection_id}/documents/{document_id}")(_bounded(document))
    routes.delete("/llmclient/v1/collections/{collection_id}/documents/{document_id}")(document)
    routes.post("/llmclient/v1/collections/{collection_id}/index")(_bounded(create_index))
    routes.post("/llmclient/v1/collections/{collection_id}/search")(_bounded(search_collection))
    routes.get("/llmclient/v1/jobs/{job_id}")(job)
    routes.delete("/llmclient/v1/jobs/{job_id}")(job)
    routes.post("/llmclient/v1/jobs/{job_id}/cancel")(_bounded(job))
    routes.post("/llmclient/v1/admin/{operation}")(_bounded(administer))
    routes.post("/llmclient/v1/multimodal/embeddings")(_bounded(multimodal_embeddings))
    routes.get("/llmclient/v1/collections/{collection_id}/media")(collection_media)
    routes.post("/llmclient/v1/collections/{collection_id}/media")(_bounded(collection_media))
    routes.get("/llmclient/v1/collections/{collection_id}/media/{asset_id}")(media_asset)
    routes.delete("/llmclient/v1/collections/{collection_id}/media/{asset_id}")(media_asset)
    routes.put("/llmclient/v1/collections/{collection_id}/media/{asset_id}")(_bounded(media_asset))
    routes.get("/llmclient/v1/collections/{collection_id}/media/{asset_id}/{content:content}")(media_asset)
    routes.post("/llmclient/v1/collections/{collection_id}/media-search")(_bounded(search_media))
    routes.post("/llmclient/v1/collections/{collection_id}/media/{asset_id}/{operation}")(_bounded(media_index))
