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
    from ..services.retrieval.models import ModelRegistry
    from ..services.retrieval.multimodal import MEDIA_PROFILES
    registry = ModelRegistry()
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


def _inference(config, model, inputs, dimensions, cancel):
    from ..services.retrieval.provider import external_device
    engine, _ = _engines(config)
    return engine.embed(
        model, inputs, purpose="raw", device=external_device(config, model),
        dimensions=dimensions, cancel=cancel)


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
    for field in ("revision", "identity", "device"):
        if isinstance(result.get(field), str) and len(result[field]) <= 256:
            response[field] = result[field]
    return response


async def embeddings(request):
    config, _ = await _admit(request, "inference")
    body = await _body(request)
    _schema(body, {"model", "input"}, {"dimensions", "encoding_format"})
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
        result = await documents.run_cpu_task(_inference, config, model, inputs, dimensions, cancelled)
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


def _rerank(config, model, query, texts, top_n, cancel):
    from ..services.retrieval.provider import external_device
    _, engine = _engines(config)
    return engine.rerank(
        model, query, texts, top_n=top_n, device=external_device(config, model), cancel=cancel)


async def rerank(request):
    config, _ = await _admit(request, "inference")
    body = await _body(request)
    _schema(body, {"model", "query", "documents"}, {"top_n"})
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
    cancelled = threading.Event()
    try:
        result = await documents.run_cpu_task(_rerank, config, model, query, texts, top_n, cancelled)
    except asyncio.CancelledError:
        cancelled.set()
        raise
    except ValueError:
        raise web.HTTPBadRequest(text="Model or input is unsupported.")
    except RuntimeError:
        raise web.HTTPServiceUnavailable(text="Inference unavailable or busy.")
    rows = result.get("results") if isinstance(result, dict) and result.get("model") == model else None
    expected = top_n or len(texts)
    if not isinstance(rows, list) or len(rows) != expected:
        raise web.HTTPBadGateway(text="Invalid model output.")
    seen = set()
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
    return web.json_response({"model": model, "results": [
        {"index": row["index"], "relevance_score": float(row["relevance_score"])} for row in rows]})


def _available_models(config):
    from dataclasses import asdict
    from ..services.retrieval.models import cached_model_identity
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
        item["installed"] = bool(path)
        item["externally_enabled"] = model_id in config["models"]
        item["revision"] = cached_model_identity(path) if path and item["externally_enabled"] else None
        from ..services.retrieval.provider import external_device
        item["requested_device"] = (external_device(config, model_id, admit=False)
                                    if item["externally_enabled"] else "CPU")
        item["devices"] = ["CPU"] if item["requested_device"] == "CPU" else ["CPU", item["requested_device"]]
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
        result.append(item)
    return result


async def models(request):
    config, _ = await _admit(request, "discovery")
    try:
        data = await documents.run_cpu_task(_available_models, config)
    except RuntimeError:
        raise web.HTTPServiceUnavailable(text="Service busy.")
    return web.json_response({"object": "list", "data": data})


async def capabilities(request):
    config, owner = await _admit(request, "discovery")
    from ..services.retrieval.runtime import device_capabilities
    from ..services.retrieval.provider import external_device
    routing = {model: external_device(config, model, admit=False) for model in config["models"]}
    operations = config.get("operations", ("inference", "collections", "admin"))
    shared = config.get("auth_mode", "token") in ("anonymous", "proxy")
    grants = (config.get("permissions", ()) if shared else
              next((entry["permissions"] for entry in config["tokens"] if entry["owner"] == owner), ()))
    collections_enabled = "collections" in operations and "collections" in grants
    inference_enabled = "inference" in operations and "inference" in grants
    return web.json_response({"embeddings": inference_enabled, "rerank": inference_enabled,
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
    except RuntimeError:
        raise web.HTTPServiceUnavailable(text="Service busy.")
    from ..services.retrieval.runtime import device_capabilities
    from ..services.retrieval.provider import external_device
    from ..services.retrieval.storage_policy import resolve_storage
    import os
    location = _STORAGE_LOCATION.get()
    root = resolve_storage(location)
    storage_ready = root.is_dir() and os.access(root, os.R_OK | os.W_OK)
    return web.json_response({"status": "configured", "device": "operator_configured",
                              "devices": await _io_task(device_capabilities),
                              "model_devices": {model: external_device(config, model, admit=False)
                                                for model in config["models"]},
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
        created REAL NOT NULL, updated REAL NOT NULL, build_id TEXT)""")
    return db


def _job_create(owner, collection_id, model):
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
        db.execute("INSERT INTO external_jobs VALUES(?,?,?,?,?,0,?,?,NULL)",
                   (ident, owner, collection_id, model, "queued", now, now))
        db.commit()
        return ident
    finally:
        db.close()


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


def _build_job(config, owner, ident, collection_id, model):
    from ..services.retrieval.indexing import build_index
    from ..services.retrieval.storage import RetrievalStore
    from ..services.retrieval.provider import external_device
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
        engine, _ = _engines(config)
        def publish_fence(store, build_id):
            result = store.db.execute(
                """UPDATE external_jobs SET state='completed',updated=?,build_id=?
                   WHERE id=? AND owner=? AND collection_id=? AND state='running'
                   AND cancel_requested=0""",
                (time.time(), build_id, ident, owner, collection_id))
            if result.rowcount != 1:
                raise RuntimeError("Job cancelled or interrupted.")
        device = external_device(config, model)
        with engine.session(model, device=device, purpose="document", cancel=cancelled) as session:
            store = RetrievalStore(_data_path("retrieval.sqlite3"))
            try:
                build_id = build_index(store, owner, collection_id, session.embed, model, session.count,
                                       max_tokens=min(256, session.max_tokens), device=device,
                                       cancel=cancelled, model_revision=session.identity,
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
    _schema(body, {"model"})
    model = body["model"]
    if not isinstance(model, str) or model not in config["models"]:
        raise web.HTTPBadRequest(text="Model is not enabled.")
    if not _JOB_SLOTS.acquire(blocking=False):
        raise web.HTTPServiceUnavailable(text="Job capacity exhausted.")
    try:
        ident = await _io_task(_job_create, owner, request.match_info["collection_id"], model)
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


def _search(config, owner, collection_id, body):
    from ..services.retrieval.search import search
    from ..services.retrieval.storage import RetrievalStore
    from ..services.retrieval.provider import external_device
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
        kwargs.update(filters)
        device = external_device(config, body["model"]) if body.get("model") else "CPU"
        if "context_tokens" in body:
            model = body["model"]
            kwargs["token_count"] = lambda text: engine.token_count(
                model, [text], purpose="document", device=device)["counts"][0]
        if mode == "hybrid_rerank":
            def rank(query, texts):
                return reranker.rerank(
                    body["rerank_model"], query, texts,
                    device=external_device(config, body["rerank_model"]))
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
                          limit=limit, embed=engine.embed, model=body.get("model"),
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
            media_rows = _media_search(config, owner, collection_id, {
                "queries": body["media_queries"], "limit": min(limit, 16),
                 "context_bytes": max(256, body.get("context_bytes", 16000))}, store=store)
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


async def search_collection(request):
    config, owner = await _admit(request, "collections")
    body = await _body(request)
    _schema(body, {"query"}, {"model", "mode", "limit", "rerank_model", "rerank_candidates",
                             "filters", "neighbors", "lexical_candidates", "semantic_candidates",
                             "exact_phrase", "relevance_threshold", "context_bytes", "context_tokens",
                             "passage_limit", "media_queries"})
    mode, limit = body.get("mode", "hybrid"), body.get("limit", 5)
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
                                  ("rerank_candidates", 1, 100)):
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
    elif "rerank_model" in body or "rerank_candidates" in body:
        raise web.HTTPBadRequest(text="Reranking options require hybrid_rerank.")
    if "media_queries" in body:
        _validate_media_queries(body["media_queries"], config)
    if mode != "lexical" or "context_tokens" in body or "media_queries" in body:
        _, inference_owner = await _admit(request, "inference")
        if inference_owner != owner:
            raise web.HTTPUnauthorized(headers={"WWW-Authenticate": "Bearer"})
    try:
        result = await documents.run_cpu_task(_search, config, owner, request.match_info["collection_id"], body)
    except KeyError:
        raise web.HTTPNotFound()
    except ValueError:
        raise web.HTTPBadRequest(text="Invalid search or model mismatch.")
    except (RuntimeError, sqlite3.OperationalError):
        raise web.HTTPServiceUnavailable(text="Search unavailable or busy.")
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
    from ..services.retrieval.provider import external_device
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
        return engine.preload(model, device=external_device(config, model))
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


def _multimodal_embedding(config, owner, body, upload=None):
    from ..services.retrieval import media
    from ..services.retrieval.settings import load_settings
    from ..services.retrieval.provider import external_device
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
    return _media_engine(config).embed(body["model"], modality, values,
                                      device=external_device(config, body["model"]))


async def multimodal_embeddings(request):
    config, owner = await _admit(request, "inference")
    uploaded = None
    if request.content_type == "multipart/form-data":
        kind, uploaded = await _media_upload(request)
        body = {"model": request.query.get("model"), "modality": kind}
        if kind == "video":
            raise web.HTTPBadRequest(text="Use collection video indexing for sampled-frame retrieval.")
    else:
        body = await _body(request)
        _schema(body, {"model", "modality", "input"})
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


def _media_search(config, owner, collection_id, body, *, store=None):
    from ..services.retrieval.provider import external_device
    queries = []
    for query in body["queries"]:
        value = query["input"]
        if query["modality"] != "text":
            value = _media_call(config, "get_asset", owner, value["collection_id"], value["asset_id"])[0]
        queries.append(dict(query, input=value))
    # Each configured model is independently device-routed by this proxy.
    engine = _media_engine(config)
    original = engine.embed
    def embed(model, modality, inputs, **kwargs):
        kwargs["device"] = external_device(config, model)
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
    _schema(body, {"queries"}, {"limit", "filters", "context_bytes", "duration_seconds"})
    _validate_media_queries(body["queries"], config)
    for field, maximum in (("limit", 16), ("context_bytes", _MAX_BODY), ("duration_seconds", 3600)):
        if field in body and (type(body[field]) is not int or not 1 <= body[field] <= maximum):
            raise web.HTTPBadRequest(text="Invalid media context budget.")
    try:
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
def _build_media_job(config, owner, ident, collection_id, asset_id, model, operation):
    from ..services.retrieval.storage import RetrievalStore
    from ..services.retrieval.multimodal import MultimodalService
    from ..services.retrieval.settings import load_settings
    from ..services.retrieval.provider import external_device
    if not _job_update(owner, ident, "running"):
        return
    def cancelled():
        return _job_read(owner, ident)["state"] != "running"
    def publish(store, selected):
        result = store.db.execute(
            """UPDATE external_jobs SET state='completed',updated=?,build_id=?
               WHERE id=? AND owner=? AND collection_id=? AND state='running'
               AND cancel_requested=0""", (time.time(), selected, ident, owner, collection_id))
        if result.rowcount != 1:
            raise RuntimeError("Job cancelled or interrupted.")
    try:
        store = RetrievalStore(_data_path("retrieval.sqlite3"))
        try:
            service = MultimodalService(store, _media_engine(config), load_settings()["media"])
            getattr(service, operation)(owner, collection_id, asset_id, model,
                                        device=external_device(config, model),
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
    _schema(body, {"model"})
    model = body["model"]
    if not isinstance(model, str) or model not in config["models"]:
        raise web.HTTPBadRequest(text="Model is not enabled.")
    collection_id, asset_id = request.match_info["collection_id"], request.match_info["asset_id"]
    operation = request.match_info["operation"]
    if operation not in ("index", "reindex", "transcribe"):
        raise web.HTTPNotFound()
    if not _JOB_SLOTS.acquire(blocking=False):
        raise web.HTTPServiceUnavailable(text="Indexing capacity exhausted.")
    try:
        await _io_task(_media_call, config, "manifest", owner, collection_id, asset_id)
        ident = await _io_task(_job_create, owner, collection_id, model)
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
