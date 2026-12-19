"""Safe provider identification and model capability discovery."""
import time
from collections import OrderedDict
import aiohttp
from .transport import normalize_root, origin_root, _headers
from .state import _native_instances, _valid_count, _instance_key, _bounded_put
from .adapters.llamacpp import _router_states
from .adapters import strata


async def probe(session, base_url: str, api_key: str, *, _get_json) -> dict:
    root = normalize_root(base_url)
    origin = origin_root(base_url)
    headers = _headers(api_key)
    try:
        async with session.get(root + "/models", headers=headers, allow_redirects=False) as resp:
            if resp.status in (301, 302, 303, 307, 308):
                raise RuntimeError("HTTP {} redirect from {} not followed for credentialed requests".format(
                    resp.status, root + "/models"))
            if resp.status != 200:
                return {"ok": False, "profile": "generic", "models": [], "context": None,
                        "error": "GET {}/models returned HTTP {}".format(root, resp.status)}
            data = await resp.json(content_type=None)
    except (aiohttp.ClientError, ValueError) as exc:
        return {"ok": False, "profile": "generic", "models": [], "context": None, "error": str(exc)}

    models = []
    revisions = {}
    entries = data.get("data") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return {"ok": False, "profile": "generic", "models": [], "context": None,
                "error": "Provider models response has invalid data."}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model_id = entry.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        revision = entry.get("revision")
        if isinstance(revision, str) and revision.strip():
            revisions[model_id] = revision.strip()
        capabilities = entry.get("capabilities")
        if not isinstance(capabilities, dict):
            capabilities = {}
        vision = capabilities.get("multimodal")
        if vision is None:
            vision = entry.get("multimodal")
        reasoning_modes = (capabilities.get("supported_reasoning_efforts")
                           or capabilities.get("reasoning_efforts")
                           or entry.get("supported_reasoning_efforts")
                           or entry.get("reasoning_efforts"))
        if not isinstance(reasoning_modes, list) or not all(isinstance(mode, str) and mode.strip()
                                                            for mode in reasoning_modes):
            reasoning_modes = []
        model = {"id": model_id, "vision": vision, "reasoning": None,
                 "reasoning_efforts": list(dict.fromkeys(reasoning_modes))}
        if isinstance(revision, str) and revision.strip():
            model["revision"] = revision.strip()
        processor = capabilities.get("vision_processor_revision", entry.get("vision_processor_revision"))
        if isinstance(processor, str) and processor.strip():
            model["vision_processor_revision"] = processor.strip()
        max_images = capabilities.get("max_images", entry.get("max_images"))
        if isinstance(max_images, int) and not isinstance(max_images, bool) and 1 <= max_images <= 1_000_000:
            model["max_images"] = max_images
        request_bytes = capabilities.get("max_request_bytes", entry.get("max_request_bytes"))
        if type(request_bytes) is int and request_bytes > 0:
            model["max_request_bytes"] = request_bytes
        models.append(model)

    profile = "generic"
    context = None
    health = await _get_json(session, origin + "/health", headers)
    # The router's native listing is safe even when all models are unloaded.
    # Do not call /props on a router: it is model-scoped and may autoload.
    is_strata = isinstance(health, dict) and health.get("service") == "strata"
    router = None if is_strata else _router_states(
        await _get_json(session, origin + "/models", headers))
    props = None if router else await _get_json(session, origin + "/props", headers)
    if isinstance(health, dict) and health.get("service") == "strata":
        profile = "strata"
        if isinstance(props, dict):
            context = props.get("slot_n_ctx")
        if (not context and health.get("model")
                and any(model["id"] == health["model"] for model in models)):
            context = health.get("max_context")
    elif router:
        profile = "llamacpp"
    elif isinstance(props, dict) and (
            "total_n_ctx" in props or "slot_n_ctx" in props or
            (isinstance(props.get("default_generation_settings"), dict)
             and _valid_count(props["default_generation_settings"].get("n_ctx"), 1)
             and _valid_count(props.get("total_slots"), 1)
             and isinstance(props.get("model_alias"), str)
             and isinstance(props.get("chat_template"), str)
             and isinstance(props.get("build_info"), str))):
        profile = "llamacpp"
        settings = props.get("default_generation_settings")
        context = props.get("slot_n_ctx") or (settings.get("n_ctx") if isinstance(settings, dict) else None)
    else:
        sleeping = await _get_json(session, origin + "/is_sleeping", headers)
        if isinstance(sleeping, bool) or (isinstance(sleeping, dict)
                                           and isinstance(sleeping.get("is_sleeping"), bool)):
            profile = "vllm"
        elif models and all(isinstance(entry, dict) and entry.get("object") == "model"
                            and entry.get("owned_by") == "vllm" for entry in entries):
            # vLLM's ModelCard protocol identifies its own model listings.
            profile = "vllm"
    if not _valid_count(context, 1):
        context = None
    key = _instance_key(base_url, api_key)
    if profile in ("llamacpp", "vllm", "strata") or revisions:
        now = time.monotonic()
        instance = {"profile": profile, "context": context,
                    "context_model": health.get("model") if profile == "strata" else None,
                    "models": tuple(model["id"] for model in models),
                    "model_metadata": {
                        model["id"]: {name: model.get(name) for name in
                                      ("revision", "vision_processor_revision")} for model in models},
                    "generation": now, "expires": now + 300, "router": bool(router)}
        if revisions:
            instance["model_revisions"] = revisions
        if profile == "strata":
            status = await _get_json(session, root + "/status", headers)
            contracts = {}
            for model in models:
                contract = strata.completed_contract(health, props, status, model["id"])
                if contract is not None:
                    contracts[model["id"]] = contract
            instance["completed_input_contracts"] = contracts
        if profile == "vllm":
            contexts = OrderedDict()
            for entry in entries:
                if (isinstance(entry, dict) and isinstance(entry.get("id"), str)
                        and _valid_count(entry.get("max_model_len"), 1)):
                    _bounded_put(contexts, entry["id"], entry["max_model_len"])
            instance["model_contexts"] = contexts
        # No shared partially qualified instance is visible across an await.
        _bounded_put(_native_instances, key, instance)
    else:
        _native_instances.pop(key, None)
    return {"ok": True, "profile": profile, "models": models, "context": context, "error": None}
