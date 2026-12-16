"""Native token counting, bounded caching and usage normalization."""
import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict
import aiohttp
from .state import _native_instances, _native_results, _instance_key, _valid_count, _bounded_put
from .transport import normalize_root, origin_root
from .adapters.strata import _strata_count_body
from .adapters.llamacpp import _router_states


def may_count_multimodal(base_url, api_key):
    """Whether an identified instance has a candidate multimodal count path.

    This is only a hint: the exact prepared request must still be counted and
    validated, and an unavailable endpoint must fall back to local planning.
    """
    instance = _native_instances.get(_instance_key(base_url, api_key))
    return bool(instance and instance.get("expires", 0) > time.monotonic()
                and instance.get("profile") == "llamacpp")


def normalize_usage(usage):
    """Normalize provider usage while retaining unknown breakdowns as unknown."""
    def number(value):
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None

    result = dict(usage)
    raw_details = result.get("prompt_tokens_details")
    details = dict(raw_details) if isinstance(raw_details, dict) else {}
    for target, aliases in (
        ("cached_tokens", ("prompt_cache_hit_tokens", "cached_tokens", "cache_read_input_tokens")),
        ("cache_write_tokens", ("cache_created_input_tokens", "cache_creation_input_tokens")),
    ):
        if number(details.get(target)) is None:
            for alias in aliases:
                value = number(result.get(alias))
                if value is not None:
                    details[target] = value
                    break
    if details:
        result["prompt_tokens_details"] = details
    noncached = number(result.get("input_tokens"))
    if number(result.get("prompt_tokens")) is None and noncached is not None:
        result["noncached_input_tokens"] = noncached
        read, write = number(details.get("cached_tokens")), number(details.get("cache_write_tokens"))
        if read is not None and write is not None:
            result["prompt_tokens"] = noncached + read + write
    if number(result.get("completion_tokens")) is None and number(result.get("output_tokens")) is not None:
        result["completion_tokens"] = result["output_tokens"]
    raw_completion = result.get("completion_tokens_details")
    completion = dict(raw_completion) if isinstance(raw_completion, dict) else {}
    if number(completion.get("reasoning_tokens")) is None and number(result.get("reasoning_tokens")) is not None:
        completion["reasoning_tokens"] = result["reasoning_tokens"]
    if completion:
        result["completion_tokens_details"] = completion
    return result


async def count_chat(session, base_url, api_key, payload, *, probe, _headers, _get_json,
                     validate_request_size, validate_image_limit):
    """Count an equivalent chat request only for a freshly identified server."""
    validate_request_size(payload)
    if not validate_image_limit(base_url, payload, strict=False):
        return None
    instance = _native_instances.get(_instance_key(base_url, api_key))
    if not instance or instance["expires"] <= time.monotonic():
        # Persistent profiles are only hints: re-identify with current credentials.
        try:
            try:
                from .. import config
            except ImportError:
                import config
            entry = config.cached_entry(base_url) or config.cached_entry(normalize_root(base_url)) or {}
            if not isinstance(entry, dict) or entry.get("profile") not in ("llamacpp", "vllm", "strata"):
                return None
            await asyncio.wait_for(probe(session, base_url, api_key), timeout=2)
        except (ImportError, OSError, ValueError, RuntimeError, TimeoutError, aiohttp.ClientError):
            _bounded_put(_native_instances, _instance_key(base_url, api_key),
                         {"profile": "unavailable", "expires": time.monotonic() + 5})
            return None
        instance = _native_instances.get(_instance_key(base_url, api_key))
        if not instance or instance["expires"] <= time.monotonic():
            _bounded_put(_native_instances, _instance_key(base_url, api_key),
                         {"profile": "unavailable", "expires": time.monotonic() + 5})
            return None
    profile = instance["profile"]
    model = payload.get("model")
    model = model if isinstance(model, str) else ""
    cooldowns = instance.setdefault("cooldowns", OrderedDict())
    if (profile not in ("llamacpp", "vllm", "strata")
            or cooldowns.get(model, 0) > time.monotonic()):
        return None
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return None
    # llama.cpp's native count uses the generation multimodal encoder.
    if any(not isinstance(m, dict) or (profile != "llamacpp" and isinstance(m.get("content"), list)
           and any(not isinstance(part, dict) or part.get("type") != "text"
                   for part in m["content"])) for m in messages):
        return None
    body = {k: v for k, v in payload.items() if k not in ("stream", "stream_options")}
    try:
        cache_body = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError):
        return None
    if profile == "llamacpp" and instance.get("router"):
        # Native counting is optional. Do not autoload a cold router model just
        # for token accounting (the actual inference request will load it).
        router = _router_states(await _get_json(session, origin_root(base_url) + "/models", _headers(api_key)))
        if router is None or router.get(model) != "loaded":
            return None
    if profile == "strata":
        try:
            body = _strata_count_body(body)
        except (TypeError, ValueError, KeyError):
            return None
        if body is None:
            return None
    equivalent = True
    if profile == "vllm":
        effort = body.get("reasoning_effort")
        if body.get("tool_choice") not in (None, "auto"):
            return None
        if body.get("tools") or body.get("response_format"):
            return None
        allowed_request = {"model", "messages", "tools", "tool_choice", "response_format",
                           "chat_template", "chat_template_kwargs", "add_generation_prompt",
                           "add_special_tokens", "temperature", "top_p", "top_k", "max_tokens", "seed",
                           "reasoning_effort"}
        if set(body) - allowed_request:
            return None
        if effort is not None:
            if (effort not in ("none", "minimal", "low", "medium", "high", "xhigh", "max")
                    or body.get("tools") or body.get("response_format")
                    or any("reasoning_content" in message for message in messages)):
                return None
            template_kwargs = body.get("chat_template_kwargs")
            if template_kwargs is not None and not isinstance(template_kwargs, dict):
                return None
            template_kwargs = dict(template_kwargs or {})
            template_kwargs.setdefault("reasoning_effort", effort)
            template_kwargs.setdefault("enable_thinking", effort != "none")
            body["chat_template_kwargs"] = template_kwargs
            # vLLM version and server-side parser are not reliably identified.
            equivalent = False
        allowed = ("model", "messages", "tools", "response_format", "chat_template",
                   "chat_template_kwargs", "add_generation_prompt", "add_special_tokens")
        body = {k: v for k, v in body.items() if k in allowed}
        body.setdefault("add_generation_prompt", True)
        body.setdefault("add_special_tokens", False)
    validate_request_size(body)
    try:
        json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return None
    key = (_instance_key(base_url, api_key), instance["generation"], profile,
           hashlib.sha256(cache_body).hexdigest())
    cached = _native_results.get(key)
    now = time.monotonic()
    if cached and cached[0] > now:
        return cached[1]
    started = time.monotonic()
    try:
        url = (normalize_root(base_url) + "/chat/completions/input_tokens" if profile == "llamacpp"
               else normalize_root(base_url) + "/messages/count_tokens" if profile == "strata"
               else origin_root(base_url) + "/tokenize")
        async with session.post(url,
                                json=body, headers=_headers(api_key),
                                timeout=aiohttp.ClientTimeout(total=2),
                                allow_redirects=False) as resp:
            if resp.status != 200:
                logging.getLogger(__package__ + ".client").debug("Native token count HTTP %d after %d ms",
                                                  resp.status, round((time.monotonic() - started) * 1000))
                if resp.status in (404, 405):
                    _bounded_put(cooldowns, model, time.monotonic() + 30)
                else:
                    _bounded_put(cooldowns, model, time.monotonic() + 5)
                return None
            data = await resp.json(content_type=None)
    except (aiohttp.ClientError, ValueError, TimeoutError):
        _bounded_put(cooldowns, model, time.monotonic() + 5)
        logging.getLogger(__package__ + ".client").debug("Native token count transport/timeout or invalid JSON after %d ms",
                                         round((time.monotonic() - started) * 1000))
        return None
    tokens = data.get("count" if profile == "vllm" else "input_tokens") if isinstance(data, dict) else None
    if not _valid_count(tokens):
        _bounded_put(cooldowns, model, time.monotonic() + 5)
        logging.getLogger(__package__ + ".client").debug("Native token count malformed response after %d ms",
                                         round((time.monotonic() - started) * 1000))
        return None
    capacity = data.get("max_model_len") if profile == "vllm" else instance.get("context")
    if profile == "strata" and payload.get("model") != instance.get("context_model"):
        capacity = None
    if not _valid_count(capacity, 1):
        capacity = None
    if profile == "vllm" and capacity is not None and isinstance(payload.get("model"), str):
        contexts = instance.setdefault("model_contexts", OrderedDict())
        _bounded_put(contexts, payload["model"], capacity)
    result = {"tokens": tokens, "capacity": capacity,
              "provenance": "provider-native", "status": "ok", "authoritative": equivalent,
              "equivalent": equivalent,
              "elapsed_ms": round((time.monotonic() - started) * 1000)}
    _bounded_put(_native_results, key, (now + 30, result))
    return result
