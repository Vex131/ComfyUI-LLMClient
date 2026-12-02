import ipaddress
import asyncio
import json
import logging
import re
import hashlib
import time
from collections import OrderedDict
from contextlib import AsyncExitStack, asynccontextmanager
from urllib.parse import urlsplit

import aiohttp

from . import credstore
from .profiles import CAPABILITIES
from .context import validate_request

try:
    from ..services.images import MAX_REQUEST_BYTES
except ImportError:
    from services.images import MAX_REQUEST_BYTES

_PRIVATE_HOSTS = ("127.0.0.1", "localhost", "::1")
_native_instances = OrderedDict()
_native_results = OrderedDict()
# Sleep level is not reported by vLLM; remember only operations we initiated.
_vllm_sleep_levels = {}
UNLOAD_TIMEOUT = 120
POLL_INTERVAL = 0.5


def validate_request_size(payload):
    size = 0
    for chunk in json.JSONEncoder().iterencode(payload):
        size += len(chunk.encode("utf-8"))
        if size > MAX_REQUEST_BYTES:
            raise ValueError("LLM provider request exceeds the maximum serialized request size.")


def validate_image_limit(base_url, payload, strict=True):
    """Check the selected model's advertised limit across the complete request."""
    try:
        try:
            from .. import config
        except ImportError:
            import config
        root = normalize_root(base_url)
        candidates = [base_url, root, root + "/", root.removesuffix("/v1"),
                      root.removesuffix("/v1") + "/"]
        if root.startswith("http://"):
            candidates.extend(candidate.removeprefix("http://") for candidate in candidates[1:])
        models = []
        model_id = payload.get("model")
        for candidate in dict.fromkeys(candidates):
            entries = config.cached_models(candidate)
            if isinstance(entries, list):
                match = next((entry for entry in entries if isinstance(entry, dict)
                              and entry.get("id") == model_id), None)
                if match is not None:
                    models = [match]
                    break
    except (ImportError, OSError, ValueError, TypeError):
        return True
    model_id = payload.get("model")
    if not isinstance(model_id, str) or not isinstance(models, list):
        return True
    model = next((entry for entry in models
                  if isinstance(entry, dict) and entry.get("id") == model_id), None)
    limit = model.get("max_images") if model else None
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1_000_000:
        return True
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return True
    count = sum(1 for message in messages
                if isinstance(message, dict) and isinstance(message.get("content"), list)
                for part in message["content"]
                if isinstance(part, dict) and part.get("type") == "image_url")
    if count > limit:
        if not strict:
            return False
        raise ValueError("Selected model permits {} images per request; received {}. "
                         "Select another model or reduce images in the conversation.".format(limit, count))
    return True


def json_response_format(schema):
    if schema.schema is None:
        return {"type": "json_object"}
    if not schema.native_numbers_exact:
        raise ValueError("Schema numbers cannot be represented exactly in native JSON payloads; use local enforcement.")
    return {"type": "json_schema", "json_schema": {
        "name": "response", "strict": True, "schema": schema.schema}}


def native_schema_compatible(schema):
    def compatible(node):
        if set(node) - {"type", "properties", "required", "additionalProperties",
                        "items", "enum", "description", "title"}:
            return False
        if node.get("type") not in ("object", "array", "string", "integer",
                                     "number", "boolean", "null"):
            return False
        if node.get("type") == "object":
            properties = node.get("properties", {})
            if node.get("additionalProperties") is not False or set(node.get("required", [])) != set(properties):
                return False
            if not all(compatible(child) for child in properties.values()):
                return False
        if "items" in node and not compatible(node["items"]):
            return False
        return node.get("type") != "array" or "items" in node
    return schema.native_numbers_exact and schema.schema.get("type") == "object" and compatible(schema.schema)


def use_native_json(schema, enforcement, base_url, model):
    if not schema or enforcement == "local":
        return False
    if not schema.native_numbers_exact:
        if enforcement == "native":
            raise ValueError("Schema numbers cannot be represented exactly in native JSON payloads; use local enforcement.")
        return False
    host = (urlsplit(base_url).hostname or "").lower()
    if enforcement == "native":
        if host == "api.openai.com" and schema.schema is not None and not native_schema_compatible(schema):
            raise ValueError("JSON Schema is incompatible with OpenAI native structured output; use local enforcement.")
        # Unknown OpenAI-compatible endpoints may implement these wire formats;
        # explicit native mode asks them directly and propagates their rejection.
        return True
    known = bool(re.fullmatch(
        r"(?:gpt-4o(?:-mini)?|gpt-4o-2024-(?:08-06|11-20)|"
        r"gpt-4o-mini-2024-07-18|gpt-4\.1(?:-mini|-nano)?|"
        r"gpt-5(?:-mini|-nano)?|o1|o3(?:-mini)?|o4-mini)", model))
    return (host == "api.openai.com" and known
            and (schema.schema is None or native_schema_compatible(schema)))


def _bounded_put(cache, key, value, maximum=128):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > maximum:
        cache.popitem(last=False)


def _instance_key(base_url, api_key):
    return (normalize_root(base_url), hashlib.sha256(api_key.encode("utf-8")).hexdigest())


def _valid_count(value, minimum=0):
    return isinstance(value, int) and not isinstance(value, bool) and minimum <= value <= 10**12


def reliable_context(base_url, api_key, model):
    """Return only fresh provider metadata scoped to the selected model."""
    instance = _native_instances.get(_instance_key(base_url, api_key))
    if not instance or instance.get("expires", 0) <= time.monotonic():
        return None
    if instance.get("profile") == "vllm":
        capacity = (instance.get("model_contexts") or {}).get(model)
    elif instance.get("profile") == "strata":
        capacity = instance.get("context") if model == instance.get("context_model") else None
    elif instance.get("profile") == "llamacpp":
        capacity = instance.get("context") if model in instance.get("models", ()) else None
    else:
        return None
    return capacity if _valid_count(capacity, 1) else None


def _strata_count_body(payload):
    """Translate only the text/tool subset verified against Strata's converters."""
    allowed = {"model", "messages", "tools", "tool_choice", "reasoning_effort",
               "temperature", "top_p", "top_k", "max_tokens", "seed"}
    if set(payload) - allowed:
        return None
    if any(payload.get(k) is not None for k in ("response_format", "chat_template_kwargs", "reasoning")):
        return None
    effort = payload.get("reasoning_effort")
    if not isinstance(effort, str) or not effort.strip():
        return None
    result = {"model": payload.get("model"), "messages": []}
    effort = effort.strip().lower()
    if effort in ("none", "off", "minimal", "disabled", "false"):
        result["thinking"] = {"type": "disabled"}
    else:
        result["output_config"] = {"effort": effort}
    choice = payload.get("tool_choice")
    if choice not in (None, "auto", "none"):
        return None
    if choice != "none" and payload.get("tools"):
        converted = []
        for tool in payload["tools"]:
            if not isinstance(tool, dict) or set(tool) != {"type", "function"} or tool["type"] != "function":
                return None
            fn = tool["function"]
            if not isinstance(fn, dict) or set(fn) != {"name", "description", "parameters"}:
                return None
            converted.append({"name": fn["name"], "description": fn["description"], "input_schema": fn["parameters"]})
        result["tools"] = converted
    for index, message in enumerate(payload.get("messages", [])):
        if not isinstance(message, dict):
            return None
        role, content = message.get("role"), message.get("content")
        if role == "system":
            if index != 0 or not isinstance(content, str) or not content or content.startswith("x-anthropic-billing-header:"):
                return None
            result["system"] = content
            continue
        if role not in ("user", "assistant", "tool") or not isinstance(content, (str, type(None))):
            return None
        if role == "tool":
            if not isinstance(content, str) or not isinstance(message.get("tool_call_id"), str):
                return None
            result["messages"].append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": message["tool_call_id"], "content": content}]})
            continue
        calls, thought = message.get("tool_calls"), message.get("reasoning_content")
        if not calls and not thought:
            if not isinstance(content, str):
                return None
            result["messages"].append({"role": role, "content": content})
            continue
        if role != "assistant" or (thought is not None and not isinstance(thought, str)):
            return None
        blocks = []
        if thought:
            blocks.append({"type": "thinking", "thinking": thought})
        if content:
            blocks.append({"type": "text", "text": content})
        for call in calls or []:
            try:
                fn = call["function"]
                arguments = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                if not isinstance(arguments, dict) or not isinstance(call["id"], str):
                    return None
                blocks.append({"type": "tool_use", "id": call["id"], "name": fn["name"], "input": arguments})
            except (TypeError, KeyError, ValueError):
                return None
        if not blocks:
            return None
        result["messages"].append({"role": "assistant", "content": blocks})
    return result


async def count_chat(session, base_url, api_key, payload):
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
                logging.getLogger(__name__).debug("Native token count HTTP %d after %d ms",
                                                  resp.status, round((time.monotonic() - started) * 1000))
                if resp.status in (404, 405):
                    _bounded_put(cooldowns, model, time.monotonic() + 30)
                else:
                    _bounded_put(cooldowns, model, time.monotonic() + 5)
                return None
            data = await resp.json(content_type=None)
    except (aiohttp.ClientError, ValueError, TimeoutError):
        _bounded_put(cooldowns, model, time.monotonic() + 5)
        logging.getLogger(__name__).debug("Native token count transport/timeout or invalid JSON after %d ms",
                                         round((time.monotonic() - started) * 1000))
        return None
    tokens = data.get("count" if profile == "vllm" else "input_tokens") if isinstance(data, dict) else None
    if not _valid_count(tokens):
        _bounded_put(cooldowns, model, time.monotonic() + 5)
        logging.getLogger(__name__).debug("Native token count malformed response after %d ms",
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
# Explicit allowlist instead of ipaddress.is_private: the stdlib treats
# documentation prefixes (203.0.113.0/24 etc.) as private and RFC 6598 CGNAT
# (100.64.0.0/10) as public, which is the opposite of this policy.
_PRIVATE_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)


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


def normalize_root(base_url: str) -> str:
    root = base_url.rstrip("/")
    if "://" not in root:
        root = "http://" + root
    if not root.endswith("/v1"):
        root += "/v1"
    return root


def _host_is_private(url: str) -> bool:
    host = (urlsplit(url).hostname or "").strip("[]").lower()
    if host in _PRIVATE_HOSTS:
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return addr.is_loopback or any(addr in network for network in _PRIVATE_NETWORKS)


def transport_is_safe(base_url: str) -> bool:
    root = normalize_root(base_url)
    return urlsplit(root).scheme.lower() == "https" or _host_is_private(root)


def resolve_key(base_url: str) -> str:
    root = normalize_root(base_url)
    vault_key = credstore.get_secret("llm." + root)
    if vault_key and urlsplit(root).scheme.lower() != "https" and not _host_is_private(root):
        raise ValueError(
            "refusing to send credentials over plaintext HTTP to a public host: {}".format(root))
    return vault_key or ""


def origin_root(base_url: str) -> str:
    if "://" not in base_url:
        base_url = "http://" + base_url
    parts = urlsplit(base_url)
    return "{}://{}".format(parts.scheme, parts.netloc)


def _headers(api_key: str) -> dict:
    headers = {}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    return headers


def provider_connection_error(url: str) -> RuntimeError:
    parts = urlsplit(url)
    host = parts.hostname or "unknown host"
    if ":" in host:
        host = "[{}]".format(host)
    address = "{}:{}".format(host, parts.port) if parts.port else host
    return RuntimeError(
        "LLM provider cannot be reached at {}. Check that the server is running "
        "and the provider URL is correct.".format(address))


class ContextOverflowError(RuntimeError):
    """The provider rejected a request because its context limit was exceeded."""


def _context_overflow(status: int, detail: str) -> bool:
    if status not in (400, 413, 422):
        return False
    try:
        data = json.loads(detail)
    except (TypeError, ValueError):
        data = detail
    error = data.get("error", data) if isinstance(data, dict) else data
    if isinstance(error, dict):
        codes = (error.get("code"), error.get("type"))
        if any(isinstance(code, str) and code.lower() in {
            "context_length_exceeded", "context_window_exceeded",
            "max_context_length_exceeded", "prompt_too_long", "exceed_context_size_error",
        } for code in codes):
            return True
        error = error.get("message", "")
    if not isinstance(error, str):
        return False
    return bool(re.search(
        r"\b(?:maximum|max)\s+context\s+(?:length|window|size)\b.{0,160}"
        r"\b(?:exceed(?:ed|s)?|too (?:long|large)|you requested|your request(?:ed)?|over (?:the )?limit)\b"
        r"|\bcontext\s+(?:length|window|size)\b.{0,100}\b(?:exceed(?:ed|s)?|too (?:long|large))\b"
        r"|\b(?:prompt|input)\s+(?:is\s+)?too\s+long\b.{0,100}\b(?:token|context)"
        r"|\brequest\s*\(\s*\d+\s+tokens?\s*\)\s+exceeds\s+the\s+available\s+context\s+size\b",
        error, re.IGNORECASE | re.DOTALL))


class UnsupportedJSONError(RuntimeError):
    """A provider explicitly rejected the JSON response-format feature."""


def provider_http_error(status: int, detail: str) -> RuntimeError:
    if _context_overflow(status, detail):
        metrics = []
        try:
            data = json.loads(detail)
            error = data.get("error", data) if isinstance(data, dict) else {}
            if isinstance(error, dict):
                for key, label in (("n_prompt_tokens", "prompt tokens"), ("n_ctx", "context limit")):
                    value = error.get(key)
                    if isinstance(value, int) and not isinstance(value, bool) and 0 < value <= 10**12:
                        metrics.append("{} {}".format(label, value))
        except (TypeError, ValueError):
            pass
        return ContextOverflowError(
            "Max context reached{}. Reduce the conversation or input size and try again.".format(
                " (" + ", ".join(metrics) + ")" if metrics else ""))
    if status in (400, 422):
        try:
            data = json.loads(detail)
            error = data.get("error", data) if isinstance(data, dict) else {}
            message = error.get("message", "") if isinstance(error, dict) else ""
        except (TypeError, ValueError):
            message = ""
        if (isinstance(message, str)
                and re.search(r"\b(?:only|at most|maximum|max(?:imum)? of)\s+(?:one|1)\s+images?\b"
                              r"|\bmultiple images?\s+(?:are\s+)?not supported\b", message, re.I)):
            return RuntimeError("Provider does not support multiple images in one request. "
                                "Use a provider that accepts image batches or send one image.")
        feature = r"[`'\"]?(?:response_format|json_schema|json_object)[`'\"]?"
        qualifier = r"(?:\s+of\s+type\s+" + feature + r")?"
        rejection = (
            r"(?:(?:invalid\s+parameter\s*:\s*|the\s+)?" + feature + qualifier
            + r"\s+is\s+(?:not supported|unsupported)(?:\s+(?:with|by|for)\s+[^.]+)?"
            r"|(?:unsupported|unknown|unrecognized|unexpected)\s+"
            r"(?:parameter|feature)\s*[:=]?\s*" + feature
            + r"|unsupported\s+" + feature + r")"
        )
        if isinstance(message, str) and re.fullmatch(r"\s*" + rejection + r"[.!]?\s*", message, re.I):
            return UnsupportedJSONError("Provider does not support JSON response_format.")
    advice = {
        401: "Check the provider API key.",
        403: "Check the API key's permissions and provider access.",
        404: "Check the provider URL and selected model.",
        429: "The provider rate limit or quota may have been reached; check your account and try again later.",
    }.get(status)
    if advice is None and 500 <= status <= 599:
        advice = "Check the provider server logs and try again."
    message = "HTTP {} from provider.".format(status)
    if advice:
        message += " " + advice
    if detail:
        # Providers sometimes reflect the submitted image in validation errors.
        # Redact before truncation so long data URLs cannot leave a visible prefix.
        safe_detail = re.sub(
            r"data:image(?:/|\\/)(?:[^\"'\\\s]|\\[nrt/])*",
            "[image data redacted]", detail, flags=re.IGNORECASE)
        message += " Provider response: " + safe_detail[:500]
    return RuntimeError(message)


async def _get_json(session, url: str, headers: dict):
    try:
        async with session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=3),
                               allow_redirects=False) as resp:
            if resp.status != 200:
                return None
            return await resp.json(content_type=None)
    except (aiohttp.ClientError, ValueError, TimeoutError):
        return None


def _router_states(data):
    entries = data.get("data") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        return None
    states = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            return None
        status = entry.get("status")
        if not isinstance(status, dict) or status.get("value") not in (
                "loaded", "unloaded", "loading", "sleeping", "unloading", "downloading", "incomplete"):
            return None
        states[entry["id"]] = status["value"]
    return states


async def probe(session, base_url: str, api_key: str) -> dict:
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
        max_images = capabilities.get("max_images", entry.get("max_images"))
        if isinstance(max_images, int) and not isinstance(max_images, bool) and 1 <= max_images <= 1_000_000:
            model["max_images"] = max_images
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
    _native_instances.pop(key, None)
    if profile in ("llamacpp", "vllm", "strata"):
        now = time.monotonic()
        _bounded_put(_native_instances, key, {"profile": profile, "context": context,
                                             "context_model": health.get("model") if profile == "strata" else None,
                                             "models": tuple(model["id"] for model in models),
                                             "generation": now, "expires": now + 300, "router": bool(router)})
        if profile == "vllm":
            contexts = OrderedDict()
            for entry in entries:
                if (isinstance(entry, dict) and isinstance(entry.get("id"), str)
                        and _valid_count(entry.get("max_model_len"), 1)):
                    _bounded_put(contexts, entry["id"], entry["max_model_len"])
            _native_instances[key]["model_contexts"] = contexts
    return {"ok": True, "profile": profile, "models": models, "context": context, "error": None}


def build_chat_payload(model: str, messages: list, sampling: dict = None, seed: int = -1) -> dict:
    payload = {"model": model, "messages": messages}
    if sampling:
        if sampling.get("temperature", -1) >= 0:
            payload["temperature"] = sampling["temperature"]
        if sampling.get("top_p", -1) >= 0:
            payload["top_p"] = sampling["top_p"]
        if sampling.get("top_k", -1) >= 0:
            payload["top_k"] = sampling["top_k"]
        max_output = sampling.get("max_output_tokens", sampling.get("max_tokens", -1))
        if max_output >= 0:
            payload["max_tokens"] = max_output
        if sampling.get("reasoning_effort") and sampling["reasoning_effort"] != "default":
            payload["reasoning_effort"] = sampling["reasoning_effort"]
    if seed >= 0:
        payload["seed"] = seed
    return payload


@asynccontextmanager
async def stream_post(session, url, api_key, payload, request_usage=False, on_request=None, on_count=None,
                      context_target=None):
    try:
        async with _stream_post(session, url, api_key, payload, request_usage, on_request, on_count,
                                context_target) as resp:
            yield resp
    except TimeoutError:
        raise TimeoutError(
            "LLM provider request timed out. Check the server or increase timeout_seconds "
            "in LLM Model Config.") from None


@asynccontextmanager
async def _stream_post(session, url, api_key, payload, request_usage=False, on_request=None, on_count=None,
                       context_target=None):
    body = dict(payload, stream=True)
    if request_usage:
        body["stream_options"] = {"include_usage": True}
    for _ in range(4):
        validate_request_size(body)
        validate_image_limit(url.removesuffix("/chat/completions"), body)
        if on_request:
            on_request(body)
        base_url = url.removesuffix("/chat/completions")
        result = await count_chat(session, base_url, api_key, body)
        if on_count:
            on_count(result)
        validate_request(body.get("messages"), body.get("tools"),
                         {"max_context": context_target, "max_tokens": body.get("max_tokens")},
                         native_count=result, provider_capacity=reliable_context(base_url, api_key, body.get("model")))
        async with AsyncExitStack() as stack:
            try:
                resp = await stack.enter_async_context(
                    session.post(url, json=body, headers=_headers(api_key), allow_redirects=False))
            except (aiohttp.ClientConnectorCertificateError, aiohttp.ClientConnectorSSLError):
                raise
            except aiohttp.ClientConnectorError:
                raise provider_connection_error(url) from None
            except aiohttp.InvalidURL:
                raise ValueError("Invalid LLM Provider URL. Enter a valid HTTP or HTTPS address, "
                                 "for example http://127.0.0.1:8080/v1.") from None
            if resp.status not in (400, 422):
                yield resp
                return
            error = await resp.text()
            if _context_overflow(resp.status, error):
                raise provider_http_error(resp.status, error)
            lower = error.lower()
            unsupported = any(word in lower for word in (
                "unsupported", "not supported", "unknown", "unexpected", "extra", "unrecognized", "not allowed"))
            if unsupported and "stream_options" in lower and "stream_options" in body:
                body.pop("stream_options")
                continue
            if unsupported and "reasoning_effort" in lower and "reasoning_effort" in body:
                body.pop("reasoning_effort")
                continue
            messages = body.get("messages") or []
            if (unsupported and "reasoning_content" in lower
                    and any(isinstance(m, dict) and "reasoning_content" in m for m in messages)):
                body["messages"] = [
                    {k: v for k, v in m.items() if k != "reasoning_content"}
                    if isinstance(m, dict) else m for m in messages
                ]
                continue
            raise provider_http_error(resp.status, error)
    raise RuntimeError("Provider rejected supported request compatibility options.")


async def chat_stream(session, base_url: str, api_key: str, payload: dict, on_chunk,
                      should_interrupt=None, stats=None, compaction=False, context_target=None) -> tuple[str, str]:
    root = normalize_root(base_url)
    text = ""
    reasoning = ""
    request = stats.start(payload, compaction) if stats else None
    on_request = (lambda body: stats.update_payload(request, body)) if stats else None
    on_count = (lambda result: request.update(native_count=result, provider_capacity=reliable_context(
        base_url, api_key, payload.get("model")))) if stats else None
    async with stream_post(session, root + "/chat/completions", api_key, payload, bool(stats), on_request, on_count,
                           context_target) as resp:
        if resp.status in (301, 302, 303, 307, 308):
            raise RuntimeError("HTTP {} redirect from {} not followed for credentialed requests".format(
                resp.status, root + "/chat/completions"))
        if resp.status != 200:
            raise provider_http_error(resp.status, await resp.text())
        async for raw_line in resp.content:
            if should_interrupt is not None and should_interrupt():
                # Closing the response drops the connection so the provider
                # aborts generation instead of decoding to the end of context.
                resp.close()
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if stats:
                stats.chunk(request, chunk)
            choices = chunk.get("choices") or []
            delta = choices[0].get("delta", {}) if choices else {}
            content = delta.get("content")
            if content:
                text += content
            thought = delta.get("reasoning_content") or delta.get("reasoning")
            if thought:
                reasoning += thought
            on_chunk(len(text))
    if stats:
        stats.finish(request)
    return text, reasoning


async def _post(session, url: str, headers: dict, json_body: dict = None, read_json=False):
    async with session.post(url, headers=headers, json=json_body, allow_redirects=False) as resp:
        if resp.status in (301, 302, 303, 307, 308):
            raise RuntimeError("HTTP {} redirect from {} not followed for credentialed requests".format(
                resp.status, url))
        if resp.status != 200:
            raise provider_http_error(resp.status, await resp.text())
        if read_json:
            return await resp.json(content_type=None)


async def _sleeping(session, origin, headers):
    data = await _get_json(session, origin + "/is_sleeping", headers)
    value = data.get("is_sleeping") if isinstance(data, dict) else data
    return value if isinstance(value, bool) else None


async def ensure_vllm_awake(session, base_url, api_key):
    """Restore only sleep operations whose level is known; never guess level 1."""
    origin = origin_root(base_url)
    if origin not in _vllm_sleep_levels:
        # No management traffic for ordinary providers. Known vLLM servers can
        # be checked without waking them, including after ComfyUI restarts.
        try:
            try:
                from .. import config
            except ImportError:
                import config
            entry = config.cached_entry(base_url) or config.cached_entry(normalize_root(base_url)) or {}
        except (ImportError, OSError, ValueError):
            return
        if entry.get("profile") != "vllm":
            return
        if await _sleeping(session, origin, _headers(api_key)) is True:
            raise RuntimeError("vLLM is sleeping at an unknown level. Restore it safely or restart vLLM before generating.")
        return
    level = _vllm_sleep_levels[origin]
    headers = _headers(api_key)
    if level not in (1, 2):
        raise RuntimeError("Previous vLLM lifecycle operation did not complete. Recover or restart both vLLM and ComfyUI before generating.")
    if await _sleeping(session, origin, headers) is not True:
        raise RuntimeError("Cannot confirm vLLM sleep state; recover or restart both vLLM and ComfyUI before generating.")
    if _vllm_sleep_levels.get(origin) != level:
        raise RuntimeError("Another vLLM lifecycle operation is in progress; retry after it completes.")
    # Mark uncertain before any state-changing request (including cancellation).
    _vllm_sleep_levels[origin] = None
    if level == 1:
        await _post(session, origin + "/wake_up", headers)
    else:
        await _post(session, origin + "/wake_up?tags=weights", headers)
        await _post(session, origin + "/collective_rpc", headers, {"method": "reload_weights"})
        await _post(session, origin + "/wake_up?tags=kv_cache", headers)
        await _post(session, origin + "/reset_prefix_cache", headers)
    if await _sleeping(session, origin, headers) is not False:
        raise RuntimeError("vLLM wake-up was not confirmed; inference blocked.")
    _vllm_sleep_levels.pop(origin, None)


async def unload_command(session, base_url: str, api_key: str, profile: str, mode: str, model_id: str) -> str:
    if mode not in ("release_all", "offload_vram_to_ram"):
        raise ValueError("Unknown unload mode: {}. Use release_all or vLLM offload_vram_to_ram.".format(mode))
    capability = CAPABILITIES.get(profile, {}).get("unload")
    if capability is None:
        raise ValueError("Provider '{}' does not expose an unload API".format(profile))

    origin = origin_root(base_url)
    headers = _headers(api_key)

    if capability == "strata":
        if mode != "release_all":
            raise ValueError("Strata cannot offload weights to RAM; use release_all.")
        await _post(session, origin + "/unload", headers, json_body={})
        return "Strata model unloaded; it will load again on the next request."

    if capability == "sleep":
        level = 1 if mode == "offload_vram_to_ram" else 2
        sleeping = await _sleeping(session, origin, headers)
        if sleeping is True:
            if _vllm_sleep_levels.get(origin) == level:
                return "vLLM already sleeping at requested level {}.".format(level)
            raise RuntimeError("vLLM already sleeping at another or unknown level; restore it before changing modes.")
        if sleeping is not False:
            raise RuntimeError("vLLM sleep status unavailable. Enable sleep mode and the development API.")
        if origin in _vllm_sleep_levels:
            raise RuntimeError("Previous vLLM lifecycle state is uncertain; recover or restart both servers.")
        _vllm_sleep_levels[origin] = None
        await _post(session, origin + "/sleep?level={}".format(level), headers)
        while await _sleeping(session, origin, headers) is not True:
            await asyncio.sleep(POLL_INTERVAL)
        _vllm_sleep_levels[origin] = level
        return ("vLLM sleeping (level 1): weights offloaded to RAM." if level == 1
                else "vLLM sleeping (level 2): weights discarded.")

    if mode != "release_all":
        raise ValueError("llama.cpp cannot offload weights to RAM; use release_all.")

    async def states():
        async with session.get(origin + "/models", headers=headers, allow_redirects=False) as resp:
            if resp.status != 200:
                raise provider_http_error(resp.status, await resp.text())
            result = _router_states(await resp.json(content_type=None))
        if result is None:
            raise ValueError("llama.cpp server is not running in router mode, no unload API available")
        if model_id not in result:
            raise ValueError("Selected model is not registered on the llama.cpp router: {}".format(model_id))
        return result[model_id]

    state = await states()
    if state == "unloaded":
        return "llama.cpp model '{}' already unloaded.".format(model_id)
    if state not in ("loaded", "sleeping"):
        raise RuntimeError("Cannot unload llama.cpp model while its state is {}.".format(state))
    result = await _post(session, origin + "/models/unload", headers, {"model": model_id}, read_json=True)
    if not isinstance(result, dict) or result.get("success") is not True:
        raise RuntimeError("llama.cpp router did not acknowledge model unload.")
    while await states() != "unloaded":
        await asyncio.sleep(POLL_INTERVAL)
    return "llama.cpp model '{}' unloaded; it will load again on the next request.".format(model_id)
