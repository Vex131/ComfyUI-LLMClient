import ipaddress
import json
import re
from contextlib import AsyncExitStack, asynccontextmanager
from urllib.parse import urlsplit

import aiohttp

from . import credstore
from .profiles import CAPABILITIES

_PRIVATE_HOSTS = ("127.0.0.1", "localhost", "::1")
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
        message += " Provider response: " + detail[:500]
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
    entries = data.get("data", []) if isinstance(data, dict) else []
    for entry in entries:
        model_id = entry.get("id")
        if not model_id:
            continue
        capabilities = entry.get("capabilities") or {}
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
        models.append({"id": model_id, "vision": vision, "reasoning": None,
                       "reasoning_efforts": list(dict.fromkeys(reasoning_modes))})

    profile = "generic"
    context = None
    health = await _get_json(session, origin + "/health", headers)
    props = await _get_json(session, origin + "/props", headers)
    if isinstance(health, dict) and health.get("service") == "strata":
        profile = "strata"
        if isinstance(props, dict):
            context = props.get("total_n_ctx") or props.get("slot_n_ctx")
    elif isinstance(props, dict) and ("total_n_ctx" in props or "slot_n_ctx" in props):
        profile = "llamacpp"
        context = props.get("total_n_ctx") or props.get("slot_n_ctx")
    elif isinstance(await _get_json(session, origin + "/is_sleeping", headers), bool):
        profile = "vllm"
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
        if sampling.get("reasoning_effort"):
            payload["reasoning_effort"] = sampling["reasoning_effort"]
    if seed >= 0:
        payload["seed"] = seed
    return payload


@asynccontextmanager
async def stream_post(session, url, api_key, payload, request_usage=False, on_request=None):
    try:
        async with _stream_post(session, url, api_key, payload, request_usage, on_request) as resp:
            yield resp
    except TimeoutError:
        raise TimeoutError(
            "LLM provider request timed out. Check the server or increase timeout_seconds "
            "in LLM Model Config.") from None


@asynccontextmanager
async def _stream_post(session, url, api_key, payload, request_usage=False, on_request=None):
    body = dict(payload, stream=True)
    if request_usage:
        body["stream_options"] = {"include_usage": True}
    for _ in range(4):
        if on_request:
            on_request(body)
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
                      should_interrupt=None, stats=None, compaction=False) -> tuple[str, str]:
    root = normalize_root(base_url)
    text = ""
    reasoning = ""
    request = stats.start(payload, compaction) if stats else None
    on_request = (lambda body: stats.update_payload(request, body)) if stats else None
    async with stream_post(session, root + "/chat/completions", api_key, payload, bool(stats), on_request) as resp:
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


async def _post(session, url: str, headers: dict, json_body: dict = None):
    async with session.post(url, headers=headers, json=json_body, allow_redirects=False) as resp:
        if resp.status in (301, 302, 303, 307, 308):
            raise RuntimeError("HTTP {} redirect from {} not followed for credentialed requests".format(
                resp.status, url))
        if resp.status != 200:
            raise provider_http_error(resp.status, await resp.text())


async def unload_command(session, base_url: str, api_key: str, profile: str, mode: str, model_id: str) -> str:
    capability = CAPABILITIES.get(profile, {}).get("unload")
    if capability is None:
        raise ValueError("Provider '{}' does not expose an unload API".format(profile))

    origin = origin_root(base_url)
    headers = _headers(api_key)

    if capability == "strata":
        if mode == "offload_vram_to_ram":
            raise ValueError("Strata cannot offload weights to RAM; use release_all.")
        if mode == "wake_up":
            await _post(session, origin + "/load", headers, json_body={})
            return "Strata model loaded."
        if mode != "release_all":
            raise ValueError("Unknown unload mode: {}".format(mode))
        await _post(session, origin + "/unload", headers, json_body={})
        return "Strata model unloaded; it will load again on the next request."

    if capability == "sleep":
        if mode == "offload_vram_to_ram":
            await _post(session, origin + "/sleep?level=1", headers)
            return "vLLM sleeping (level 1): weights offloaded to RAM."
        if mode == "release_all":
            await _post(session, origin + "/sleep?level=2", headers)
            return "vLLM sleeping (level 2): weights discarded."
        await _post(session, origin + "/wake_up", headers)
        return "vLLM awake: weights restored."

    try:
        async with session.get(origin + "/models", headers=headers, allow_redirects=False) as resp:
            if resp.status in (301, 302, 303, 307, 308):
                raise RuntimeError("HTTP {} redirect from {} not followed for credentialed requests".format(
                    resp.status, origin + "/models"))
            data = await resp.json() if resp.status == 200 else {}
    except (aiohttp.ClientConnectorCertificateError, aiohttp.ClientConnectorSSLError):
        raise
    except aiohttp.ClientConnectorError:
        raise provider_connection_error(origin) from None
    except (aiohttp.ClientError, ValueError):
        data = {}
    entries = data.get("data", []) if isinstance(data, dict) else []
    if not any("status" in entry for entry in entries):
        raise ValueError("llama.cpp server is not running in router mode (--models-dir), no unload API available")

    if mode == "wake_up":
        await _post(session, origin + "/models/load", headers, json_body={"model": model_id})
        return "llama.cpp model '{}' loaded.".format(model_id)
    await _post(session, origin + "/models/unload", headers, json_body={"model": model_id})
    return "llama.cpp model '{}' unloaded.".format(model_id)
