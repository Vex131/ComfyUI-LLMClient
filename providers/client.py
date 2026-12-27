"""Stable provider client API and cross-provider streaming orchestration.

Engine-specific protocol and state live in focused modules. The facade retains
historical callable names and shared cache identities for existing callers.
"""
import asyncio
import json
import time
from contextlib import AsyncExitStack, asynccontextmanager
import aiohttp

from . import accounting, capabilities, discovery, lifecycle
from .profiles import CAPABILITIES
from .transport import (normalize_root, origin_root, transport_is_safe, resolve_key,
                        _host_is_private, _headers, _get_json, _post, credstore,
                        _PRIVATE_HOSTS, _PRIVATE_NETWORKS)
from .errors import (ContextOverflowError, UnsupportedJSONError, provider_connection_error,
                     provider_http_error, _context_overflow)
from .state import (_native_instances, _native_results, _bounded_put, _instance_key,
                    _valid_count, reliable_context)
from .capabilities import (validate_image_limit, json_response_format,
                           native_schema_compatible, use_native_json, build_chat_payload)
from .accounting import normalize_usage
from .adapters.strata import _strata_count_body
from .adapters.llamacpp import _router_states
from .adapters.vllm import _vllm_sleep_levels, _sleeping, ensure_vllm_awake
from .lifecycle import UNLOAD_TIMEOUT, POLL_INTERVAL
try:
    from ..core.context import validate_request, effective_capacity
    from ..core import execution_events, continuation
except ImportError:
    from core.context import validate_request, effective_capacity
    from core import execution_events, continuation


MAX_REQUEST_BYTES = None  # Optional provider transport bound; no extension-wide default.

def validate_request_size(payload):
    return capabilities.validate_request_size(payload, maximum=MAX_REQUEST_BYTES)


async def probe(session, base_url: str, api_key: str) -> dict:
    return await discovery.probe(session, base_url, api_key, _get_json=_get_json)


async def count_chat(session, base_url, api_key, payload):
    return await accounting.count_chat(
        session, base_url, api_key, payload, probe=probe, _headers=_headers,
        _get_json=_get_json, validate_request_size=validate_request_size,
        validate_image_limit=validate_image_limit)


async def unload_command(session, base_url: str, api_key: str, profile: str, mode: str, model_id: str) -> str:
    try:
        return await lifecycle.unload_command(session, base_url, api_key, profile, mode, model_id,
                                              poll_interval=POLL_INTERVAL)
    finally:
        _native_instances.pop(_instance_key(base_url, api_key), None)


@asynccontextmanager
async def stream_post(session, url, api_key, payload, request_usage=False, on_request=None, on_count=None,
                      context_target=None):
    try:
        async with _stream_post(session, url, api_key, payload, request_usage, on_request, on_count,
                                context_target) as resp:
            yield resp
    except TimeoutError:
        execution_events.request_failed("timeout")
        raise TimeoutError(
            "LLM provider request timed out. Check the server or increase timeout_seconds "
            "in LLM Model Config.") from None
    except BaseException as exc:
        execution_events.request_failed("cancelled" if isinstance(exc, asyncio.CancelledError) else "failed")
        raise


@asynccontextmanager
async def _stream_post(session, url, api_key, payload, request_usage=False, on_request=None, on_count=None,
                       context_target=None):
    body = dict(payload, stream=True)
    purpose = execution_events.take_request_purpose()
    if request_usage:
        body["stream_options"] = {"include_usage": True}
    for _ in range(4):
        with execution_events.profile("request_size_validation_serialization"):
            validate_request_size(body)
        validate_image_limit(url.removesuffix("/chat/completions"), body)
        estimate = on_request(body) if on_request else None
        base_url = url.removesuffix("/chat/completions")
        provider_bytes = capabilities.model_request_limit(base_url, body.get("model"))
        if provider_bytes is not None:
            capabilities.validate_request_size(body, maximum=provider_bytes)
        result = await count_chat(session, base_url, api_key, body)
        if on_count:
            observation = await accounting.visual_observation(session, base_url, api_key, body, count_chat, result)
            on_count(dict(result or {}, _visual_observation=observation) if observation else result)
        provider_capacity = reliable_context(base_url, api_key, body.get("model"))
        validate_request(body.get("messages"), body.get("tools"),
                         {"max_context": context_target, "max_tokens": body.get("max_tokens")},
                         native_count=result, provider_capacity=provider_capacity)
        async with AsyncExitStack() as stack:
            try:
                capacity = effective_capacity(context_target, provider_capacity)
                instance = _native_instances.get(_instance_key(base_url, api_key))
                adapter = (instance.get("profile", "generic") if instance and
                           instance.get("expires", 0) > time.monotonic() else "generic")
                execution_events.prepare_request(body, api_key, adapter, purpose)
                execution_events.call("request_start", result, estimate, capacity, purpose)
                stack.callback(execution_events.call, "request_end")
                epoch = (instance.get("generation") if instance and
                         instance.get("expires", 0) > time.monotonic() else None)
                scope = continuation.observe(url, api_key, body, epoch)
                if scope is not None:
                    execution_events.call("cache_status", scope.status, scope.reason)
                execution_events.call("request_sent")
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
            execution_events.request_rejected(resp.status)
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
                      should_interrupt=None, stats=None, compaction=False, context_target=None,
                      require_complete=False, on_finish_reason=None) -> tuple[str, str]:
    root = normalize_root(base_url)
    text = ""
    reasoning = ""
    complete = False
    request = stats.start(payload, compaction) if stats else None
    on_request = (lambda body: (stats.update_payload(request, body), request["estimate"])[1]) if stats else None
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
                if request is not None:
                    request["outcome"] = "cancelled"
                else:
                    execution_events.request_failed("cancelled")
                if require_complete:
                    raise asyncio.CancelledError()
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                complete = True
                if request is not None:
                    request["stream_complete"] = True
                break
            chunk = json.loads(data)
            if stats:
                stats.chunk(request, chunk)
            choices = chunk.get("choices") or []
            if choices and isinstance(choices[0].get("finish_reason"), str) and choices[0]["finish_reason"]:
                complete = True
                if on_finish_reason is not None:
                    on_finish_reason(choices[0]["finish_reason"])
            delta = choices[0].get("delta", {}) if choices else {}
            content = delta.get("content")
            if content:
                text += content
            thought = delta.get("reasoning_content") or delta.get("reasoning")
            if thought:
                reasoning += thought
            on_chunk(len(text))
        if require_complete and not complete:
            raise RuntimeError("Provider stream ended before completion.")
    if stats:
        stats.finish(request)
    return text, reasoning
