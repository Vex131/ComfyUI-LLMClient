"""Provider connection and HTTP error classification."""
import json
import re
from urllib.parse import urlsplit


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
