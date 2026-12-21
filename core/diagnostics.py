"""Bounded, execution-local diagnostic helpers. Never modify an outbound request."""
import contextlib
import hashlib
import json
import math
import re
import time

_SECRET = re.compile(
    r"""(?i)((?:api[_-]?key|token|password|secret|authorization)["']?\s*[:=]\s*["']?)"""
    r"""[^\s"',;]+""")
_BEARER = re.compile(r"(?i)(bearer\s+)[^\s\"',;]+")
_KEY = re.compile(r"\b(?:sk|pk|ghp|github_pat)-[A-Za-z0-9_-]{8,}\b")
_DATA_TAGS = (r"files|file|documents?|document_reference|workflow_context|history|"
              r"conversation|tool_result|image|summary|context_checkpoint|"
              r"untrusted(?:_input|_data)?|prompt_reference|user_input|context")
_DATA = re.compile(r"(?is)<(" + _DATA_TAGS + r")\b[^>]*>.*</\1\s*>")
_URL = re.compile(r"(?i)\b(?:https?://|data:)[^\s<>\"']+")
_PATH = re.compile(r"(?i)(?<!\w)(?:[a-z]:\\|/(?:home|users|tmp|mnt)/)[^\s<>\"']+")
_OPEN_DATA = re.compile(r"(?is)<(?:" + _DATA_TAGS + r")\b[^>]*>.*")
_JSON_DATA = re.compile(r"(?i)(Available tool schemas:\s*|JSON Schema:\s*)")


def redact(text, secrets=(), limit=2048, sensitive=()):
    text = _DATA.sub("[request-local data REDACTED]", text)
    text = _OPEN_DATA.sub("[request-local data REDACTED: unclosed section]", text)
    for value in sensitive:
        if value:
            text = text.replace(value, "[schema data REDACTED]")
    # Schema/tool definitions can contain arbitrary descriptions, examples and
    # defaults. Preserve surrounding instructions, never log those data values.
    def schema_data(match):
        start = match.end()
        try:
            _, consumed = json.JSONDecoder().raw_decode(text[start:].lstrip())
            whitespace = len(text[start:]) - len(text[start:].lstrip())
            end = start + whitespace + consumed
        except (ValueError, RecursionError):
            end = len(text)
        return match.group(0) + "[schema data REDACTED]", end
    pos = 0
    while True:
        match = _JSON_DATA.search(text, pos)
        if not match:
            break
        replacement, end = schema_data(match)
        text = text[:match.start()] + replacement + text[end:]
        pos = match.start() + len(replacement)
    text = _URL.sub("[reference REDACTED]", text)
    text = _PATH.sub("[file reference REDACTED]", text)
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[credential REDACTED]")
    text = _BEARER.sub(r"\1[REDACTED]", text)
    text = _SECRET.sub(r"\1[REDACTED]", text)
    text = _KEY.sub("[REDACTED]", text)
    return text[:limit] + (" [truncated]" if len(text) > limit else "")


def request_metadata(payload):
    """Extract only allowlisted, non-content metadata from an outbound body."""
    messages = payload.get("messages")
    messages = messages if isinstance(messages, list) else []
    images = 0
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            images += sum(isinstance(item, dict) and item.get("type") in
                          ("image_url", "input_image", "image") for item in content)
    sampling = {}
    for key in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                "frequency_penalty", "presence_penalty", "max_tokens", "max_completion_tokens", "seed"):
        value = payload.get(key)
        if type(value) in (int, float) and abs(value) < 10**12:
            sampling[key] = value
    tools = payload.get("tools")
    return {
        "messages": len(messages), "images": images,
        "tools": len(tools) if isinstance(tools, list) else 0,
        "sampling": sampling,
        "structured": isinstance(payload.get("response_format"), dict),
    }


class Profiler:
    """Fixed-name aggregate only; stages can overlap and must not be summed."""
    def __init__(self):
        self.started_wall = time.perf_counter()
        self.started_cpu = time.thread_time()
        self.stages = {}
        self.provider = {}

    def provider_timings(self, timings):
        for key in ("prompt_ms", "predicted_ms"):
            value = timings.get(key)
            if type(value) in (int, float) and 0 <= value <= 10**12 and math.isfinite(value):
                total = self.provider.setdefault(key, [0, 0.0])
                total[0] += 1
                total[1] += value

    @contextlib.contextmanager
    def measure(self, name):
        wall, cpu = time.perf_counter(), time.thread_time()
        try:
            yield
        finally:
            totals = self.stages.setdefault(name, [0, 0.0, 0.0])
            totals[0] += 1
            totals[1] += time.perf_counter() - wall
            totals[2] += time.thread_time() - cpu

    def summary(self):
        return {
            "total_elapsed_ms": round((time.perf_counter() - self.started_wall) * 1000, 3),
            "total_thread_cpu_ms": round((time.thread_time() - self.started_cpu) * 1000, 3),
            "unavailable": ["wire_json_serialization", "browser_processing"],
            "qualification": "thread CPU can include other coroutines; nested stages overlap",
            "provider_reported_ms": {key: {"count": value[0], "total_ms": round(value[1], 3)}
                                     for key, value in self.provider.items()},
            "stages": {key: {"count": value[0], "elapsed_ms": round(value[1] * 1000, 3),
                             "thread_cpu_ms": round(value[2] * 1000, 3)}
                       for key, value in sorted(self.stages.items())},
        }


def prompt_view(payload, components, secrets=(), sensitive=()):
    """Sanitize the actual leading outbound system message, retaining provenance."""
    messages = payload.get("messages")
    first = messages[0] if isinstance(messages, list) and messages else None
    system = first.get("content", "") if isinstance(first, dict) and first.get("role") == "system" else ""
    if not isinstance(system, str):
        return None
    digest = hashlib.sha256(system.encode("utf-8")).digest()
    names = [name for name in ("custom", "operational", "protocol")
             if components.get(name) and components[name] in system]
    provenance = ", ".join(names) + ("; additional outbound instructions" if system else "") if names else (
        "outbound system; component provenance unavailable" if system else "empty")
    display = redact(system, secrets, sensitive=sensitive) if system else "[no system message]"
    return digest, provenance, display
