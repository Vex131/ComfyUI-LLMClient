"""Execution-local, advisory structural continuity; never a provider cache handle."""
import contextvars
import hashlib
import hmac
import json
import secrets
from contextlib import contextmanager

_current = contextvars.ContextVar("llmclient_continuation", default=None)
_KEY = secrets.token_bytes(32)
_IGNORED = {"messages", "temperature", "top_p", "top_k", "seed", "max_tokens",
            "min_p", "repetition_penalty", "frequency_penalty", "presence_penalty",
            "stream", "stream_options"}


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hmac.new(_KEY, encoded, hashlib.sha256).hexdigest()


def _step(previous, message):
    digest = hmac.new(_KEY, bytes.fromhex(previous), hashlib.sha256)
    encoder = json.JSONEncoder(sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    for part in encoder.iterencode(message):
        digest.update(part.encode("utf-8"))
    return digest.hexdigest()


def valid(value):
    if not isinstance(value, dict):
        return False
    fields = {"version", "identity", "config", "prefix", "count", "epoch"}
    if value.get("version") == 3:
        fields.add("components")
    if set(value) != fields:
        return False
    components = value.get("components")
    if value["version"] == 3 and (not isinstance(components, dict)
            or set(components) != {"model", "tools", "format", "reasoning", "system"}
            or any(not isinstance(v, str) or len(v) != 64
                   or any(c not in "0123456789abcdef" for c in v) for v in components.values())):
        return False
    return (type(value["version"]) is int and value["version"] in (1, 2, 3)
            and all(isinstance(value[k], str) and len(value[k]) == 64
                    and all(c in "0123456789abcdef" for c in value[k])
                    for k in ("identity", "config", "prefix"))
            and type(value["count"]) is int and 0 < value["count"] <= 1000000
            and (value["epoch"] is None or
                 (isinstance(value["epoch"], str) and len(value["epoch"]) == 64
                  and all(c in "0123456789abcdef" for c in value["epoch"]))))


class Scope:
    def __init__(self, prior, mode="direct"):
        self.prior = prior if valid(prior) else None
        self.mode = mode
        self.request_count = 0
        self.boundary = None
        self.status = "unavailable"
        self.reason = "no_prior_boundary"

    def observe(self, url, key, body, epoch):
        messages = body.get("messages")
        if not isinstance(messages, list):
            return
        identity = _digest([url, key])
        config_body = {k: v for k, v in body.items() if k not in _IGNORED}
        config = _digest(config_body)
        components = {
            "model": _digest(body.get("model")),
            "tools": _digest([body.get("tools"), body.get("tool_choice")]),
            "format": _digest(body.get("response_format")),
            "reasoning": _digest(body.get("reasoning_effort")),
            "system": _digest(messages[0] if messages and messages[0].get("role") == "system" else None),
        }
        epoch_hash = _digest(epoch) if epoch is not None else None
        prior = self.prior
        invalidation = (self.status, self.reason) if self.status == "invalidated" else None
        prefix = _digest("llmclient-continuation-v2")
        prior_prefix = None
        for index, message in enumerate(messages, 1):
            prefix = _step(prefix, message)
            if prior and index == prior["count"]:
                prior_prefix = prefix
        if prior:
            if prior["version"] not in (2, 3):
                self.status, self.reason = "invalidated", "boundary_version_changed"
            elif prior["identity"] != identity:
                self.status, self.reason = "invalidated", "provider_identity_changed"
            elif prior["version"] == 3 and prior["components"]["model"] != components["model"]:
                self.status, self.reason = "invalidated", "model_identity_changed"
            elif prior["version"] == 3 and prior["components"]["tools"] != components["tools"]:
                self.status, self.reason = "invalidated", "tool_schemas_changed"
            elif prior["version"] == 3 and prior["components"]["format"] != components["format"]:
                self.status, self.reason = "invalidated", "structured_output_changed"
            elif prior["version"] == 3 and prior["components"]["reasoning"] != components["reasoning"]:
                self.status, self.reason = "invalidated", "request_configuration_changed"
            elif prior["version"] == 3 and prior["components"]["system"] != components["system"]:
                self.status, self.reason = "invalidated", "effective_system_instructions_changed"
            elif prior["config"] != (config if prior["version"] == 3 else _digest([self.mode, config_body])):
                self.status, self.reason = "invalidated", "request_configuration_changed"
            elif prior["epoch"] is not None and epoch_hash is not None and epoch_hash != prior["epoch"]:
                self.status, self.reason = "invalidated", "provider_lifecycle_changed"
            elif prior_prefix != prior["prefix"]:
                self.status, self.reason = "invalidated", "structural_prefix_changed"
            elif prior["epoch"] is None or epoch_hash is None:
                self.status, self.reason = "unavailable", "discovery_epoch_unknown"
            else:
                self.status, self.reason = "unverified", "structural_prefix_matches_eviction_unknown"
        if invalidation:
            self.status, self.reason = invalidation
        self.request_count = min(2, self.request_count + 1)
        self.boundary = ((identity, config, prefix, len(messages), epoch_hash, components)
                         if self.request_count == 1 and len(messages) < 1000000 else None)
        if self.request_count > 1 and self.status != "invalidated":
            self.status, self.reason = "unavailable", "multiple_request_boundary"
        elif self.mode == "agent" and self.status != "invalidated":
            self.status, self.reason = "unavailable", "agent_boundary_unverified"

    def finish(self, assistant, *, direct):
        # Repair, compaction, fallback and agent intermediate requests may not
        # correspond to the canonical next conversation representation. Even
        # a single-request candidate is checked against the next actual payload.
        if not direct or self.request_count != 1 or self.boundary is None:
            return None
        identity, config, prefix, count, epoch, components = self.boundary
        return {"version": 3, "identity": identity, "config": config, "components": components,
                "prefix": _step(prefix, assistant), "count": count + 1, "epoch": epoch}


@contextmanager
def active(scope):
    token = _current.set(scope)
    try:
        yield
    finally:
        _current.reset(token)


def observe(url, key, body, epoch):
    scope = _current.get()
    if scope is not None:
        scope.observe(url, key, body, epoch)
    return scope


def invalidate(reason):
    scope = _current.get()
    if scope is not None and scope.status != "invalidated":
        scope.status, scope.reason = "invalidated", reason
