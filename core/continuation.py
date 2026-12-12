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
    if not isinstance(value, dict) or set(value) != {"version", "identity", "config", "prefix", "count", "epoch"}:
        return False
    return (type(value["version"]) is int and value["version"] in (1, 2)
            and all(isinstance(value[k], str) and len(value[k]) == 64
                    and all(c in "0123456789abcdef" for c in value[k])
                    for k in ("identity", "config", "prefix"))
            and type(value["count"]) is int and 0 < value["count"] <= 1000000
            and (value["epoch"] is None or
                 (isinstance(value["epoch"], str) and len(value["epoch"]) == 64
                  and all(c in "0123456789abcdef" for c in value["epoch"]))))


class Scope:
    def __init__(self, prior, policy, mode="direct"):
        self.prior = prior if valid(prior) else None
        self.policy = policy
        self.mode = mode
        self.request_count = 0
        self.boundary = None
        self.status = "disabled" if policy == "disabled" else "unavailable"
        self.reason = "tracking_disabled" if policy == "disabled" else "no_prior_boundary"

    def observe(self, url, key, body, epoch):
        if self.policy == "disabled":
            return
        messages = body.get("messages")
        if not isinstance(messages, list):
            return
        identity = _digest([url, key])
        config = _digest([self.mode, {k: v for k, v in body.items() if k not in _IGNORED}])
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
            if prior["version"] != 2:
                self.status, self.reason = "invalidated", "boundary_version_changed"
            elif prior["identity"] != identity or prior["config"] != config:
                self.status, self.reason = "invalidated", "request_configuration_changed"
            elif prior["epoch"] is not None and epoch_hash != prior["epoch"]:
                self.status, self.reason = "invalidated", "discovery_epoch_changed_or_unknown"
            elif prior_prefix != prior["prefix"]:
                self.status, self.reason = "invalidated", "structural_prefix_changed"
            elif prior["epoch"] is None or epoch_hash is None:
                self.status, self.reason = "unavailable", "discovery_epoch_unknown"
            else:
                self.status, self.reason = "unverified", "structural_prefix_matches_eviction_unknown"
        if invalidation:
            self.status, self.reason = invalidation
        self.request_count = min(2, self.request_count + 1)
        self.boundary = ((identity, config, prefix, len(messages), epoch_hash)
                         if self.request_count == 1 and len(messages) < 1000000 else None)
        if self.request_count > 1 and self.status != "invalidated":
            self.status, self.reason = "unavailable", "multiple_request_boundary"
        elif self.mode == "agent" and self.status != "invalidated":
            self.status, self.reason = "unavailable", "agent_boundary_unverified"

    def finish(self, assistant, *, direct):
        # Repair, compaction, fallback and agent intermediate requests may not
        # correspond to the canonical next conversation representation. Even
        # a single-request candidate is checked against the next actual payload.
        if self.policy == "disabled" or not direct or self.request_count != 1 or self.boundary is None:
            return None
        identity, config, prefix, count, epoch = self.boundary
        return {"version": 2, "identity": identity, "config": config,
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
