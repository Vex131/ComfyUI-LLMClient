"""Native token counting, bounded caching and usage normalization."""
import asyncio
import hashlib
import json
import logging
import time
import math
import threading
import os
import sqlite3
from contextlib import closing
from urllib.parse import urlsplit
from collections import OrderedDict
import aiohttp
from .state import _native_instances, _native_results, _instance_key, _valid_count, _bounded_put
from .transport import normalize_root, origin_root
from .adapters.strata import _strata_count_body
from .adapters.llamacpp import _router_states
from .adapters import openai


# Official Chat Completions documents prompt usage and cached tokens as part of
# that prompt: https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
# Compatible proxies are not equivalent. Successful image probes establish
# whether an otherwise unknown selected model actually accepts images.
_PRODUCTION_TTL = 3 * 24 * 60 * 60
_PRODUCTION_LIMIT = 128


def _production_key(base_url, model, width, height, revision):
    root = urlsplit(normalize_root(base_url))
    endpoint = "{}://{}{}".format(root.scheme.lower(), root.netloc.lower(), root.path)
    identity = json.dumps([endpoint, model, revision,
                           "inline-png-default-v1", width, height, 3],
                          separators=(",", ":"))
    return hashlib.sha256(identity.encode()).digest()


def _production_db():
    try:
        from .. import config
    except ImportError:
        import config
    path = config.CACHE_PATH + ".visual.sqlite3"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    db = sqlite3.connect(path, timeout=1)
    try:
        db.execute("CREATE TABLE IF NOT EXISTS observations "
                   "(profile BLOB PRIMARY KEY, observed REAL NOT NULL, tokens INTEGER NOT NULL)")
    except BaseException:
        db.close()
        raise
    return db


def _production_revision(base_url, api_key, model):
    try:
        from .. import config
    except ImportError:
        import config
    metadata = next((item for item in config.cached_models(base_url)
                      if isinstance(item, dict) and item.get("id") == model), {})
    instance = _native_instances.get(_instance_key(base_url, api_key))
    fresh = bool(instance and instance.get("expires", 0) > time.monotonic())
    live_metadata = instance.get("model_metadata", {}).get(model) if fresh else None
    if isinstance(live_metadata, dict):
        # An absent live revision is unknown, not permission to keep an old one.
        metadata = live_metadata
    revision = metadata.get("revision")
    processor = metadata.get("vision_processor_revision")
    revision = revision.strip() if isinstance(revision, str) and revision.strip() else None
    processor = processor.strip() if isinstance(processor, str) and processor.strip() else None
    contract = completed_input_contract(base_url, api_key, model)
    if contract is not None and contract.version != "openai-chat-inclusive-v1":
        revision = json.dumps([revision, contract.version, contract.serving_identity], separators=(",", ":"))
    if revision or processor:
        return json.dumps([revision, processor], separators=(",", ":"))
    if fresh and live_metadata is None:
        revision = instance.get("model_revisions", {}).get(model)
        if isinstance(revision, str) and revision:
            return json.dumps([revision, None], separators=(",", ":"))
    return "unknown"


def _revision_ttl(revision):
    """A partial revision cannot detect replacement of the unknown component."""
    try:
        parts = json.loads(revision)
        complete = (isinstance(parts, list) and len(parts) == 2
                    and all(isinstance(part, str) and part.strip() for part in parts))
        if complete:
            # A serving-contract identity is known even when the weights are not.
            try:
                wrapped = json.loads(parts[0])
            except (TypeError, ValueError):
                wrapped = None
            if isinstance(wrapped, list) and len(wrapped) == 3:
                complete = isinstance(wrapped[0], str) and bool(wrapped[0].strip())
    except (TypeError, ValueError):
        complete = False
    return 30 * 24 * 60 * 60 if complete else _PRODUCTION_TTL


def production_saved(base_url, model, width, height, revision="unknown"):
    try:
        with closing(_production_db()) as db:
            row = db.execute("SELECT observed, tokens FROM observations WHERE profile = ?",
                             (_production_key(base_url, model, width, height, revision),)).fetchone()
        if (row and type(row[0]) in (float, int) and type(row[1]) is int
                and 0 <= time.time() - row[0] <= _revision_ttl(revision)
                and 1 <= row[1] <= 10**7):
            return row[1]
    except (OSError, sqlite3.Error, ValueError):
        pass
    return None


def _production_store(base_url, model, width, height, tokens, revision):
    try:
        with closing(_production_db()) as db:
            with db:
                db.execute("INSERT OR REPLACE INTO observations VALUES (?, ?, ?)",
                           (_production_key(base_url, model, width, height, revision), time.time(), tokens))
                db.execute("DELETE FROM observations WHERE profile NOT IN "
                           "(SELECT profile FROM observations ORDER BY observed DESC LIMIT ?)",
                            (_PRODUCTION_LIMIT,))
        return True
    except (OSError, sqlite3.Error, ValueError):
        return False


def _persistent_estimator(base_url, api_key, model, fallback_estimator, payload=None):
    cached = {}
    def status(width, height, fallback):
        if ((payload is None or visual_preprocessing_compatible(payload))
                and completed_input_contract(base_url, api_key, model) is not None):
            revision = _production_revision(base_url, api_key, model)
            key = (revision, width, height)
            if key not in cached:
                saved = production_saved(base_url, model, width, height, revision)
                # Another estimator in this same request may create the profile.
                # Never retain a negative lookup across calibration.
                if saved is not None:
                    cached[key] = saved
            else:
                saved = cached[key]
            if saved is not None:
                return {"estimate": saved, "source": "calibrated", "confidence": "empirical",
                        "observations": 3, "reason": "saved_unknown_revision" if revision == "unknown"
                        else "saved_revision"}
        if hasattr(fallback_estimator, "status"):
            return fallback_estimator.status(width, height, fallback)
        return {"estimate": fallback_estimator(width, height, fallback), "source": "generic",
                "confidence": "heuristic", "observations": 0, "reason": None}
    def estimate(width, height, fallback):
        return status(width, height, fallback)["estimate"]
    estimate.status = status
    estimate.invalidate = cached.clear
    return estimate


def _official_visual_contract(base_url, model):
    parts = urlsplit(normalize_root(base_url))
    if (parts.scheme != "https" or parts.netloc.lower() != "api.openai.com"
            or parts.path != "/v1" or parts.query or parts.fragment):
        return False
    try:
        try:
            from .. import config
        except ImportError:
            import config
    except ImportError:
        return False
    return any(item.get("id") == model and item.get("vision") is not False
               for item in config.cached_models(base_url) if isinstance(item, dict))


def completed_input_contract(base_url, api_key, model):
    """A completed-usage capability is independent of native count eligibility."""
    if _official_visual_contract(base_url, model):
        return openai.completed_contract()
    instance = _native_instances.get(_instance_key(base_url, api_key))
    if not instance or instance.get("expires", 0) <= time.monotonic():
        return None
    contract = instance.get("completed_input_contracts", {}).get(model)
    if contract is not None and contract.visual_expansion and contract.includes_cached:
        return contract
    return None


def _complete_prompt_usage(usage):
    normalized = openai.complete_input(usage)
    return normalized["occupied"] if normalized is not None else None


async def _interruptible(coro, interrupt):
    task = asyncio.create_task(coro)
    try:
        while True:
            done, _ = await asyncio.wait((task,), timeout=0.2)
            if done:
                return await task
            if interrupt:
                interrupt()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def calibrate_frame(session, base_url, api_key, model, image, width, height, interrupt=None,
                          timeout_seconds=300, allow_two=True):
    """At most six short inference requests; never include user text or references."""
    contract = completed_input_contract(base_url, api_key, model)
    if contract is None:
        return {"reason": "unverified_visual_usage", "probe_requests": 0}
    revision = _production_revision(base_url, api_key, model)
    if production_saved(base_url, model, width, height, revision) is not None:
        return {"reason": "saved_unknown_revision" if revision == "unknown" else "saved_revision",
                "probe_requests": 0}
    from .transport import _headers
    from .errors import provider_http_error
    from .capabilities import validate_request_size, validate_image_limit, model_request_limit
    count = 0
    images = image if isinstance(image, list) else [image]
    if not images:
        return {"reason": "no_representative_frames", "probe_requests": 0}
    if not allow_two:
        return {"reason": "two_image_probe_not_allowed", "probe_requests": 0}
    first, last = images[0], images[-1]
    requests = [[], [first], [first], [last], [last], [first, last]]
    counts = []

    async def request(body):
        async with session.post(normalize_root(base_url) + "/chat/completions",
                                json=body, headers=_headers(api_key),
                                timeout=aiohttp.ClientTimeout(total=min(30, timeout_seconds)),
                                allow_redirects=False) as response:
            if response.status != 200:
                raise provider_http_error(response.status, await response.text())
            return await response.json(content_type=None)

    for attached in requests:
        if interrupt:
            interrupt()
        body = {"model": model, "messages": [{"role": "user", "content":
                [{"type": "text", "text": "Reply OK."}] + attached}],
                 "max_tokens": 1, "stream": False}
        if not validate_image_limit(base_url, body, strict=False):
            return {"reason": "probe_image_limit", "probe_requests": count}
        try:
            validate_request_size(body, maximum=model_request_limit(base_url, model))
        except ValueError:
            # The isolated two-frame probe can exceed a bound even when the
            # final one-frame request is valid. Never dispatch an oversized probe.
            return {"reason": "probe_payload_limit", "probe_requests": count}
        count += 1
        data = await _interruptible(request(body), interrupt)
        usage = data.get("usage") if isinstance(data, dict) else None
        if not isinstance(usage, dict):
            return {"reason": "missing_usage", "probe_requests": count}
        normalized = contract.normalize(usage)
        if normalized is None:
            return {"reason": "incomplete_or_cached_usage", "probe_requests": count}
        counts.append(normalized["occupied"])
    control, *visual = counts
    increments = [value - control for value in visual]
    singles, combined = increments[:4], increments[4]
    if min(singles) <= 0 or combined < max(singles) * 1.5 or combined > max(singles) * 3:
        return {"reason": "contradictory_scaling", "probe_requests": count}
    if max(singles) > min(singles) * 1.5:
        return {"reason": "inconsistent_usage", "probe_requests": count}
    if not _production_store(base_url, model, width, height, math.ceil(max(visual[:4]) * 1.2), revision):
        return {"reason": "cache_unavailable", "probe_requests": count}
    return {"reason": "calibrated_unknown_revision" if revision == "unknown" else "calibrated_revision",
            "probe_requests": count}


class VisualCalibration:
    """Bounded, process-local numeric evidence; callers must establish semantics.

    A revision and preprocessing identifier are mandatory. Every visual input
    must use the stated dimensions and preprocessing. Values retained are
    numeric only. Callers must supply a proven non-visual lower bound, or zero.
    """

    def __init__(self, *, maximum=128, ttl=3600):
        self._maximum = maximum
        self._ttl = ttl
        self._lock = threading.Lock()
        self._entries = OrderedDict()

    @staticmethod
    def _key(endpoint, model, revision, preprocessing, width, height):
        if (not all(isinstance(x, str) and x.strip()
                    for x in (endpoint, model, revision, preprocessing))
                or type(width) is not int or type(height) is not int
                or not 0 < width <= 100000 or not 0 < height <= 100000):
            return None
        identity = json.dumps([normalize_root(endpoint), model, revision, preprocessing, width, height],
                              ensure_ascii=True, separators=(",", ":"))
        return hashlib.sha256(identity.encode("utf-8")).digest()

    def observe(self, endpoint, model, revision, preprocessing, width, height, *,
                prompt_tokens, text_tokens, image_count, complete_occupancy=False):
        """Record one successful complete request, returning whether it was accepted."""
        key = self._key(endpoint, model, revision, preprocessing, width, height)
        if (key is None or complete_occupancy is not True
                or not _valid_count(prompt_tokens, 1) or not _valid_count(text_tokens)
                or not _valid_count(image_count, 1)
                or text_tokens >= prompt_tokens or image_count > 100000):
            return False
        residual = (prompt_tokens - text_tokens) / image_count
        if not 1 <= residual <= 10**7:
            return False
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            values = [(when, value) for when, value in (entry or [])
                      if 0 <= now - when <= self._ttl]
            values.append((now, residual))
            self._entries[key] = values[-8:]
            self._entries.move_to_end(key)
            while len(self._entries) > self._maximum:
                self._entries.popitem(last=False)
        return True

    def estimate(self, endpoint, model, revision, preprocessing, width, height, fallback):
        """Return a conservative estimate; three consistent observations can lower it."""
        return self.status(endpoint, model, revision, preprocessing, width, height, fallback)["estimate"]

    def status(self, endpoint, model, revision, preprocessing, width, height, fallback):
        """Return numeric, redacted evidence for one compatible representation."""
        key = self._key(endpoint, model, revision, preprocessing, width, height)
        if key is None:
            return {"estimate": fallback, "source": "generic", "confidence": "heuristic",
                    "observations": 0, "reason": "invalid_profile"}
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            values = [value for when, value in (entry or [])
                      if 0 <= now - when <= self._ttl]
            if not values:
                self._entries.pop(key, None)
                return {"estimate": fallback, "source": "generic", "confidence": "heuristic",
                        "observations": 0, "reason": "no_fresh_observations"}
            self._entries.move_to_end(key)
        highest = max(values)
        # Contradictory observations never lower the generic allowance.
        if len(values) < 3 or highest > min(values) * 1.5:
            estimate = max(fallback, math.ceil(highest * 1.2))
            return {"estimate": estimate, "source": "calibrated" if estimate > fallback else "generic",
                    "confidence": "provisional", "observations": len(values),
                    "reason": "insufficient_or_inconsistent_observations"}
        return {"estimate": math.ceil(highest * 1.2), "source": "calibrated",
                "confidence": "empirical", "observations": len(values), "reason": None}


visual_calibration = VisualCalibration(ttl=300)


def visual_scope(base_url, api_key, model):
    """Return a short-lived discovery-scoped identity, or None when unknown."""
    instance_key = _instance_key(base_url, api_key)
    instance = _native_instances.get(instance_key)
    if (not instance or instance.get("expires", 0) <= time.monotonic()
            or model not in instance.get("models", ())):
        return None
    generation = instance.get("generation")
    if generation is None:
        return None
    epoch = instance.get("visual_epochs", {}).get(model, 0)
    return (base_url, model, "discovery:{}:{}".format(generation, epoch), "inline-png-default-v1")


def qualify_visual_usage(base_url, api_key, model, *, generation):
    """Bind independently verified complete visual usage to a live discovery.

    This internal trust boundary performs no provider discovery or verification.
    The caller must verify the deployed implementation and its usage contract.
    """
    instance = _native_instances.get(_instance_key(base_url, api_key))
    if (not instance or instance.get("expires", 0) <= time.monotonic()
            or instance.get("generation") != generation
            or model not in instance.get("models", ())):
        return False
    instance.setdefault("verified_visual_usage", {})[model] = generation
    return True


def _visual_usage_qualified(instance, model):
    return bool(instance and
                instance.get("verified_visual_usage", {}).get(model) == instance.get("generation")
                and instance.get("generation") is not None)


def visual_preprocessing_compatible(payload):
    """Only the application's default inline-PNG processing is understood."""
    if not isinstance(payload, dict):
        return False
    allowed = {"model", "messages", "stream", "stream_options", "temperature", "top_p", "top_k",
               "min_p", "repetition_penalty",
               "max_tokens", "max_completion_tokens", "seed", "reasoning_effort", "tools",
               "tool_choice", "response_format", "stop", "presence_penalty", "frequency_penalty",
               "user", "n"}
    return not (set(payload) - allowed)


def visual_estimator(base_url, api_key, model, payload=None):
    def status(width, height, fallback):
        if payload is not None and not visual_preprocessing_compatible(payload):
            return {"estimate": fallback, "source": "generic", "confidence": "heuristic",
                    "observations": 0, "reason": "preprocessing_override"}
        scope = visual_scope(base_url, api_key, model)
        instance = _native_instances.get(_instance_key(base_url, api_key))
        if not scope or not _visual_usage_qualified(instance, model):
            return {"estimate": fallback, "source": "generic", "confidence": "heuristic",
                    "observations": 0, "reason": "unverified_visual_usage"}
        if instance.get("visual_text_controls", {}).get(model, 0) < 3:
            return {"estimate": fallback, "source": "generic", "confidence": "heuristic",
                    "observations": 0, "reason": "insufficient_text_controls"}
        return visual_calibration.status(*scope, width, height, fallback)

    def estimate(width, height, fallback):
        return status(width, height, fallback)["estimate"]
    estimate.status = status
    return _persistent_estimator(base_url, api_key, model, estimate, payload)


async def visual_observation(session, base_url, api_key, payload, count_chat, native_count=None):
    """Count a text-only projection, without sending image bytes to the counter."""
    if not visual_preprocessing_compatible(payload):
        return None
    scope = visual_scope(base_url, api_key, payload.get("model"))
    if scope is None:
        return None
    instance_key = _instance_key(base_url, api_key)
    instance = _native_instances[instance_key]
    if not _visual_usage_qualified(instance, payload.get("model")):
        return None
    generation = instance["generation"]
    common = {"scope": scope, "instance": instance_key, "generation": generation}
    try:
        from ..core.context import image_dimensions
    except ImportError:
        from core.context import image_dimensions
    projected, dimensions = [], []
    for message in payload.get("messages", []):
        if not isinstance(message, dict):
            return None
        content = message.get("content")
        if not isinstance(content, list):
            projected.append(message)
            continue
        parts = []
        for part in content:
            if not isinstance(part, dict):
                return None
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif part.get("type") == "image_url":
                image = part.get("image_url")
                if (not isinstance(image, dict) or set(image) - {"url", "detail"}
                        or set(part) - {"type", "image_url"} or image.get("detail", "auto") != "auto"
                        or not isinstance(image.get("url"), str)
                        or not image["url"].startswith("data:image/png;base64,")):
                    return None
                size = image_dimensions(image)
                if size is None:
                    return None
                dimensions.append(size)
            else:
                return None
        projected.append(dict(message, content="".join(parts)))
    if not dimensions:
        if (isinstance(native_count, dict) and native_count.get("status") == "ok"
                and native_count.get("equivalent") is True
                and native_count.get("authoritative") is True
                and _valid_count(native_count.get("tokens"), 1)
                and not payload.get("tools")):
            return dict(common, control=native_count["tokens"])
        return None
    # Dividing a request total among multiple images is not an upper bound for
    # any individual image. Learn only from a single-image ordinary request.
    if len(dimensions) != 1 or payload.get("tools"):
        return None
    text_payload = dict(payload, messages=projected)
    result = await count_chat(session, base_url, api_key, text_payload)
    if not (isinstance(result, dict) and result.get("status") == "ok"
            and result.get("equivalent") is True and result.get("authoritative") is True
            and _valid_count(result.get("tokens"), 1)):
        return None
    return dict(common, width=dimensions[0][0], height=dimensions[0][1],
                count=1, projected=result["tokens"])


def observe_completed(observation, usage, *, raw_usage=None):
    """Accept only explicitly qualified, internally consistent inclusive usage."""
    if not isinstance(observation, dict) or not isinstance(usage, dict):
        return False
    instance = _native_instances.get(observation.get("instance"))
    if (not instance or instance.get("expires", 0) <= time.monotonic()
            or instance.get("generation") != observation.get("generation")):
        return False
    if not _visual_usage_qualified(instance, observation["scope"][1]):
        return False
    prompt, completion, total = (usage.get("prompt_tokens"), usage.get("completion_tokens"),
                                 usage.get("total_tokens"))
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if (not all(_valid_count(value) for value in (prompt, completion, total, cached))
            or total != prompt + completion or cached > prompt):
        return False
    # Validate every reported disjoint breakdown and reject conflicting aliases.
    def values(names, sources):
        return [source[name] for source in sources if isinstance(source, dict)
                for name in names if name in source]
    raw_usage = raw_usage if isinstance(raw_usage, dict) else usage
    raw_details = raw_usage.get("prompt_tokens_details")
    sources = (details, usage, raw_details, raw_usage)
    if any(name in raw_usage and not _valid_count(raw_usage[name])
           for name in ("prompt_tokens", "completion_tokens", "total_tokens")):
        return False
    reads = values(("cached_tokens", "prompt_cache_hit_tokens", "cache_read_input_tokens"), sources)
    writes = values(("cache_write_tokens", "cache_created_input_tokens", "cache_creation_input_tokens"),
                    sources)
    noncached = values(("noncached_input_tokens", "input_tokens", "prompt_cache_miss_tokens"), sources)
    for group in (reads, writes, noncached):
        if any(not _valid_count(value) for value in group) or len(set(group)) > 1:
            return False
    write = writes[0] if writes else 0
    if cached + write > prompt or (noncached and noncached[0] + cached + write != prompt):
        return False
    # Without a verified inclusive-cache contract, cached requests cannot
    # establish complete occupancy, regardless of their reported arithmetic.
    if cached or write:
        return False
    model = observation["scope"][1]
    epoch = instance.get("visual_epochs", {}).get(model, 0)
    if observation["scope"][2] != "discovery:{}:{}".format(instance["generation"], epoch):
        return False
    controls = instance.setdefault("visual_text_controls", {})
    if "control" in observation:
        if prompt != observation["control"]:
            controls.pop(model, None)
            epochs = instance.setdefault("visual_epochs", {})
            epochs[model] = epochs.get(model, 0) + 1
            return False
        controls[model] = min(3, controls.get(model, 0) + 1)
        return False
    if controls.get(model, 0) < 3 or prompt < observation["projected"] * 2:
        return False
    return visual_calibration.observe(
        *observation["scope"], observation["width"], observation["height"],
        prompt_tokens=prompt, text_tokens=0, image_count=1,
        complete_occupancy=True)


def may_count_multimodal(base_url, api_key):
    """Whether an identified instance has a candidate multimodal count path.

    This is only a hint: the exact prepared request must still be counted and
    validated, and an unavailable endpoint must fall back to local planning.
    """
    instance = _native_instances.get(_instance_key(base_url, api_key))
    return bool(instance and instance.get("expires", 0) > time.monotonic()
                and instance.get("profile") == "llamacpp"
                and instance.get("multimodal_count_verified") is True)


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
    multimodal = any(isinstance(m, dict) and isinstance(m.get("content"), list)
                     and any(not isinstance(part, dict) or part.get("type") != "text"
                             for part in m["content"]) for m in messages)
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
    # A successful count on an identified endpoint is not evidence that
    # image expansion is included. Preserve the raw count as advisory only.
    equivalent = (not multimodal or
                  (profile == "llamacpp" and instance.get("multimodal_count_verified") is True))
    if profile == "vllm":
        effort = body.get("reasoning_effort")
        if body.get("tool_choice") not in (None, "auto"):
            return None
        if body.get("tools") or body.get("response_format"):
            return None
        allowed_request = {"model", "messages", "tools", "tool_choice", "response_format",
                           "chat_template", "chat_template_kwargs", "add_generation_prompt",
                           "add_special_tokens", "temperature", "top_p", "top_k", "max_tokens", "seed",
                           "min_p", "repetition_penalty", "frequency_penalty", "presence_penalty",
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
    key = (_instance_key(base_url, api_key), instance["generation"], profile, equivalent,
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
