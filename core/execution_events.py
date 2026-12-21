"""Best-effort, execution-local metadata reporting for the owning client."""
import asyncio
import contextvars
import functools
import inspect
import logging
import math
import re
import threading
import time
import uuid
import contextlib
from urllib.parse import urlsplit
from .token_estimation import StreamingTokenEstimator
from . import diagnostics
from .monitoring import DEFAULT_LIVE_STATS_INTERVAL, MIN_LIVE_STATS_INTERVAL, MAX_LIVE_STATS_INTERVAL

EVENT = "llmclient-execution"
_current = contextvars.ContextVar("llmclient_execution_reporter", default=None)
_log = logging.getLogger(__name__)
_NO_PROFILE = contextlib.nullcontext()


def _label(value, limit=96):
    """Bound public identities; never pass request/error payloads here."""
    return re.sub(r"[^a-zA-Z0-9_.:/ -]", "_", str(value))[:limit]


def _headless_identity(args):
    try:
        from comfy_execution.utils import get_executing_context
        context = get_executing_context()
        if context:
            return str(context.prompt_id), str(context.node_id)
    except Exception:
        pass
    hidden = getattr(args[0], "hidden", None) if args else None
    return "", _label(getattr(hidden, "unique_id", "?"), 32)


def current():
    return _current.get()


def take_request_purpose():
    reporter = current()
    if reporter is None:
        return "generation"
    purpose = getattr(reporter, "next_kind", None) or "generation"
    reporter.next_kind = None
    return purpose


def profile(name):
    reporter = current()
    profiler = getattr(reporter, "profiler", None) if reporter else None
    return profiler.measure(name) if profiler else _NO_PROFILE


def prepare_request(payload, api_key, adapter="generic", purpose=None):
    reporter = current()
    if (reporter and reporter.console_logs and reporter.debug_config and
            (reporter.debug_config["request_diagnostics"] or reporter.debug_config["effective_prompt_trace"])):
        try:
            reporter.trace_secrets = (api_key,) if isinstance(api_key, str) and api_key else ()
            reporter.prepare_request(payload, adapter, purpose)
        except Exception:
            pass


def request_rejected(status):
    try:
        reporter = current()
        if (reporter and reporter.console_logs and reporter.debug_config
                and reporter.debug_config["request_diagnostics"]):
            reporter.log(logging.INFO, "Request outcome rejected | HTTP %s", status)
    except Exception:
        pass


def request_failed(outcome):
    try:
        reporter = current()
        if (reporter and reporter.console_logs and reporter.debug_config
                and reporter.debug_config["request_diagnostics"]):
            reporter.log(logging.INFO, "Request outcome %s", outcome)
    except Exception:
        pass


def profiled(name):
    def decorate(func):
        @functools.wraps(func)
        def measured(*args, **kwargs):
            reporter = current()
            profiler = getattr(reporter, "profiler", None) if reporter else None
            if not profiler:
                return func(*args, **kwargs)
            with profiler.measure(name):
                return func(*args, **kwargs)
        return measured
    return decorate


def stage(name, **fields):
    call("stage", name, **fields)


def call(method, *args, **kwargs):
    try:
        reporter = current()
        if reporter and not getattr(reporter, "console_logs", True) and method in (
                "generation_start", "instructions", "memory_committed", "compaction_finished",
                "final_statistics", "tool_completed"):
            return
        if reporter and not getattr(reporter, "live_stats", True) and not getattr(reporter, "console_logs", True):
            if method != "stage" or not args or args[0] not in ("completed", "cancelled", "failed"):
                return
        if reporter and (getattr(reporter, "live_stats", True) or
                         method in ("generation_start", "instructions", "memory_committed",
                                    "compaction_finished", "final_statistics", "tool_completed",
                                    "stage", "cache_status", "request_start", "request_end", "chunk")):
            getattr(reporter, method)(*args, **kwargs)
    except Exception:
        pass


def _owner():
    try:
        from comfy_execution.utils import get_executing_context
        from server import PromptServer
        context = get_executing_context()
        server = PromptServer.instance
        if not context or not context.prompt_id or context.node_id is None or not server:
            return None
        running, _ = server.prompt_queue.get_current_queue_volatile()
        for item in running:
            if item[1] == context.prompt_id and isinstance(item[3], dict):
                sid = item[3].get("client_id")
                if isinstance(sid, str) and sid:
                    return server, sid, str(context.prompt_id), str(context.node_id)
    except Exception:
        pass
    return None


STAGES = frozenset((
    "preparing", "loading_session", "saving_session", "images", "video", "documents",
    "compacting", "waiting", "prefill", "reasoning", "response", "tool_call", "tool",
    "retrieving", "finalizing", "validating", "repairing", "completed", "cancelled", "failed",
))
_STAGE_ALIASES = {"counting": "preparing", "waiting_prompt": "waiting"}
_STAGE_FIELDS = frozenset((
    "iteration", "max_iterations", "tool_name", "repair_attempt", "repair_limit",
    "video_progress", "video_submitted_frames",
))


class Reporter:
    def __init__(self, server, sid, prompt_id, node_id, live_stats=True, console_logs=True):
        self.live_stats, self.console_logs = live_stats, console_logs
        self.debug_config = None
        self.live_stats_interval = DEFAULT_LIVE_STATS_INTERVAL
        self.profiler = None
        self.trace_components = {}
        self.trace_sensitive = ()
        self.trace_last = None
        self.trace_revision = 0
        self.trace_secrets = ()
        self.trace_candidate = None
        self.request_candidate = None
        self.request_started = None
        self.output_format = "text"
        self.server, self.sid = server, sid
        self.started = time.monotonic()
        self.last_emit = 0
        self.metric_scheduled = False
        self.metric_timer = None
        self.pending = None
        self.scheduled = False
        self.lock = threading.Lock()
        self.completed_characters = 0
        self.completed_tokens = 0
        self.completed_reported = 0
        self.completed_estimated = 0
        self.completed_missing = 0
        self.active = None
        self.next_kind = None
        self.terminal = False
        self.log_started = False
        self.log_first = False
        self.log_processing = False
        self.log_compacting = False
        self.log_warning = False
        self.log_cache = None
        self.log_progress_at = self.started
        self.log_memory = "not committed"
        self.log_summary = None
        self.data = dict(version=1, prompt_id=prompt_id, node_id=node_id,
                         execution_id=str(uuid.uuid4()), sequence=0, stage="preparing",
                         execution_started_ms=self.started * 1000,
                         elapsed_ms=0, request_index=0, iteration=None, max_iterations=None,
                         tool_name=None, generated_tokens=None, generated_characters=0,
                         token_count_source="characters", generation_speed=None, speed_source=None,
                         repair_attempt=None, repair_limit=None, request_kind=None,
                         input_tokens=None, input_token_source=None, prefill_speed=None,
                         prefill_speed_source=None, prefill_request_index=None,
                         prefill_invalidated_request_index=None,
                         context_tokens=None, context_count_source=None, context_capacity=None,
                         context_label=None, current_request_generated_tokens=None,
                         cache_status="unknown", cache_reason=None, cached_input_tokens=None,
                         new_input_tokens=None, cache_hit_percent=None,
                         cache_request_index=None, cache_invalidated_request_index=None,
                          prompt_processing_ms=None, time_to_first_token_ms=None,
                          live_stats_interval=self.live_stats_interval)

    @profiled("logging")
    def log(self, level, message, *args):
        if not self.console_logs and level < logging.ERROR:
            return
        values = (_label(self.data["node_id"], 32), self.data["execution_id"][:8], *args)
        text = "[LLMClient #%s %s] " + message
        if level == logging.DEBUG and self.debug_config and self.debug_config["log_level"] == "DEBUG":
            # Deliver this opted-in record through the existing handlers and
            # their filters, bypassing only host logger/handler level thresholds.
            record = _log.makeRecord(_log.name, level, __file__, 0, text, values, None)
            logger = _log
            while logger:
                for handler in logger.handlers:
                    handler.handle(record)
                logger = logger.parent if logger.propagate else None
        else:
            _log.log(level, text, *values)

    def configure(self, debug):
        self.debug_config = debug
        interval = debug.get("live_stats_interval") if isinstance(debug, dict) else None
        if (isinstance(interval, (int, float)) and not isinstance(interval, bool)
                and math.isfinite(interval) and MIN_LIVE_STATS_INTERVAL <= interval <= MAX_LIVE_STATS_INTERVAL):
            self.live_stats_interval = float(interval)
        else:
            self.live_stats_interval = DEFAULT_LIVE_STATS_INTERVAL
        self.data["live_stats_interval"] = self.live_stats_interval
        if self.console_logs and debug and debug["performance_profiling"]:
            self.profiler = diagnostics.Profiler()

    def prepare_request(self, payload, adapter="generic", purpose=None):
        config = self.debug_config
        if not self.console_logs or not config:
            return
        if config["request_diagnostics"]:
            self.request_candidate = diagnostics.request_metadata(payload)
            model = payload.get("model")
            if isinstance(model, str) and "://" not in model:
                self.request_candidate["model"] = _label(diagnostics.redact(model, self.trace_secrets), 96)
            self.request_candidate["adapter"] = adapter if adapter in ("generic", "llamacpp", "vllm", "strata", "openai") else "generic"
            self.request_candidate["streaming"] = payload.get("stream") is True
            self.request_candidate["structured_enforcement"] = (
                "native" if self.request_candidate["structured"] else
                "local_or_tool_protocol" if self.output_format == "json"
                and (purpose or self.next_kind) != "compaction"
                else "none")
        if config["effective_prompt_trace"]:
            self.trace_candidate = diagnostics.prompt_view(payload, self.trace_components,
                                                           self.trace_secrets, self.trace_sensitive)

    def request_finished(self, request):
        if not (self.console_logs and self.debug_config and self.debug_config["request_diagnostics"]):
            return
        usage = request.get("usage")
        outcome = "cancelled" if request.get("outcome") == "cancelled" else "completed"
        self.log(logging.INFO, "Request outcome %s | usage %s", outcome,
                 "available" if isinstance(usage, dict) and bool(usage) else "unavailable")

    def profile_summary(self):
        if self.profiler:
            self.log(logging.INFO, "Client profile (nested stages overlap; thread CPU can include other coroutines; "
                     "provider timings are provider-reported) | %s",
                     self.profiler.summary())

    def generation_start(self, mode, model, provider, inherited, memory):
        if not self.console_logs:
            return
        if self.log_started:
            return
        self.log_started = True
        if isinstance(provider, str) and "://" in provider:
            try:
                provider = urlsplit(provider).hostname or "provider"
            except ValueError:
                provider = "provider"
        # Provider is a display identity, not a credential-bearing endpoint.
        self.log(logging.INFO, "Generation started | %s | Model %s | Provider %s | %s session | Memory %s",
                 _label(mode, 16), _label(model), _label(provider, 48),
                 "Inherited" if inherited else "Independent", "ON" if memory else "OFF")
        self.log_memory = "pending" if memory else "OFF"

    def instructions(self, outcome):
        if not self.console_logs:
            return
        messages = {
            "inherited": "System instructions inherited",
            "unchanged": "System instructions unchanged",
            "established": "System instructions established",
            "empty": "No custom system instructions",
        }
        if outcome == "replaced":
            self.log_warning = True
            self.log(logging.WARNING, "System prompt changed. Previous cached prefix is incompatible. "
                     "Continuing generation; context reprocessing may be required.")
        elif outcome in messages:
            self.log(logging.INFO, messages[outcome])

    def memory_committed(self):
        self.log_memory = "committed"
        self.log(logging.INFO, "Persistent memory commit completed")

    def compaction_finished(self, accepted):
        if self.log_compacting:
            self.log_compacting = False
            self.log(logging.INFO, "Context compaction completed | %s",
                     "checkpoint accepted" if accepted else "original context retained")

    def final_statistics(self, summary):
        # Already formatted by RunStats, from the same accounting as node stats.
        self.log_summary = summary

    def tool_completed(self, name, outcome, duration):
        if outcome not in ("ok", "returned", "resource_limit", "invalid_arguments",
                           "execution_failure", "cancelled", "unavailable", "disabled", "unknown"):
            return
        self.log(logging.INFO, "Tool %s completed | %s | %.3fs",
                 _label(name, 64), outcome, duration)

    def _progress(self):
        if not self.console_logs or not ((self.debug_config and self.debug_config["log_level"] == "DEBUG")
                                         or (self.debug_config is None and _log.isEnabledFor(logging.DEBUG))):
            return
        now = time.monotonic()
        if now - self.log_progress_at >= 10:
            self.log_progress_at = now
            self.log(logging.DEBUG, "Progress | %s | Input %s (%s) | Output %s (%s) | Requests %s",
                     self.data["stage"], self.data["input_tokens"], self.data["input_token_source"],
                     self.data["generated_tokens"], self.data["token_count_source"], self.data["request_index"])

    @profiled("live_dispatch")
    def emit(self, force=False):
        try:
            if self.terminal or self.server is None:
                return
            if not self.live_stats and self.data["stage"] not in ("completed", "failed", "cancelled"):
                return
            now = time.monotonic()
            if not force and now - self.last_emit < self.live_stats_interval:
                if not self.metric_scheduled:
                    self.metric_scheduled = True
                    self.server.loop.call_soon_threadsafe(self._defer_metric)
                return
            if force and self.metric_scheduled:
                self.metric_scheduled = False
                self.server.loop.call_soon_threadsafe(self._cancel_metric)
            if self.live_stats and self.active and "estimator" in self.active:
                self._metrics()
                self._context()
                self._display_speed(now)
            self.last_emit = now
            self.data["sequence"] += 1
            self.data["elapsed_ms"] = max(0, int((now - self.started) * 1000))
            with self.lock:
                self.pending = (dict(self.data) if self.live_stats else {
                    key: self.data[key] for key in ("version", "prompt_id", "node_id", "execution_id",
                                                     "sequence", "stage", "execution_started_ms", "elapsed_ms")})
                if not self.live_stats:
                    self.pending.update(live_stats=False, console_logs=self.console_logs)
                if not self.scheduled:
                    self.scheduled = True
                    self.server.loop.call_soon_threadsafe(self._schedule)
        except Exception:
            pass

    def _cancel_metric(self):
        if self.metric_timer is not None:
            self.metric_timer.cancel()
            self.metric_timer = None

    def _defer_metric(self):
        if self.terminal or not self.metric_scheduled or self.metric_timer is not None:
            return
        self.metric_timer = self.server.loop.call_later(
            max(0, self.live_stats_interval - (time.monotonic() - self.last_emit)), self._flush_metric)

    def _flush_metric(self):
        self.metric_timer = None
        self.metric_scheduled = False
        self.emit()

    def _schedule(self):
        asyncio.create_task(self._deliver())

    async def _deliver(self):
        while True:
            with self.lock:
                snapshot, self.pending = self.pending, None
                if snapshot is None:
                    self.scheduled = False
                    return
            try:
                await asyncio.wait_for(self.server.send_json(EVENT, snapshot, self.sid), timeout=1)
            except Exception:
                pass

    def stage(self, name, _throttled=False, **fields):
        try:
            if self.terminal:
                return
            name = _STAGE_ALIASES.get(name, name)
            if name not in STAGES:
                return
            if name in ("compacting", "repairing", "finalizing"):
                self.next_kind = {"compacting": "compaction", "repairing": "repair",
                                  "finalizing": "finalization"}[name]
            updated = dict(stage=name, tool_name=None)
            if name != "video":
                updated.update(video_progress=None, video_submitted_frames=None)
            if (name in ("completed", "cancelled", "failed") or
                    (name not in ("validating", "repairing", "finalizing") and not (
                        self.active and self.active["kind"] == "repair"))):
                updated.update(repair_attempt=None, repair_limit=None)
            applicable = {key: value for key, value in fields.items() if key in _STAGE_FIELDS}
            if name not in ("tool", "retrieving"):
                applicable.pop("tool_name", None)
            if name != "video":
                applicable.pop("video_progress", None)
                applicable.pop("video_submitted_frames", None)
            updated.update(applicable)
            changed = any(self.data.get(key) != value for key, value in updated.items())
            if self.console_logs and name == "compacting" and not self.log_compacting:
                self.log_compacting = True
                self.log(logging.INFO, "Context compaction started")
            if self.console_logs and name == "prefill" and not self.log_processing:
                self.log_processing = True
                self.log(logging.INFO, "Input context processing")
            if (self.console_logs and name in ("reasoning", "response", "tool_call") and not self.log_first
                    and self.active and self.active["kind"] != "compaction"):
                self.log_first = True
                self.log(logging.INFO, "First token received | %.3fs", time.monotonic() - self.started)
            if name == "completed" and self.console_logs:
                self.log(logging.INFO, "Completed | Duration %.3fs | %s | Memory %s",
                         time.monotonic() - self.started, self.log_summary or "Statistics unavailable", self.log_memory)
            elif name in ("failed", "cancelled"):
                self.log(logging.ERROR if name == "failed" else logging.INFO,
                         "Generation %s | Memory %s", name, self.log_memory)
            if changed:
                self.data.update(updated)
                if name not in ("reasoning", "response", "tool_call"):
                    self.data.update(generation_speed=None, speed_source=None)
                    if self.active:
                        self.active["sample"] = None
                        self.active["reported_sample"] = None
                        self.active["speed_pair"] = None
                        self.active["last_content"] = None
                self.emit(not _throttled)
            if name in ("completed", "cancelled", "failed"):
                self.terminal = True
        except Exception:
            pass

    def _contribution(self, request):
        if not request:
            return None, None
        estimator = request["estimator"]
        reported = request["tokens"]
        if reported is not None:
            if request["characters"] == request["anchor_characters"]:
                return reported, "reported"
            if estimator.suitable:
                return reported + (estimator.units - request["anchor_units"] + 3) // 4, "estimated"
            return reported, "partial"
        if request["characters"]:
            return (estimator.tokens, "estimated") if estimator.suitable else (None, "partial")
        return None, None

    def _metrics(self):
        active = self.active
        value, source = self._contribution(active)
        tokens = self.completed_tokens + (value or 0)
        reported = self.completed_reported + (source == "reported")
        estimated = self.completed_estimated + (source == "estimated")
        missing = self.completed_missing + (source == "partial")
        self.data["generated_characters"] = self.completed_characters + (active["characters"] if active else 0)
        self.data["generated_tokens"] = tokens if reported or estimated or (source == "partial" and value is not None) else None
        self.data["token_count_source"] = ("partial" if missing and self.data["generated_tokens"] is not None else
                                           "estimated" if estimated else "reported" if reported else "characters")
        self.data["current_request_generated_tokens"] = value

    def _context(self):
        request = self.active
        if not request or request["kind"] == "compaction":
            return
        count = self.data["input_tokens"]
        if count is None or self.data["input_token_source"] != "reported":
            if self.data["context_tokens"] is not None:
                self.data["context_label"] = "last_known"
            return
        self.data["context_capacity"] = request["capacity"]
        output, output_source = self._contribution(request)
        if output_source == "partial":
            # A known output prefix cannot stand in for an unmeasurable suffix.
            output = None
        # Reasoning accounting can include hidden or differently represented
        # tokens. Reconcile to provider usage, but do not label it exact unless
        # the provider explicitly reports zero non-text categories and none
        # of the streamed material was reasoning.
        exact_output = (output_source == "reported" and request["zero_reasoning"]
                        and not request["reasoning_seen"])
        # Never publish a heuristic input or generated suffix as occupied context.
        # Until the complete context is measured, retain the provider's input only.
        self.data.update(context_tokens=count + (output if exact_output else 0),
                         context_count_source="reported",
                         context_label="context" if exact_output else "input")

    def _display_speed(self, now):
        request = self.active
        pair = request.get("speed_pair")
        last = request.get("last_content")
        if not pair or last is None or now - last > 1:
            self.data.update(generation_speed=None, speed_source=None)
            return
        first, second = pair
        if second[1] > first[1] and second[0] > first[0]:
            self.data["generation_speed"] = round((second[1] - first[1]) / (second[0] - first[0]), 1)
            self.data["speed_source"] = second[2]
        else:
            self.data.update(generation_speed=None, speed_source=None)

    def context_input(self, count, capacity=None):
        """Publish a primary compaction view without changing accounting."""
        if self.terminal or (self.active and self.active["kind"] != "compaction"):
            return
        if not isinstance(count, int) or isinstance(count, bool) or not 0 <= count <= 10**12:
            return
        capacity = capacity if (isinstance(capacity, int) and not isinstance(capacity, bool)
                                and 0 < capacity <= 10**12) else None
        source = ("reported" if getattr(count, "provenance", None) in
                  ("provider-native", "provider-measured") else "estimated")
        if source != "reported":
            return
        self.data.update(context_tokens=int(count), context_count_source=source,
                         context_capacity=capacity, context_label="input")
        self.emit()

    def final_speed(self, value):
        # Reuse RunStats' existing generation-only timing; do not use run duration.
        # Included in the terminal snapshot without another event or provider call.
        if not self.terminal:
            self.data["final_generation_speed"] = value

    def cache_status(self, status, reason):
        if (not self.terminal and status in ("available", "reused", "partial", "miss", "invalidated",
                                             "restored", "unavailable", "unknown", "unverified")
                and isinstance(reason, str) and len(reason) <= 240):
            self.data.update(cache_status=status, cache_reason=reason)
            cache_logging = self.console_logs and (self.debug_config is None or self.debug_config["cache_diagnostics"])
            boundary = (status, reason)
            if self.console_logs and status == "invalidated" and not self.log_warning:
                self.log_warning = True
                # Only known codes are printable. Never log arbitrary provider strings.
                reasons = {
                    "provider_identity_changed": "Provider identity changed",
                    "model_identity_changed": "Model identity changed",
                    "request_configuration_changed": "Effective request configuration changed",
                    "agent_configuration_changed": "Agent configuration changed the effective request",
                    "tool_schemas_changed": "Available tool schemas changed",
                    "tool_protocol_changed": "Tool protocol changed",
                    "mode_representation_changed": "Direct/Agent representation changed",
                    "structured_output_changed": "Structured-output configuration changed",
                    "discovery_epoch_changed_or_unknown": "Provider lifecycle changed or unavailable",
                    "provider_lifecycle_changed": "Provider lifecycle changed",
                    "structural_prefix_changed": "Historical request prefix changed",
                    "custom_system_prompt_changed": "Custom system prompt changed",
                    "effective_system_instructions_changed": "Effective system instructions changed",
                }
                self.log(logging.WARNING, "%s. Cache reuse may be reduced; continuing generation; "
                         "context reprocessing may be required.",
                         reasons.get(reason, "Continuation representation changed"))
            elif cache_logging and status == "miss" and self.log_cache != boundary:
                self.log(logging.WARNING, "Provider reported zero cached input tokens; "
                         "this does not confirm cache eviction. No cache-miss retry.")
            elif cache_logging and status in ("partial", "reused") and self.log_cache != boundary:
                self.log(logging.INFO, "Provider measured cache reuse | %s", status)
            elif cache_logging and status in ("unavailable", "unverified", "available", "restored") and self.log_cache != boundary:
                explanations = {
                    "no_prior_boundary": "No inherited completed inference boundary is available",
                    "boundary_version_changed": "Inherited boundary uses a different representation version",
                    "discovery_epoch_unknown": "Provider lifecycle evidence is unavailable",
                    "discovery_epoch_changed_or_unknown": "Provider lifecycle evidence changed or is unavailable",
                    "structural_prefix_matches_eviction_unknown":
                        "Inherited prefix is structurally compatible; resident cache reuse is not yet measured",
                    "multiple_request_boundary":
                        "Multiple provider requests prevent verification of one completed inference boundary",
                    "agent_boundary_unverified": "Agent inference boundary cannot be verified as one completed request",
                    "provider_reported_current_request_cache_tokens":
                        "Provider usage describes the current request, not guaranteed future cache residency",
                }
                self.log(logging.INFO, "%s. This is not evidence of physical cache loss.",
                         explanations.get(reason, "Continuation evidence is unavailable"))
            self.log_cache = boundary
            self.emit()

    def cache_usage(self, cached, new, total, invalidated=False):
        def bounded(value):
            return value if type(value) is int and 0 <= value <= 10**12 else None
        if not self.terminal:
            cached, new = bounded(cached), bounded(new)
            total = bounded(total)
            invalidated = invalidated or (
                total is not None and ((cached is not None and cached > total)
                                       or (new is not None and new > total)
                                       or (cached is not None and new is not None and cached + new != total)))
            if invalidated:
                cached = new = total = None
            self.data.update(cached_input_tokens=cached, new_input_tokens=new,
                             cache_request_index=(self.data["request_index"] if cached is not None or new is not None else None),
                             cache_invalidated_request_index=self.data["request_index"] if invalidated else None,
                             cache_hit_percent=(100 * cached / total
                                                if total and cached is not None and cached <= total else None))
            self.emit()

    def cache_timing(self, prompt_ms, ttft_ms, measured_input=None):
        def bounded(value):
            return (value if isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value) and 0 <= value <= 10**12 else None)
        if not self.terminal:
            self.data.update(prompt_processing_ms=bounded(prompt_ms),
                             time_to_first_token_ms=bounded(ttft_ms),
                             measured_input_tokens=(measured_input if type(measured_input) is int
                                                    and 0 <= measured_input <= 10**12 else None))
            self.emit()

    def prompt_metrics(self, new_input, timings=None):
        """Accept normalized same-request input and observed provider timings.

        This feeds display measurements only; RunStats' final accounting is
        deliberately independent. Missing cache data never means a cache miss.
        """
        if self.terminal or not self.live_stats or not self.active:
            return
        request = self.active
        request["prompt_new"] = (new_input if type(new_input) is int
                                 and 0 <= new_input <= 10**12 else None)
        if isinstance(timings, dict):
            request["prompt_timings"].update({
                key: timings[key] for key in ("prompt_n", "prompt_ms", "prompt_per_second")
                if key in timings
            })
        self._prompt_speed()

    def _prompt_speed(self):
        request = self.active
        if not request:
            return
        def valid(value):
            return (isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value) and 0 <= value <= 10**12)
        timings = request["prompt_timings"]
        speed, source = timings.get("prompt_per_second"), "reported"
        if not valid(speed):
            n, ms = timings.get("prompt_n"), timings.get("prompt_ms")
            if type(n) is int and 0 <= n <= 10**12 and valid(ms) and ms > 0:
                speed = 1000 * n / ms
            else:
                first, new = request["first"], request["prompt_new"]
                elapsed = (first - request["started"]
                           if first is not None and request["started"] is not None else None)
                speed = new / elapsed if new is not None and elapsed is not None and elapsed > 0 else None
                source = "estimated"
        if valid(speed):
            self.data.update(prefill_speed=speed, prefill_speed_source=source,
                             prefill_request_index=self.data["request_index"],
                             prefill_invalidated_request_index=None)
        else:
            invalidated = (self.data["prefill_request_index"] == self.data["request_index"]
                           and self.data["prefill_speed"] is not None)
            self.data.update(prefill_speed=None, prefill_speed_source=None,
                             prefill_request_index=None,
                             prefill_invalidated_request_index=(self.data["request_index"] if invalidated else
                                                                self.data["prefill_invalidated_request_index"]))

    def request_start(self, native_count=None, estimate=None, capacity=None, purpose=None):
        try:
            if self.terminal:
                return
            if self.trace_candidate:
                view, self.trace_candidate = self.trace_candidate, None
                if view[0] != self.trace_last:
                    self.trace_last = view[0]
                    self.trace_revision += 1
                    self.log(logging.INFO, "Effective outbound system | representation %s | %s | %s",
                             self.trace_revision, view[1], view[2])
            if self.console_logs and self.debug_config and self.debug_config["request_diagnostics"]:
                self.request_started = time.monotonic()
                self.log(logging.INFO, "Request %s | purpose %s | metadata %s",
                         self.data["request_index"] + 1, purpose or self.next_kind or "generation",
                         self.request_candidate or "unavailable")
                self.request_candidate = None
            if not self.live_stats:
                self.active = {"kind": purpose or self.next_kind or "generation", "phase": None}
                self.data["request_index"] += 1
                self.data["request_kind"] = self.active["kind"]
                self.data.update(input_tokens=None, input_token_source=None, generated_tokens=None,
                                 token_count_source="characters")
                self.next_kind = None
                self.stage("preparing")
                return
            self.request_end()
            self.data.update(generation_speed=None, speed_source=None, cached_input_tokens=None,
                             new_input_tokens=None, cache_hit_percent=None,
                             prefill_speed=None, prefill_speed_source=None, prefill_request_index=None,
                             prefill_invalidated_request_index=None,
                             cache_request_index=None, cache_invalidated_request_index=None,
                              prompt_processing_ms=None, time_to_first_token_ms=None, measured_input_tokens=None)
            kind = purpose or self.next_kind
            self.active = {"characters": 0, "tokens": None, "sample": None, "phase": None,
                           "started": None, "first": None, "prompt_new": None,
                           "prompt_timings": {},
                           "reported_sample": None, "speed_pair": None, "last_content": None,
                           "estimator": StreamingTokenEstimator(), "reasoning_seen": False,
                           "anchor_units": 0, "anchor_characters": 0,
                           "zero_reasoning": False, "kind": kind or "generation", "capacity": capacity}
            self.data["request_index"] += 1
            self.data["request_kind"] = kind or "generation"
            native = native_count if isinstance(native_count, dict) else {}
            count = native.get("tokens")
            if (native.get("status") == "ok" and native.get("authoritative") is True
                    and native.get("equivalent") is True and isinstance(count, int)
                    and not isinstance(count, bool) and 0 <= count <= 10**12):
                self.data.update(input_tokens=count, input_token_source="reported")
            else:
                self.data.update(input_tokens=None, input_token_source=None)
            if self.active["kind"] != "compaction":
                if (isinstance(capacity, int) and not isinstance(capacity, bool) and capacity > 0
                        and (self.data["input_tokens"] is not None or self.data["context_tokens"] is None)):
                    self.data["context_capacity"] = capacity
                self._context()
            self.next_kind = None
            self._metrics()
            sequence = self.data["sequence"]
            self.stage("preparing")
            if self.data["sequence"] == sequence:
                self.emit(True)
        except Exception:
            pass

    def request_sent(self):
        """Mark the outbound boundary after local continuation hashing/logging."""
        if self.live_stats and not self.terminal and self.active and self.active["first"] is None:
            self.active["started"] = time.monotonic()
        if not self.terminal and self.active:
            self.stage("waiting")

    def request_end(self):
        try:
            if self.terminal or not self.active:
                return
            if self.request_started is not None:
                self.log(logging.INFO, "Request boundary ended | elapsed %.3fs | outcome pending",
                         time.monotonic() - self.request_started)
                self.request_started = None
            if not self.live_stats:
                self.active = None
                return
            self._context()
            active, self.active = self.active, None
            self.completed_characters += active["characters"]
            value, source = self._contribution(active)
            self.completed_tokens += value or 0
            if source == "reported":
                self.completed_reported += 1
            elif source == "estimated":
                self.completed_estimated += 1
            elif source == "partial":
                self.completed_missing += 1
                if value is not None:
                    self.completed_reported += 1
            self._metrics()
            self.data.update(generation_speed=None, speed_source=None)
            self.emit(True)
        except Exception:
            pass

    def chunk(self, chunk, usage, usage_updated=True):
        try:
            if self.terminal or not self.active:
                return
            if self.server is None or not self.live_stats:
                # Headless logging needs no second streaming token estimate.
                # Use only usage already normalized by RunStats.
                usage = usage or {}
                for field, source in (("prompt_tokens", "input_tokens"),
                                      ("completion_tokens", "generated_tokens")):
                    value = usage.get(field)
                    if type(value) is int and 0 <= value <= 10**12:
                        self.data[source] = value
                        self.data["input_token_source" if field == "prompt_tokens"
                                  else "token_count_source"] = "reported"
                choices = chunk.get("choices") or []
                delta = (choices[0].get("delta") or {}) if choices else {}
                phase = ("response" if delta.get("content") else
                         "reasoning" if delta.get("reasoning_content") or delta.get("reasoning") else
                         "tool_call" if any((item.get("function") or {}).get(key)
                                            for item in delta.get("tool_calls") or []
                                            for key in ("name", "arguments")) else None)
                if (self.active["phase"] in ("response", "tool_call") and phase == "reasoning"):
                    phase = self.active["phase"]
                if phase and phase != self.active["phase"]:
                    self.active["phase"] = phase
                    self.stage(phase)
                self._progress()
                return
            request = self.active
            if isinstance(chunk.get("timings"), dict):
                self.prompt_metrics(request["prompt_new"], chunk["timings"])
            choices = chunk.get("choices") or []
            delta = (choices[0].get("delta") or {}) if choices else {}
            content = delta.get("content")
            thought = delta.get("reasoning_content") or delta.get("reasoning")
            request["reasoning_seen"] |= isinstance(thought, str) and bool(thought)
            for value in (content, thought):
                if isinstance(value, str):
                    request["characters"] += len(value)
                    request["estimator"].feed(value)
            tool_fragment = False
            for call in delta.get("tool_calls") or []:
                fn = call.get("function") or {}
                for key in ("name", "arguments"):
                    value = fn.get(key)
                    if isinstance(value, str):
                        request["characters"] += len(value)
                        request["estimator"].feed(value)
                        tool_fragment |= bool(value)
            tokens = (usage or {}).get("completion_tokens")
            prompt_tokens = (usage or {}).get("prompt_tokens")
            if (isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool)
                    and 0 <= prompt_tokens <= 10**12):
                self.data.update(input_tokens=prompt_tokens, input_token_source="reported")
            fresh = (usage_updated and isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0)
            if fresh:
                request["tokens"] = tokens
                request["anchor_units"] = request["estimator"].units
                request["anchor_characters"] = request["characters"]
            details = (usage or {}).get("completion_tokens_details")
            if isinstance(usage, dict):
                categories = (tuple(details.get(key) for key in
                                    ("reasoning_tokens", "audio_tokens", "rejected_prediction_tokens"))
                              if isinstance(details, dict) else ())
                request["zero_reasoning"] = (len(categories) == 3 and
                                             all(type(value) is int and value == 0 for value in categories))
            next_stage = ("tool_call" if tool_fragment else
                          "response" if delta.get("content") else
                          "reasoning" if delta.get("reasoning_content") or delta.get("reasoning") else None)
            progress = chunk.get("prompt_progress")
            if request["phase"] is None and not next_stage and isinstance(progress, dict):
                total, cache, processed, elapsed = (progress.get(key) for key in
                                                     ("total", "cache", "processed", "time_ms"))
                values = (total, cache, processed, elapsed)
                if (all(isinstance(value, int) and not isinstance(value, bool)
                        and 0 <= value <= 10**12 for value in values)
                        and cache < processed <= total):
                    self.data.update(input_tokens=total, input_token_source="reported")
                    self.stage("prefill", _throttled=self.data["stage"] == "prefill")
            if request["phase"] in ("response", "tool_call") and next_stage == "reasoning":
                next_stage = request["phase"]
            if next_stage:
                request["phase"] = next_stage
            else:
                self.data.update(generation_speed=None, speed_source=None)
                request["sample"] = None
                request["reported_sample"] = None
                request["speed_pair"] = None
                request["last_content"] = None
            if next_stage:
                now = time.monotonic()
                if request["first"] is None:
                    request["first"] = now
                    self._prompt_speed()
                source = "measured" if fresh else "estimated"
                previous = request["reported_sample"] if fresh else request["sample"]
                last = request["last_content"]
                if last is not None and now - last > 1:
                    request["sample"] = request["reported_sample"] = None
                    request["speed_pair"] = None
                    previous = None
                request["last_content"] = now
                if previous and previous[2] != source:
                    previous = None
                    request["speed_pair"] = None
                if previous is None or now - previous[0] >= .25:
                    value, contribution_source = self._contribution(request)
                    if contribution_source in ("reported", "estimated"):
                        sample = (now, value, source)
                        if previous:
                            request["speed_pair"] = (previous, sample)
                        request["sample"] = sample
                        if fresh:
                            request["reported_sample"] = sample
                    else:
                        request["sample"] = request["reported_sample"] = None
                        request["speed_pair"] = None
            if next_stage and self.data["stage"] != next_stage:
                self.stage(next_stage)
            elif next_stage or fresh or prompt_tokens is not None or isinstance(progress, dict) or isinstance(chunk.get("timings"), dict):
                self.emit()
            self._progress()
        except Exception:
            pass


def tracked(func):
    signature = inspect.signature(func)
    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        if current() is not None:
            return await func(*args, **kwargs)
        bound = signature.bind_partial(*args, **kwargs)
        debug = (func.__globals__["resolve_debug"](bound.arguments.get("debug"))
                 if "debug" in signature.parameters else None)
        token = None
        try:
            live_stats = bound.arguments.get("live_stats", True)
            if "debug" in signature.parameters:
                console_logs = bool(debug and debug["console_logs"])
            else:
                console_logs = bound.arguments.get("console_logs", True)
            owner = _owner()
            identity = owner if owner else (None, None, *_headless_identity(args))
            reporter = Reporter(*identity, live_stats=live_stats, console_logs=console_logs)
            reporter.configure(debug)
            token = _current.set(reporter)
            if reporter:
                reporter.emit(True)
        except Exception:
            if token is not None:
                try:
                    _current.reset(token)
                except Exception:
                    pass
            reporter = None
            token = None
        if reporter is None:
            return await func(*args, **kwargs)
        try:
            result = await func(*args, **kwargs)
        except BaseException as exc:
            cancelled = isinstance(exc, asyncio.CancelledError)
            try:
                import comfy.model_management
                interrupt = getattr(comfy.model_management, "InterruptProcessingException", ())
                cancelled = cancelled or (isinstance(interrupt, type) and isinstance(exc, interrupt))
            except Exception:
                pass
            call("request_end")
            call("stage", "cancelled" if cancelled else "failed")
            raise
        else:
            call("request_end")
            call("stage", "completed")
            return result
        finally:
            try:
                reporter.profile_summary()
            except Exception:
                pass
            finally:
                _current.reset(token)
    return wrapper
