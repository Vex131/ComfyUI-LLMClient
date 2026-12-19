"""Run-level statistics from provider usage and local timing."""
import time
import math

from .context import effective_capacity, estimate_request, usage_anchor
from .media_stats import media_lines
from . import execution_events
try:
    from ..providers.client import normalize_usage
    from ..providers import accounting
except ImportError:
    from providers.client import normalize_usage
    from providers import accounting


def _number(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _input_accounting(request):
    """Return displayed input, inclusive prompt, approximation and cache compatibility."""
    usage = request.get("usage") or {}
    details = usage.get("prompt_tokens_details")
    details = details if isinstance(details, dict) else {}
    read, write = _number(details.get("cached_tokens")), _number(details.get("cache_write_tokens"))
    noncached = _number(usage.get("noncached_input_tokens"))
    prompt = _number(usage.get("prompt_tokens"))
    approximate = False
    completion, total = _number(usage.get("completion_tokens")), _number(usage.get("total_tokens"))
    if (prompt is None and completion is not None and total is not None
            and total - completion >= (noncached or 0) + (read or 0) + (write or 0)):
        # Inclusive provider totals can supply a missing prompt component
        # without substituting a tokenizer estimate for measured total usage.
        prompt = total - completion
    if prompt is None:
        native = request.get("native_count") or {}
        if (native.get("status") == "ok" and native.get("equivalent") is True
                and native.get("authoritative") is True):
            prompt = _number(native.get("tokens"))
        if prompt is None:
            prompt = _number(request.get("estimate"))
            approximate = True
            if prompt is not None:
                # A heuristic must not contradict already measured components.
                prompt = max(prompt, (noncached or 0) + (read or 0) + (write or 0))
    minimum = (noncached or 0) + (read or 0) + (write or 0)
    if prompt is not None and prompt < minimum:
        # Request equivalence alone does not reconcile contradictory accounting
        # units. Keep actual disjoint input, but do not use this inclusive
        # measurement for totals or cache rates.
        estimate = _number(request.get("estimate"))
        prompt = max(estimate, minimum) if estimate is not None else None
        approximate = True
    cache_parts = (read or 0) + (write or 0)
    compatible = prompt is not None and not approximate and minimum <= prompt
    if noncached is not None:
        inputs = noncached
        input_estimated = False
    elif compatible:
        # Subtract only reported, compatible components; absent cache fields
        # stay N/A, rather than turning an otherwise measured input into N/A.
        inputs = prompt - cache_parts
        input_estimated = False
    else:
        # Estimated prompts are inclusive: do not subtract measured cache usage
        # from a tokenizer/representation that has not been shown equivalent.
        inputs = prompt
        input_estimated = prompt is not None
    return inputs, prompt, input_estimated, approximate, compatible


class RunStats:
    def __init__(self, max_context=-1, model_key=None):
        self.started = time.monotonic()
        self.max_context = max_context
        self.model_key = model_key
        self.visual_estimator = None
        self.requests = []
        self.images = []

    def start(self, payload, compaction=False):
        request = {"start": time.monotonic(), "first": None, "end": None, "usage": None,
                   "timings": None, "compaction": compaction, "output_bytes": 0,
                   "reasoning_bytes": 0, "response_seen": False}
        self.update_payload(request, payload)
        self.requests.append(request)
        return request

    def update_payload(self, request, payload):
        with execution_events.profile("request_construction"):
            estimator = self.visual_estimator
            statuses = []
            if estimator and not accounting.visual_preprocessing_compatible(payload):
                estimator = None
                statuses.append({"source": "generic", "confidence": "heuristic",
                                 "observations": 0, "reason": "preprocessing_override"})
            elif estimator and callable(getattr(estimator, "status", None)):
                original = estimator
                def estimator(width, height, fallback):
                    status = original.status(width, height, fallback)
                    statuses.append(status)
                    return status["estimate"]
            request["estimate"] = estimate_request(payload.get("messages", []), payload.get("tools"),
                                                   self.last_anchor(), self.model_key, payload.get("response_format"),
                                                   estimator)
            request["visual_status"] = statuses
            request["anchor"] = usage_anchor(payload.get("messages", []), payload.get("tools"),
                                             self.model_key, 0, payload.get("response_format"))

    @execution_events.profiled("stream_processing")
    def chunk(self, request, chunk):
        if isinstance(chunk.get("usage"), dict):
            raw = dict(request.get("raw_usage") or {})
            for key, value in chunk["usage"].items():
                if isinstance(value, dict) and isinstance(raw.get(key), dict):
                    raw[key] = dict(raw[key], **value)
                else:
                    raw[key] = value
            request["raw_usage"] = raw
            request["usage"] = normalize_usage(raw)
            usage = request["usage"] or {}
            reporter = execution_events.current()
            if reporter and getattr(reporter, "live_stats", True):
                details = usage.get("prompt_tokens_details")
                details = details if isinstance(details, dict) else {}
                cached = _number(details.get("cached_tokens"))
                _, inclusive, _, approximate, compatible = _input_accounting(request)
                new = (inclusive - cached if compatible and not approximate
                       and cached is not None and cached <= inclusive else None)
                measured_prompt = _number(usage.get("prompt_tokens"))
                invalid_cache = (
                    (details.get("cached_tokens") is not None and cached is None)
                    or (measured_prompt is not None and
                        measured_prompt < (cached or 0) + (_number(details.get("cache_write_tokens")) or 0)
                        + (_number(usage.get("noncached_input_tokens")) or 0)))
                execution_events.call("prompt_metrics", new)
                execution_events.call("cache_usage", cached if compatible else None, new,
                                      inclusive if compatible else None, invalid_cache)
        if isinstance(chunk.get("timings"), dict):
            request["timings"] = chunk["timings"]
        choices = chunk.get("choices") or []
        delta = (choices[0].get("delta") or {}) if choices else {}
        content = delta.get("content")
        thought = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(content, str):
            request["output_bytes"] += len(content)
        if isinstance(thought, str):
            request["reasoning_bytes"] += len(thought)
        tool_fragment = any(
            isinstance((call.get("function") or {}).get(key), str)
            and bool((call.get("function") or {}).get(key))
            for call in (delta.get("tool_calls") or []) for key in ("name", "arguments"))
        generated = any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")) or tool_fragment
        # Preserve final-statistics presence/accounting for tool-only turns.
        # Only actual generated fragments may start the decode timing window.
        if generated or delta.get("tool_calls"):
            request["response_seen"] = True
        if request["first"] is None and generated:
            request["first"] = time.monotonic()
        reporter = execution_events.current()
        if not reporter or (not getattr(reporter, "live_stats", True)
                            and not getattr(reporter, "console_logs", True)):
            return
        raw_usage = chunk.get("usage")
        fresh_count = (next((_number(raw_usage.get(key)) for key in ("completion_tokens", "output_tokens")
                             if _number(raw_usage.get(key)) is not None), None)
                       if isinstance(raw_usage, dict) else None)
        event_usage = request.get("usage")
        if fresh_count is not None and isinstance(event_usage, dict):
            event_usage = dict(event_usage, completion_tokens=fresh_count)
        execution_events.call("chunk", chunk, event_usage, usage_updated=fresh_count is not None)

    def finish(self, request):
        request["end"] = time.monotonic()
        if request.get("stream_complete") and not request.get("compaction"):
            accounting.observe_completed(
                (request.get("native_count") or {}).get("_visual_observation"), request.get("usage"),
                raw_usage=request.get("raw_usage"))
        reporter = execution_events.current()
        if reporter:
            try:
                reporter.request_finished(request)
                if reporter.profiler and isinstance(request.get("timings"), dict):
                    reporter.profiler.provider_timings(request["timings"])
                config = getattr(reporter, "debug_config", None)
                if reporter.console_logs and config and config["request_diagnostics"]:
                    native = request.get("native_count") or {}
                    usage = request.get("usage") or {}
                    statuses = request.get("visual_status") or []
                    _, inclusive, _, approximate, compatible = _input_accounting(request)
                    if (compatible and not approximate and _number(usage.get("prompt_tokens")) is not None
                            and usage["prompt_tokens"] == inclusive):
                        source, confidence, count, reason = "reported_usage", "reported", 0, None
                    elif (native.get("status") == "ok" and native.get("equivalent") is True
                          and native.get("authoritative") is True and _number(native.get("tokens")) is not None):
                        source, confidence, count, reason = "provider_native", "authoritative", 0, None
                    elif statuses:
                        chosen = next((s for s in statuses if s["source"] == "calibrated"), statuses[0])
                        source, confidence, count, reason = (chosen["source"], chosen["confidence"],
                                                             chosen["observations"], chosen["reason"])
                        if len({s["source"] for s in statuses}) > 1:
                            source, confidence, reason = "mixed", "heuristic", "mixed_visual_profiles"
                    else:
                        source, confidence, count, reason = "generic", "heuristic", 0, "no_visual_profile"
                    reporter.log(20, "Input accounting | source %s | confidence %s | observations %s | reason %s",
                                 source, confidence, count, reason or "none")
                if reporter.console_logs and config and config["cache_diagnostics"]:
                    usage = request.get("usage") or {}
                    details = usage.get("prompt_tokens_details")
                    cached = _number(details.get("cached_tokens")) if isinstance(details, dict) else None
                    _, inclusive, _, approximate, compatible = _input_accounting(request)
                    if compatible and not approximate and cached is not None and cached <= inclusive:
                        reporter.log(20, "Provider cache measurement | cached %s | new %s | request input %s",
                                     cached, inclusive - cached, inclusive)
                    else:
                        reporter.log(20, "Provider cache measurement unavailable or incompatible")
            except Exception:
                pass
        if not reporter or not getattr(reporter, "live_stats", True):
            return
        prompt_ms = (request.get("timings") or {}).get("prompt_ms")
        prompt_ms = (prompt_ms if isinstance(prompt_ms, (int, float)) and not isinstance(prompt_ms, bool)
                     and math.isfinite(prompt_ms) and 0 <= prompt_ms <= 10**12 else None)
        first = request.get("first")
        ttft = (1000 * (first - request["start"]) if first is not None else None)
        raw = request.get("raw_usage") or {}
        measured = _number(raw.get("prompt_tokens"))
        _, inclusive, _, approximate, compatible = _input_accounting(request)
        measured = (measured if compatible and not approximate and measured == inclusive else None)
        execution_events.call("cache_timing", prompt_ms, ttft, measured)

    def last_anchor(self):
        for request in reversed(self.requests):
            if request["compaction"]:
                continue
            tokens = _number((request.get("usage") or {}).get("prompt_tokens"))
            if request.get("end") is not None and tokens is not None and request.get("anchor"):
                return dict(request["anchor"], tokens=tokens)
        return None

    def render(self):
        normal = [r for r in self.requests if not r["compaction"]]
        completed = [r for r in normal if r["end"] is not None]
        latest = completed[-1] if completed else (normal[-1] if normal else None)
        usage = (latest.get("usage") or {}) if latest else {}
        actual = _number(usage.get("prompt_tokens"))
        native = (latest.get("native_count") or {}) if latest else {}
        native_tokens = _number(native.get("tokens")) if native.get("status") == "ok" else None
        used = actual if actual is not None else (
            native_tokens if native_tokens is not None else (latest["estimate"] if latest else None))
        exact = actual is not None or (native_tokens is not None and native.get("equivalent") is True)
        provider_capacity = _number(latest.get("provider_capacity")) if latest else None
        if provider_capacity is None:
            provider_capacity = _number(native.get("capacity"))
        capacity = effective_capacity(self.max_context, provider_capacity)
        context = "N/A"
        if used is not None:
            context = ("" if exact else "~") + "{:,}".format(used)
            if isinstance(capacity, int) and not isinstance(capacity, bool) and capacity > 0:
                context += " / {:,}".format(capacity)
            else:
                context += " / N/A"
        inputs, outputs, reasoning, cached, written, total = [], [], [], [], [], []
        input_estimated = output_estimated = reasoning_estimated = total_estimated = False
        prompt_totals = []
        cache_compatible = True
        durations = []
        pp_tokens = pp_seconds = pp_count = 0
        completed_requests = [r for r in self.requests if r["end"] is not None]
        for r in completed_requests:
            u = r["usage"] or {}
            prompt, completion = _number(u.get("prompt_tokens")), _number(u.get("completion_tokens"))
            prompt_details = u.get("prompt_tokens_details")
            completion_details = u.get("completion_tokens_details")
            cache = _number(prompt_details.get("cached_tokens")) if isinstance(prompt_details, dict) else None
            write = _number(prompt_details.get("cache_write_tokens")) if isinstance(prompt_details, dict) else None
            thought = (_number(completion_details.get("reasoning_tokens"))
                       if isinstance(completion_details, dict) else None)
            cached.append(cache)
            written.append(write)
            step_input, inclusive, estimated_input, estimated_prompt, compatible = _input_accounting(r)
            inputs.append(step_input)
            prompt_totals.append(inclusive)
            input_estimated |= estimated_input
            cache_compatible &= compatible
            valid_thought = thought is not None and (completion is None or thought <= completion)
            if valid_thought:
                reasoning.append(thought)
            elif r["reasoning_bytes"]:
                reasoning.append((r["reasoning_bytes"] + 3) // 4)
                reasoning_estimated = True
            else:
                reasoning.append(None)
            if completion is not None and valid_thought:
                outputs.append(completion - thought)
            elif r["response_seen"]:
                outputs.append((r["output_bytes"] + 3) // 4)
                output_estimated = True
            else:
                outputs.append(None)
            provider_total = _number(u.get("total_tokens"))
            if inclusive is not None and completion is not None:
                total.append(inclusive + completion)
                total_estimated |= estimated_prompt
            elif provider_total is not None:
                total.append(provider_total)
            elif inclusive is not None and r["response_seen"]:
                total.append(inclusive + (r["output_bytes"] + 3) // 4 + (r["reasoning_bytes"] + 3) // 4)
                total_estimated = True
            else:
                total.append(None)
            if completion is not None and r["first"] is not None and r["end"] is not None:
                durations.append((completion, r["end"] - r["first"]))
            timings = r["timings"] or {}
            n, ms = _number(timings.get("prompt_n")), timings.get("prompt_ms")
            if n is not None and isinstance(ms, (int, float)) and not isinstance(ms, bool) and ms > 0:
                pp_tokens += n
                pp_seconds += ms / 1000
                pp_count += 1

        def summation(values):
            return sum(values) if values and all(v is not None for v in values) else None

        def display(value, estimated=False):
            return ("~" if estimated else "") + "{:,}".format(value) if value is not None else "N/A"

        input_total, cache_total, write_total = summation(inputs), summation(cached), summation(written)
        rate_base = summation(prompt_totals) if cache_compatible else None
        rate = ("{:.1f}%".format(100 * cache_total / rate_base)
                if rate_base and cache_total is not None else "N/A")
        generation_seconds = sum(seconds for _, seconds in durations)
        generation_speed = (sum(n for n, _ in durations) / generation_seconds
                            if len(durations) == len(completed_requests) and generation_seconds > 0 else None)
        tps = "{:.1f} tok/s".format(generation_speed) if generation_speed is not None else "N/A"
        execution_events.call("final_speed", generation_speed)
        pp = ("{:.1f} tok/s".format(pp_tokens / pp_seconds)
              if pp_seconds and pp_count == len(completed_requests) else "N/A")
        ttft = ("{:.2f} s".format(normal[0]["first"] - normal[0]["start"])
                if normal and normal[0]["first"] is not None else "N/A")
        elapsed = int(time.monotonic() - self.started)
        runtime = "{:02d}:{:02d}:{:02d}".format(elapsed // 3600, elapsed // 60 % 60, elapsed % 60)
        measured_cache = cache_total if cache_compatible else None
        new_total = (rate_base - measured_cache
                     if rate_base is not None and measured_cache is not None else None)
        reporter = execution_events.current()
        if reporter and getattr(reporter, "console_logs", True):
            execution_events.call("final_statistics",
                                  "Context: {} | Input total: {} | Cached: {} ({}) | New: {} | Output: {} | Reasoning: {} | "
                                  "{} | TTFT: {} | Requests: {}".format(
                                   context, display(rate_base, not cache_compatible), display(measured_cache), rate,
                                   display(new_total), display(summation(outputs), output_estimated),
                                   display(summation(reasoning), reasoning_estimated), tps, ttft, len(normal)))
        image_lines = media_lines(self.images)
        return "\n".join([
            "Context:    " + context, "Steps:      " + str(len(normal)),
            "Input:      " + display(input_total, input_estimated), "Output:     " + display(summation(outputs), output_estimated),
            "Reasoning:  " + display(summation(reasoning), reasoning_estimated), "Cache Read: " + display(cache_total),
            "Cache Rate: " + rate, "Total:      " + display(summation(total), total_estimated), "",
            "TPS:        " + tps, "PP:         " + pp, "TTFT:       " + ttft,
            "Run Time:   " + runtime,
        ] + image_lines)
