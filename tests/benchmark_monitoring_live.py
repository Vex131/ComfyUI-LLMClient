"""Opt-in live inference observation; run only after confirmed ComfyUI restart.

Local asynchronous delivery is a sink, not a browser, websocket, or host.
This script never changes provider configuration or clears caches.
"""
import argparse
import asyncio
import hashlib
import json
import logging
import statistics
import sys
import time
import uuid
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import execution_events as events
from core.stats import RunStats, _input_accounting
from providers import client

CONFIGS = (("minimal", False, False, logging.INFO), ("live", True, False, logging.INFO),
           ("logs_INFO", False, True, logging.INFO), ("full_INFO", True, True, logging.INFO),
            ("logs_DEBUG", False, True, logging.DEBUG), ("full_DEBUG", True, True, logging.DEBUG))
INTERVAL_CONFIGS = (("minimal", False, False, logging.INFO, None),
                    ("interval_0.25", True, False, logging.INFO, 0.25),
                    ("interval_1.0", True, False, logging.INFO, 1.0))
TARGETS = (4096, 16384, 32768, 65536, 100000, 128000)
OUTPUTS = (256, 512, 2048, 4096)

class BenchmarkBlocked(RuntimeError):
    """Only fixed, non-payload reason codes may be used here."""


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def prompt_for(target, nonce, sustained=False):
    # Roughly four characters/token, explicitly not a tokenizer measurement.
    line = "Synthetic evidence: cedar lighthouse violet signal. "
    request = ("\nProduce an exhaustive numbered technical report with at least 160 entries. "
               "Each entry must contain at least 100 words explaining a distinct engineering "
               "interpretation, limitation, experiment, or validation method for this evidence. "
               "Start at entry 1 and continue through all 160 entries without a conclusion, "
               "abbreviation, questions, or an offer to continue. Write the full report now."
               if sustained else
               "\nWrite a detailed original explanation of the evidence and its implications.")
    return f"Independent benchmark {nonce}\n" + line * max(1, target * 4 // len(line)) + request

async def calibrated_payload(session, args, key, model, target, output_limit):
    """Use authoritative tokenizer counts to approach the requested input size.

    This is explicit benchmark preparation, never part of Generate monitoring.
    No generation is sent until the final count and output headroom are safe.
    """
    nonce, construction_target = uuid.uuid4().hex, target
    # Construction units are character heuristics, not actual context tokens.
    construction_cap = min(524288, args.approved_max_context * 2)
    if not 1 <= target <= construction_cap or target + output_limit > args.approved_max_context:
        raise BenchmarkBlocked("invalid_calibration_target")
    for _ in range(3):
        payload = client.build_chat_payload(model, [{"role": "user", "content":
            prompt_for(construction_target, nonce, sustained=output_limit >= 2048)}],
            {"max_output_tokens": output_limit, "reasoning_effort": "none", "temperature": 0}, 7)
        count = await client.count_chat(session, args.provider, key, payload)
        if (not isinstance(count, dict) or count.get("status") != "ok"
                or count.get("equivalent") is not True or count.get("authoritative") is not True
                or type(count.get("tokens")) is not int or count["tokens"] <= 0):
            raise BenchmarkBlocked("native_count_unavailable")
        actual = count["tokens"]
        if actual + output_limit > args.approved_max_context:
            raise BenchmarkBlocked("native_count_over_approved_cap")
        if not construction_target / 8 <= actual <= construction_target * 8:
            raise BenchmarkBlocked("implausible_native_count")
        if abs(actual - target) <= target * .05:
            break
        construction_target = max(1, round(construction_target * target / actual))
        if construction_target > construction_cap:
            raise BenchmarkBlocked("calibration_construction_cap")
    if actual + output_limit > args.approved_max_context:
        raise BenchmarkBlocked("native_count_over_approved_cap")
    return payload, actual


def measurement(request):
    usage = request.get("usage") or {}
    raw = request.get("raw_usage") or {}
    _, inclusive, _, approximate, compatible = _input_accounting(request)
    prompt = raw.get("prompt_tokens")
    prompt = prompt if type(prompt) is int and prompt >= 0 and compatible and not approximate and prompt == inclusive else None
    completion = usage.get("completion_tokens")
    # Normalization may infer fields; require a provider-reported output count.
    reported = next((raw[k] for k in ("completion_tokens", "output_tokens")
                     if type(raw.get(k)) is int and raw[k] >= 0), None)
    completion = completion if type(completion) is int and completion == reported else None
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    cached = cached if type(cached) is int and prompt is not None and 0 <= cached <= prompt else None
    first, start, end = request.get("first"), request.get("start"), request.get("end")
    decode = end - first if first is not None and end is not None and end > first else None
    timings = request.get("timings") or {}
    valid = prompt is not None and completion is not None and decode is not None
    return {"valid": valid, "invalid_reason": None if valid else "missing_or_incompatible_provider_usage_or_decode_timing",
            "input_tokens": prompt, "cached_input_tokens": cached,
            "new_input_tokens": prompt - cached if cached is not None else None,
            "output_tokens": completion, "ttft_seconds": first - start if first is not None and start is not None else None,
            "decode_seconds": decode, "decode_tps": completion / decode if completion is not None and decode else None,
            "provider_prompt_n": timings.get("prompt_n"), "provider_prompt_ms": timings.get("prompt_ms"),
            "provider_decode_n": timings.get("predicted_n"), "provider_decode_ms": timings.get("predicted_ms")}


def compare(rows):
    """Pair only same target/output/block/cache phase; identity differences remain observational."""
    groups = {}
    for row in rows:
        key = (row["target"], row["output_limit"], row["block"], row["phase"])
        groups.setdefault(key, {})[row["configuration"]] = row
    pairs = {}
    for group in groups.values():
        base = group.get("minimal")
        if not base or not base["valid"] or not base["decode_tps"]:
            continue
        for name, row in group.items():
            if name == "minimal" or not row["valid"] or row["decode_tps"] is None:
                continue
            identity = (row["output_digest"] == base["output_digest"] and
                        row["reasoning_digest"] == base["reasoning_digest"] and
                        row["output_tokens"] == base["output_tokens"])
            cache = (row["cached_input_tokens"] is not None and
                     row["cached_input_tokens"] == base["cached_input_tokens"] and
                     row["input_tokens"] == base["input_tokens"])
            pairs.setdefault(name, []).append({"change_percent": 100 * (row["decode_tps"] / base["decode_tps"] - 1),
                                              "identity_equal": identity, "cache_counts_equal": cache})
    return {name: {"pairs": len(values), "median_change_percent": statistics.median(v["change_percent"] for v in values),
                   "min_change_percent": min(v["change_percent"] for v in values),
                   "max_change_percent": max(v["change_percent"] for v in values),
                   "all_output_identity_equal": all(v["identity_equal"] for v in values),
                   "all_cache_counts_equal": all(v["cache_counts_equal"] for v in values),
                   "outcome": "OBSERVATIONAL_NOT_CAUSAL"}
            for name, values in pairs.items()}


class Sink:
    def __init__(self):
        self.loop = asyncio.get_running_loop()
        self.count = 0
        self.measurements = []
        self.terminal = asyncio.Event()

    async def send_json(self, event, data, sid):
        self.count += 1
        if len(self.measurements) < 10000:
            self.measurements.append((data.get("elapsed_ms"), data.get("stage"),
                                      data.get("request_index")))
        if data.get("stage") in ("completed", "failed", "cancelled"):
            self.terminal.set()


class TimedHandler(logging.Handler):
    def __init__(self, path):
        super().__init__()
        self.file = path.open("w", encoding="utf-8")
        self.count = self.debug = self.format_ns = self.io_ns = 0
        self.setFormatter(logging.Formatter("%(levelname)s %(message)s"))

    def emit(self, record):
        start = time.perf_counter_ns()
        text = self.format(record)
        self.format_ns += time.perf_counter_ns() - start
        start = time.perf_counter_ns()
        self.file.write(text + "\n")
        self.file.flush()
        self.io_ns += time.perf_counter_ns() - start
        self.count += 1
        self.debug += record.levelno == logging.DEBUG

    def close(self):
        self.file.close()
        super().close()


async def trial(session, args, key, model, payload, config, handler):
    name, live, logs, level = config[:4]
    events._log.setLevel(level)
    sink = Sink()
    reporter = events.Reporter(sink, "local", "benchmark", "benchmark", live_stats=live, console_logs=logs)
    if len(config) == 5 and config[4] is not None:
        reporter.configure({"console_logs": logs, "log_level": "INFO",
                            "request_diagnostics": False, "cache_diagnostics": False,
                            "performance_profiling": False, "effective_prompt_trace": False,
                            "live_stats_interval": config[4]})
    token = events._current.set(reporter)
    original = events.call
    handler_cpu = handler_wall = calls = chunks = 0
    def measured(*values, **fields):
        nonlocal handler_cpu, handler_wall, calls
        start, wall_start = time.thread_time_ns(), time.perf_counter_ns()
        try:
            return original(*values, **fields)
        finally:
            handler_cpu += time.thread_time_ns() - start
            handler_wall += time.perf_counter_ns() - wall_start
            calls += 1
    def observed_chunk(_):
        nonlocal chunks
        chunks += 1
    events.call = measured
    before = (handler.count, handler.debug, handler.format_ns, handler.io_ns)
    wall, cpu = time.perf_counter_ns(), time.process_time_ns()
    try:
        reporter.emit(True)
        events.call("generation_start", "direct", "discovered-model", "provider", False, False)
        stats = RunStats()
        answer, reasoning = await client.chat_stream(
            session, args.provider, key, payload, observed_chunk, stats=stats,
            context_target=args.approved_max_context)
        rendered = stats.render()
        events.call("stage", "completed")
        await asyncio.wait_for(sink.terminal.wait(), 3)
        row = measurement(stats.requests[-1])
        row.update(configuration=name, output_digest=digest(answer), reasoning_digest=digest(reasoning),
                   final_stats_digest=digest(rendered), wall_seconds=(time.perf_counter_ns() - wall) / 1e9,
                    process_cpu_ms=(time.process_time_ns() - cpu) / 1e6, reporter_handler_cpu_ms=handler_cpu / 1e6,
                    reporter_handler_wall_ms=handler_wall / 1e6, streaming_chunks=chunks,
                    payload_digest=digest(json.dumps(payload, sort_keys=True)),
                    event_calls=calls, events_delivered=sink.count,
                    live_stats_interval=reporter.live_stats_interval,
                    status_timestamps=sink.measurements, log_count=handler.count - before[0],
                   debug_log_count=handler.debug - before[1], log_format_ms=(handler.format_ns - before[2]) / 1e6,
                   log_io_ms=(handler.io_ns - before[3]) / 1e6)
        return row
    finally:
        events.call = original
        events._current.reset(token)


async def benchmark(args):
    configurations = INTERVAL_CONFIGS if getattr(args, "interval_comparison", False) else CONFIGS
    report = {"kind": "live provider observation; local async sink, not browser or host",
                "trials": [], "outcome": "INCONCLUSIVE",
              "limitations": ["Target sizes are character-based estimates, actual usage is provider-reported.",
                              "Different output and cache counts are observational, not causal.",
                              "No host logging, provider configuration, cache or model lifecycle changes.",
                               "This script cannot certify a 2% overhead target.",
                               "Per-callback thread CPU can be quantized on Windows; wall timing is also recorded.",
                               "Only warm comparisons share the exact input prefix. Cold calibration has no monitoring comparator.",
                               "Native token counting is safety preflight, outside measured generation; monitoring adds no request."]}
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    handler = TimedHandler(args.artifact.with_suffix(".log"))
    old_level, old_propagate = events._log.level, events._log.propagate
    events._log.addHandler(handler)
    events._log.propagate = False
    def save():
        args.artifact.write_text(json.dumps(report, indent=2), encoding="utf-8")
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as session:
            async with session.get(args.host.rstrip("/") + "/queue") as response:
                response.raise_for_status()
                queue = await response.json()
            if not isinstance(queue, dict) or "queue_running" not in queue or "queue_pending" not in queue or queue["queue_running"] or queue["queue_pending"]:
                raise BenchmarkBlocked("queue_unavailable_or_busy")
            key = client.resolve_key(args.provider)
            profile = await client.probe(session, args.provider, key)
            if not profile.get("ok") or profile.get("profile") != "strata":
                raise BenchmarkBlocked("strata_discovery_failed")
            root = client.origin_root(args.provider)
            health = await client._get_json(session, root + "/health", client._headers(key))
            props = await client._get_json(session, root + "/props", client._headers(key))
            model = health.get("model") if isinstance(health, dict) else None
            if not isinstance(model, str) or model not in [m.get("id") for m in profile.get("models", []) if isinstance(m, dict)]:
                raise BenchmarkBlocked("current_model_not_verified")
            capacity = profile.get("context")
            if type(capacity) is not int or args.approved_max_context > capacity:
                raise BenchmarkBlocked("approved_cap_exceeds_verified_provider_capacity")
            report["discovery"] = {"profile": "strata", "model_digest": digest(model),
                                   "context": profile.get("context") if type(profile.get("context")) is int else None,
                                   "health_status": health.get("status") if health.get("status") in ("ok", "healthy", "ready") else "other",
                                   "properties": {k: props[k] for k in ("slot_n_ctx", "total_n_ctx")
                                                  if isinstance(props, dict) and type(props.get(k)) is int}}
            # Warm the engine without touching any measured independent prefix.
            warm_payload = client.build_chat_payload(model, [{"role": "user", "content": "Reply READY."}],
                {"max_output_tokens": 16, "reasoning_effort": "none", "temperature": 0}, 7)
            report["engine_warmup"] = await trial(session, args, key, model, warm_payload, configurations[0], handler)
            save()
            for target in args.targets:
                for output_limit in args.outputs:
                    for block in range(args.blocks):
                        # One independent cold prefix, then identical warm input in every mode.
                        # Distinct prefixes per mode would defeat paired workload identity.
                        payload, calibrated_count = await calibrated_payload(
                            session, args, key, model, target, output_limit)
                        order = list(configurations[block % len(configurations):] + configurations[:block % len(configurations)])
                        for phase in ("cold_initial", "warm_repeat"):
                            for config in (configurations[:1] if phase == "cold_initial" else order):
                                try:
                                    async with session.get(args.host.rstrip("/") + "/queue") as response:
                                        response.raise_for_status()
                                        queue = await response.json()
                                    if (not isinstance(queue, dict) or "queue_running" not in queue
                                            or "queue_pending" not in queue or queue["queue_running"]
                                            or queue["queue_pending"]):
                                        raise BenchmarkBlocked("queue_unavailable_or_busy")
                                    count = await client.count_chat(session, args.provider, key, payload)
                                    if (not isinstance(count, dict) or count.get("status") != "ok"
                                            or count.get("equivalent") is not True or count.get("authoritative") is not True
                                            or type(count.get("tokens")) is not int or count["tokens"] < 0
                                            or count["tokens"] + output_limit > args.approved_max_context):
                                        raise BenchmarkBlocked("native_count_unavailable_or_over_approved_cap")
                                    row = await trial(session, args, key, model, payload, config, handler)
                                    row["preflight_native_input_tokens"] = count["tokens"]
                                    row["calibrated_input_tokens"] = calibrated_count
                                    row["output_limit_reached"] = row.get("output_tokens") == output_limit
                                    row["sustained_output_obtained"] = (
                                        row.get("output_tokens") is not None and row["output_tokens"] >= 2048)
                                except BenchmarkBlocked as exc:
                                    row = {"configuration": config[0], "valid": False, "error": str(exc)}
                                except Exception:
                                    row = {"configuration": config[0], "valid": False, "error": "trial_failed_redacted"}
                                row.update(target=target, target_is_estimate=True, output_limit=output_limit, block=block, phase=phase)
                                report["trials"].append(row)
                                save()
            report["summary"] = compare(report["trials"])
            report["summary_by_workload"] = {
                f"{target}_{output}_{phase}": compare([r for r in report["trials"]
                    if r["target"] == target and r["output_limit"] == output and r["phase"] == phase])
                for target in args.targets for output in args.outputs for phase in ("cold_initial", "warm_repeat")}
            if any(not row["valid"] for row in report["trials"]):
                report["outcome"] = "BLOCKED_INVALID_TRIALS"
            elif any(row["output_limit"] >= 2048 and not row.get("sustained_output_obtained")
                     for row in report["trials"]):
                report["outcome"] = "PARTIAL_SUSTAINED_OUTPUT_NOT_REACHED"
            save()
    except BenchmarkBlocked as exc:
        report["outcome"] = "BLOCKED_" + str(exc).upper()
        save()
    except Exception:
        report["outcome"] = "BLOCKED_PREFLIGHT_OR_RUNTIME_REDACTED"
        save()
    finally:
        events._log.removeHandler(handler)
        handler.close()
        events._log.setLevel(old_level)
        events._log.propagate = old_propagate
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="http://127.0.0.1:8189")
    parser.add_argument("--interval-comparison", action="store_true",
                        help="Focused OFF/0.25s/1.0s comparison of the current gated reporter; observational.")
    parser.add_argument("--provider", required=True)
    parser.add_argument("--approved-max-context", required=True, type=int)
    parser.add_argument("--resources-confirmed", action="store_true")
    parser.add_argument("--targets", nargs="+", type=int, default=[4096, 16384, 32768])
    parser.add_argument("--outputs", nargs="+", type=int, default=[512])
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/monitoring-live.json"))
    args = parser.parse_args(argv)
    if (not 1 <= args.blocks <= 12 or any(t not in TARGETS for t in args.targets)
            or any(o not in OUTPUTS for o in args.outputs)
            or any(t + max(args.outputs) > args.approved_max_context for t in args.targets)):
        parser.error("Invalid matrix or approved context cap (includes output allowance).")
    if max(args.targets) > 32768 and not args.resources_confirmed:
        parser.error("Contexts above 32k require --resources-confirmed.")
    return args


if __name__ == "__main__":
    result = asyncio.run(benchmark(parse_args()))
    print(json.dumps({"outcome": result["outcome"], "trials": len(result["trials"])}))
