"""Opt-in real-provider logging comparison; never changes host/server settings."""
import argparse
import asyncio
import hashlib
import itertools
import json
import logging
import statistics
import sys
import time
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import execution_events as events
from core.stats import RunStats
from providers import client
from services import structured_output


class CountingFileHandler(logging.FileHandler):
    progress = 0

    def emit(self, record):
        if record.levelno == logging.DEBUG and "Progress |" in record.msg:
            self.progress += 1
        super().emit(record)


async def benchmark(args):
    modes = ("baseline", "INFO", "DEBUG")
    report = {"kind": "real-provider headless logging comparison",
              "baseline": "same provider client and RunStats, no Reporter (pre-logging headless path)",
              "model": args.model, "output_token_limit": args.tokens, "trials": [],
              "limitations": [
                  "Bounded single-model trial, not every workload or provider.",
                  "Decode time includes client/network timing; external server scheduling is uncontrolled.",
                  "Own-process file handler, not the user's interactive console terminal.",
                  "Synchronous event-handler elapsed-time instrumentation is identical in all modes and adds timing overhead.",
                  "No host logging changes, cache clear, unload, restart or provider reconfiguration.",
              ]}
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    handler = CountingFileHandler(args.artifact.with_suffix(".log"), mode="w", encoding="utf-8")
    old_level, old_propagate = events._log.level, events._log.propagate
    events._log.addHandler(handler)
    events._log.propagate = False
    original_call = events.call
    event_ns = event_count = 0

    def measured_call(*values, **fields):
        nonlocal event_ns, event_count
        start = time.perf_counter_ns()
        try:
            return original_call(*values, **fields)
        finally:
            event_ns += time.perf_counter_ns() - start
            event_count += 1

    events.call = measured_call
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
            async with session.get(args.host + "/queue") as response:
                queue = await response.json()
            if queue.get("queue_running") or queue.get("queue_pending"):
                raise RuntimeError("ComfyUI is busy; benchmark not started.")
            key = client.resolve_key(args.provider)
            profile = await client.probe(session, args.provider, key)
            if not profile.get("ok"):
                raise RuntimeError("Provider discovery failed.")
            messages = [
                {"role": "system", "content": "Produce the requested schema-constrained JSON without reasoning."},
                {"role": "user", "content": "Output the only text value permitted by the JSON schema."},
            ]
            payload = client.build_chat_payload(args.model, messages, {
                "max_output_tokens": args.tokens, "reasoning_effort": "none", "temperature": 0}, 7)
            # A fixed enum controls MoE/decode work as well as length. Equal
            # token counts with different generated sequences are not comparable.
            schema = structured_output.settings("json", json.dumps({
                "type": "object", "properties": {"text": {"type": "string",
                    "enum": ["cedar violet lighthouse " * 1250]}},
                "required": ["text"], "additionalProperties": False}), "native", 0)
            payload["response_format"] = client.json_response_format(schema)
            report["fixed_output"] = "native JSON schema with one long enum; deliberately token-limited before completion"
            report["profile"] = profile["profile"]
            # One explicit warmup, not an automatic production cache-miss retry.
            warmup = RunStats()
            await client.chat_stream(session, args.provider, key, payload, lambda _: None, stats=warmup)
            usage = warmup.requests[-1]["usage"] or {}
            report["warmup_output_tokens"] = usage.get("completion_tokens")
            if report["warmup_output_tokens"] != args.tokens:
                report["outcome"] = "BLOCKED_MISSING_COMPARABLE_WARMUP_USAGE"
                args.artifact.write_text(json.dumps(report, indent=2), encoding="utf-8")
                raise RuntimeError("Fixed-output warmup lacks comparable provider-reported completion usage.")
            orders = list(itertools.permutations(modes))
            for block in range(args.blocks):
                for mode in orders[block % len(orders)]:
                    events._log.setLevel(logging.DEBUG if mode == "DEBUG" else logging.INFO)
                    reporter = None if mode == "baseline" else events.Reporter(None, None, "benchmark", "performance")
                    token = events._current.set(reporter)
                    event_ns = event_count = 0
                    handler.progress = 0
                    started = time.perf_counter()
                    try:
                        events.call("generation_start", "direct", args.model, args.provider, False, False)
                        stats = RunStats()
                        answer, _ = await client.chat_stream(
                            session, args.provider, key, payload, lambda _: None, stats=stats)
                        stats.render()
                        events.call("stage", "completed")
                    finally:
                        events._current.reset(token)
                    duration = time.perf_counter() - started
                    request = stats.requests[-1]
                    count = (request["usage"] or {}).get("completion_tokens")
                    if type(count) is not int or count != args.tokens or request["first"] is None:
                        raise RuntimeError("Benchmark did not produce comparable token-limited output.")
                    decode = request["end"] - request["first"]
                    details = request["usage"].get("prompt_tokens_details") or {}
                    row = {"block": block, "mode": mode, "output_tokens": count,
                           "decode_seconds": decode, "wall_seconds": duration,
                           "decode_tokens_per_second": count / decode,
                           "cached_input_tokens": details.get("cached_tokens"),
                           "input_tokens": request["usage"].get("prompt_tokens"),
                           "event_handler_ms": event_ns / 1e6, "event_calls": event_count,
                           "all_event_handler_percent_of_decode": event_ns / (decode * 1e9) * 100,
                           "periodic_debug_logs": handler.progress,
                           "output_digest": hashlib.sha256(answer.encode("utf-8")).hexdigest()}
                    report["trials"].append(row)
                    args.artifact.write_text(json.dumps(report, indent=2), encoding="utf-8")
                    print(json.dumps({k: row[k] for k in ("block", "mode", "output_tokens",
                        "decode_tokens_per_second", "event_handler_ms", "all_event_handler_percent_of_decode")}), flush=True)
            summary = {}
            for mode in modes:
                rows = [row for row in report["trials"] if row["mode"] == mode]
                summary[mode] = {
                    "trials": len(rows),
                    "aggregate_decode_tokens_per_second": sum(row["output_tokens"] for row in rows)
                        / sum(row["decode_seconds"] for row in rows),
                    "median_decode_tokens_per_second": statistics.median(
                        row["decode_tokens_per_second"] for row in rows),
                    "maximum_all_event_handler_percent_of_decode": max(
                        row["all_event_handler_percent_of_decode"] for row in rows),
                }
            for mode in ("INFO", "DEBUG"):
                summary[mode]["observed_throughput_change_percent"] = (
                    summary[mode]["aggregate_decode_tokens_per_second"] /
                    summary["baseline"]["aggregate_decode_tokens_per_second"] - 1) * 100
                ratios = []
                for block in range(args.blocks):
                    rows = {row["mode"]: row for row in report["trials"] if row["block"] == block}
                    ratios.append(rows[mode]["decode_tokens_per_second"] / rows["baseline"]["decode_tokens_per_second"])
                summary[mode]["paired_geometric_mean_throughput_change_percent"] = (
                    statistics.geometric_mean(ratios) - 1) * 100
                summary[mode]["within_two_percent_observed"] = (
                    summary[mode]["observed_throughput_change_percent"] >= -2)
            report["summary"] = summary
            report["output_digests_identical"] = len({row["output_digest"] for row in report["trials"]}) == 1
            report["outcome"] = ("PASS_BOUNDED_MEASUREMENTS" if report["output_digests_identical"]
                and all(summary[mode]["within_two_percent_observed"] for mode in ("INFO", "DEBUG"))
                and all(row["periodic_debug_logs"] >= 1 for row in report["trials"] if row["mode"] == "DEBUG")
                else "INCONCLUSIVE_OR_REGRESSION")
            args.artifact.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({"summary": summary, "outcome": report["outcome"]}, indent=2))
    finally:
        events.call = original_call
        events._log.removeHandler(handler)
        handler.close()
        events._log.setLevel(old_level)
        events._log.propagate = old_propagate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="http://127.0.0.1:8189")
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/inference-logging-live.json"))
    args = parser.parse_args()
    if not 1024 <= args.tokens <= 4096 or not 3 <= args.blocks <= 12:
        parser.error("Use 1024–4096 output tokens and 3–12 balanced blocks.")
    asyncio.run(benchmark(args))
