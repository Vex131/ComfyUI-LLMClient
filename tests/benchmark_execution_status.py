"""Opt-in transport microbenchmark; synthetic SSE, not real model throughput."""
import argparse
import asyncio
import json
import hashlib
import importlib.util
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import execution_events
from core.stats import RunStats
from providers import client


class Delivery:
    def __init__(self, mode="normal"):
        self.loop = asyncio.get_running_loop()
        self.mode = mode
        self.count = self.bytes = self.inflight = self.peak_inflight = 0
        self.metrics = 0
        self.previous_stage = None

    async def send_json(self, event, data, sid):
        self.inflight += 1
        self.peak_inflight = max(self.inflight, self.peak_inflight)
        try:
            if self.mode == "slow":
                await asyncio.sleep(0.4)
            if self.mode == "disconnected":
                raise ConnectionError("synthetic disconnected frontend")
            self.count += 1
            self.bytes += len(json.dumps(data).encode())
            if data["stage"] == self.previous_stage:
                self.metrics += 1
            self.previous_stage = data["stage"]
        finally:
            self.inflight -= 1


async def benchmark(duration, repeats, artifact):
    artifact.parent.mkdir(parents=True, exist_ok=True)
    async def provider(request):
        body = await request.json()
        rate, count = body["rate"], body["count"]
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        started = time.perf_counter()
        for i in range(count):
            if rate:
                await asyncio.sleep(max(0, started + (i + 1) * 2 / rate - time.perf_counter()))
            chunk = {"choices": [{"delta": {"content": "abcdef"}}],
                     "usage": {"completion_tokens": (i + 1) * 2}}
            await response.write(("data: " + json.dumps(chunk) + "\n\n").encode())
        await response.write(b"data: [DONE]\n\n")
        return response

    app = web.Application()
    app.router.add_post("/v1/chat/completions", provider)
    results = []
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        base = str(server.make_url("/v1"))

        async def run(rate, count, enabled, mode="normal"):
            delivery = Delivery(mode)
            reporter = execution_events.Reporter(delivery, "benchmark", "synthetic", "1") if enabled else None
            token = execution_events._current.set(reporter)
            stats = RunStats()
            tracemalloc.start()
            started, cpu = time.perf_counter(), time.process_time()
            try:
                if reporter:
                    reporter.emit(True)
                text, _ = await client.chat_stream(session, base, "", {
                    "model": "synthetic", "messages": [], "rate": rate, "count": count},
                    lambda _: None, stats=stats)
                assert len(text) == count * 6
                if reporter:
                    reporter.stage("completed")
            finally:
                execution_events._current.reset(token)
            elapsed, cpu = time.perf_counter() - started, time.process_time() - cpu
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            # Allow the single delivery task to drain without holding a stream
            # open or adding benchmark time to the consumption duration.
            if reporter:
                await asyncio.sleep(1.1 if mode == "slow" else 0.01)
            assert delivery.peak_inflight <= 1
            return {"rate_simulated_tok_s": rate, "chunks": count, "enabled": enabled,
                    "delivery": mode, "duration_s": elapsed, "cpu_s": cpu, "peak_bytes": peak,
                    "events": delivery.count, "metric_events": delivery.metrics,
                    "event_bytes": delivery.bytes, "peak_delivery_inflight": delivery.peak_inflight}

        for rate in (40, 80, 150, 250):
            for repeat in range(repeats):
                # Alternate ordering to reduce systematic warm-up bias.
                for enabled in ((False, True) if repeat % 2 == 0 else (True, False)):
                    results.append(await run(rate, int(rate * duration / 2), enabled))
        for count in (10000, 100000):
            for enabled in (False, True):
                results.append(await run(0, count, enabled))
        for mode in ("slow", "disconnected"):
            results.append(await run(250, int(250 * duration / 2), True, mode))
    summaries = []
    for rate in (40, 80, 150, 250):
        groups = [[r for r in results if r["rate_simulated_tok_s"] == rate
                   and r["enabled"] == enabled and r["delivery"] == "normal"] for enabled in (False, True)]
        summaries.append({
            "rate_simulated_tok_s": rate,
            "baseline_duration_median_s": statistics.median(r["duration_s"] for r in groups[0]),
            "enabled_duration_median_s": statistics.median(r["duration_s"] for r in groups[1]),
            "baseline_cpu_median_s": statistics.median(r["cpu_s"] for r in groups[0]),
            "enabled_cpu_median_s": statistics.median(r["cpu_s"] for r in groups[1]),
            "enabled_duration_range_s": [min(r["duration_s"] for r in groups[1]),
                                         max(r["duration_s"] for r in groups[1])],
        })
    artifact.write_text(json.dumps({
        "kind": "synthetic paced loopback SSE through existing chat_stream; no real inference",
        "duration_per_trial_s": duration, "repeats": repeats, "summaries": summaries,
        "runs": results, "real_provider_2_percent_target": "not qualified by this benchmark",
    }, indent=2), encoding="utf-8")
    print(json.dumps({"runs": len(results), "artifact": str(artifact), "summaries": summaries}, indent=2))


async def real_benchmark(provider, model, repeats, artifact):
    """Existing single transport consumer; no provider polling or raw text logs."""
    artifact.parent.mkdir(parents=True, exist_ok=True)
    results = []
    key = client.resolve_key(provider)
    payload = client.build_chat_payload(model, [
        {"role": "user", "content": "List the integers 1 through 300 in order, one per line. No commentary."}],
        {"max_output_tokens": 768, "reasoning_effort": "none"}, 7)
    payload_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as session:
        for repeat in range(repeats):
            for enabled in ((False, True) if repeat % 2 == 0 else (True, False)):
                delivery = Delivery()
                reporter = execution_events.Reporter(delivery, "benchmark", "synthetic", "1") if enabled else None
                token = execution_events._current.set(reporter)
                stats = RunStats()
                started, cpu = time.perf_counter(), time.process_time()
                try:
                    if reporter:
                        reporter.emit(True)
                    text, reasoning = await client.chat_stream(
                        session, provider, key, payload, lambda _: None, stats=stats)
                    if reporter:
                        reporter.stage("completed")
                finally:
                    execution_events._current.reset(token)
                elapsed, cpu = time.perf_counter() - started, time.process_time() - cpu
                await asyncio.sleep(0.01)
                request = stats.requests[-1]
                timings = request.get("timings") or {}
                usage = request.get("usage") or {}
                n, ms = timings.get("predicted_n"), timings.get("predicted_ms")
                provider_tps = n * 1000 / ms if isinstance(n, (int, float)) and isinstance(
                    ms, (int, float)) and ms > 0 else None
                local_seconds = (request["end"] - request["first"]) if request["first"] is not None else None
                tokens = usage.get("completion_tokens")
                results.append({
                    "enabled": enabled, "repeat": repeat, "duration_s": elapsed, "cpu_s": cpu,
                    "payload_sha256": payload_hash, "output_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "output_characters": len(text), "reasoning_characters": len(reasoning),
                    "completion_tokens_reported": tokens, "provider_decode_tps": provider_tps,
                    "local_stats_tps": tokens / local_seconds if tokens is not None and local_seconds else None,
                    "provider_timings": {k: timings.get(k) for k in (
                        "predicted_n", "predicted_ms", "predicted_per_second", "prompt_n", "prompt_ms") if k in timings},
                    "events": delivery.count, "event_bytes": delivery.bytes,
                })
    summary = {}
    for enabled, label in ((False, "baseline"), (True, "enabled")):
        runs = [r for r in results if r["enabled"] == enabled]
        summary[label] = {}
        for metric in ("duration_s", "cpu_s", "local_stats_tps", "provider_decode_tps"):
            values = [r[metric] for r in runs if r[metric] is not None]
            summary[label][metric] = {
                "median": statistics.median(values), "min": min(values), "max": max(values),
                "stdev": statistics.stdev(values) if len(values) > 1 else 0,
            } if values else None
    artifact.write_text(json.dumps({
        "kind": "real provider; existing chat_stream; bounded local delivery sink, not full rendered UI benchmark",
        "provider": provider, "model": model, "repeats": repeats, "summary": summary, "runs": results,
        "qualification": "Small sample; inspect variability before making any 2% throughput claim.",
    }, indent=2), encoding="utf-8")
    print(json.dumps({"runs": len(results), "summary": summary, "artifact": str(artifact)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/execution-status-performance.json"))
    parser.add_argument("--provider", default="", help="Opt-in real generation endpoint; uses existing vault credentials.")
    parser.add_argument("--model", default="")
    parser.add_argument("--reporter-module", type=Path,
                        help="Optional saved prior reporter for controlled implementation comparisons.")
    args = parser.parse_args()
    if args.reporter_module:
        spec = importlib.util.spec_from_file_location("previous_status_reporter", args.reporter_module)
        previous = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(previous)
        class PreviousReporter(previous.Reporter):
            def request_start(self, native_count=None, estimate=None, *args, **kwargs):
                return super().request_start(native_count, estimate)
        execution_events.Reporter = PreviousReporter
    if args.provider:
        if not args.model:
            parser.error("--model is required with --provider")
        asyncio.run(real_benchmark(args.provider, args.model, args.repeats, args.artifact))
    else:
        asyncio.run(benchmark(args.duration, args.repeats, args.artifact))
