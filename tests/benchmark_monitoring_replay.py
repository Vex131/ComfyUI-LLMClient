"""Identical-stream reporting replay, not measured LLM inference throughput.

The production RunStats/Reporter and bounded asynchronous delivery path run
unchanged. Only their monotonic clocks are replaced with an identical virtual
schedule. Socket serialization/write and logging formatting/file I/O use real
clocks. Browser costs require the separate installed-browser qualification.
"""
import argparse
import asyncio
import hashlib
import json
import logging
import math
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import execution_events as events
from core import stats as accounting

CONFIGURATIONS = (
    ("minimal", False, False, logging.INFO),
    ("monitoring", True, False, logging.INFO),
    ("logging_INFO", False, True, logging.INFO),
    ("full_INFO", True, True, logging.INFO),
    ("logging_DEBUG", False, True, logging.DEBUG),
    ("full_DEBUG", True, True, logging.DEBUG),
)


def stream_fixture(chunks=12000):
    """All modes receive the same fragments, usage, boundaries and timestamps."""
    if chunks < 300 or chunks % 3:
        raise ValueError("chunks must be a multiple of three and at least 300")
    per_request = chunks // 3
    for request in range(3):
        yield (request * per_request * .02, "start", request)
        for index in range(per_request):
            # Tool call is generated in request 1; request 2 follows execution.
            phase = "reasoning_content" if index < per_request // 4 else "content"
            delta = {phase: ("consider " if phase == "reasoning_content" else "cedar violet ")}
            if request == 0 and index == per_request - 1:
                delta = {"tool_calls": [{"function": {"name": "fixture_tool", "arguments": "{}"}}]}
            chunk = {"choices": [{"delta": delta}]}
            if index % 50 == 0 or index == per_request - 1:
                chunk["usage"] = {
                    "prompt_tokens": 32000 + request * 1000,
                    "completion_tokens": index + 1,
                    "prompt_tokens_details": {"cached_tokens": 31000 + request * 1000},
                }
            yield ((request * per_request + index + 1) * .02, "chunk", chunk)
        yield ((request + 1) * per_request * .02, "end", request)


class TimedHandler(logging.Handler):
    """Own-process regular file output; neither a terminal nor the host console."""
    def __init__(self, path):
        super().__init__()
        self.file = path.open("a", encoding="utf-8")
        self.format_ns = self.io_ns = self.count = self.debug = 0
        self.setFormatter(logging.Formatter("%(levelname)s %(message)s"))

    def emit(self, record):
        started = time.perf_counter_ns()
        text = self.format(record)
        self.format_ns += time.perf_counter_ns() - started
        started = time.perf_counter_ns()
        self.file.write(text + "\n")
        self.file.flush()
        self.io_ns += time.perf_counter_ns() - started
        self.count += 1
        self.debug += record.levelno == logging.DEBUG

    def close(self):
        self.file.close()
        super().close()


class SocketDelivery:
    def __init__(self, socket):
        self.socket = socket
        self.loop = asyncio.get_running_loop()
        self.serialization_ns = self.dispatch_ns = self.count = self.bytes = 0

    async def send_json(self, event, data, sid):
        started = time.perf_counter_ns()
        encoded = json.dumps({"type": event, "data": data})
        self.serialization_ns += time.perf_counter_ns() - started
        started = time.perf_counter_ns()
        await self.socket.send_str(encoded)
        self.dispatch_ns += time.perf_counter_ns() - started
        self.count += 1
        self.bytes += len(encoded.encode())


def summarize(rows):
    summary = {}
    for name, *_ in CONFIGURATIONS:
        group = [row for row in rows if row["configuration"] == name]
        wall = [row["replay_wall_ms"] for row in group]
        cpu = [row["event_handler_cpu_ms"] for row in group]
        if not group:
            continue
        summary[name] = {
            "trials": len(group), "wall_median_ms": statistics.median(wall),
            "wall_min_ms": min(wall), "wall_max_ms": max(wall),
            "wall_stdev_ms": statistics.stdev(wall) if len(wall) > 1 else 0,
            "handler_cpu_median_ms": statistics.median(cpu),
            "handler_cpu_p95_ms": sorted(cpu)[min(len(cpu) - 1, math.ceil(len(cpu) * .95) - 1)],
            "events_median": statistics.median(row["events_emitted"] for row in group),
            "logs_median": statistics.median(row["log_messages"] for row in group),
            "debug_min": min(row["debug_messages"] for row in group),
        }
    if "minimal" in summary:
        base = summary["minimal"]["wall_median_ms"]
        for name, value in summary.items():
            value["wall_difference_vs_minimal_percent"] = 100 * (value["wall_median_ms"] / base - 1)
            value["incremental_handler_cpu_ms"] = (
                value["handler_cpu_median_ms"] - summary["minimal"]["handler_cpu_median_ms"])
    return summary


async def trial(fixture, configuration, handler, block=0, memory=False):
    name, live, logs, level = configuration
    events._log.setLevel(level)  # This benchmark process only, never the installed host.
    initial = (handler.count, handler.debug, handler.format_ns, handler.io_ns)
    clock = SimpleNamespace(now=1000.0)
    connected = asyncio.Future()

    async def socket_handler(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        connected.set_result(ws)
        async for _ in ws:
            pass
        return ws

    app = web.Application()
    app.router.add_get("/ws", socket_handler)
    terminal = asyncio.Event()
    received = []
    request = None
    handler_cpu_ns = 0
    handler_wall_ns = 0

    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        async with session.ws_connect(server.make_url("/ws")) as receiver:
            delivery = SocketDelivery(await connected)

            async def consume():
                async for message in receiver:
                    if message.type == aiohttp.WSMsgType.TEXT:
                        data = json.loads(message.data)["data"]
                        received.append(data)
                        if data["stage"] in ("completed", "failed", "cancelled"):
                            terminal.set()

            reader = asyncio.create_task(consume())
            with patch.object(events, "time", SimpleNamespace(monotonic=lambda: clock.now)), \
                    patch.object(accounting, "time", SimpleNamespace(monotonic=lambda: clock.now)):
                reporter = events.Reporter(delivery, "replay", "identical", "fixture",
                                           live_stats=live, console_logs=logs)
                token = events._current.set(reporter)
                stats = accounting.RunStats()
                if memory:
                    tracemalloc.start()
                wall_start, cpu_start = time.perf_counter_ns(), time.process_time_ns()
                try:
                    reporter.emit(True)
                    reporter.generation_start("agent", "synthetic", "fixture", True, False)
                    for timestamp, kind, value in fixture:
                        clock.now = 1000 + timestamp
                        cpu, wall = time.thread_time_ns(), time.perf_counter_ns()
                        if kind == "start":
                            if value == 1:
                                events.stage("tool", tool_name="fixture_tool")
                                events.call("tool_completed", "fixture_tool", "ok", .125)
                            elif value == 2:
                                events.stage("finalizing")
                            request = stats.start({"messages": []})
                            events.call("request_start", estimate=32000 + value * 1000, capacity=131072)
                        elif kind == "chunk":
                            stats.chunk(request, value)
                        else:
                            stats.finish(request)
                            events.call("request_end")
                        handler_cpu_ns += time.thread_time_ns() - cpu
                        handler_wall_ns += time.perf_counter_ns() - wall
                        # Fixed cooperative schedule, not a timer/polling loop.
                        await asyncio.sleep(0)
                    final_stats = stats.render()
                    reporter.stage("completed")
                    await asyncio.wait_for(terminal.wait(), 3)
                    elapsed = time.perf_counter_ns() - wall_start
                    process_cpu = time.process_time_ns() - cpu_start
                    peak = tracemalloc.get_traced_memory()[1] if memory else None
                finally:
                    if memory:
                        tracemalloc.stop()
                    events._current.reset(token)
                    await receiver.close()
                    await reader
    counts = [len(json.dumps(value)) for _, kind, value in fixture if kind == "chunk"]
    return {
        "configuration": name, "block": block, "live_stats": live, "console_logs": logs,
        "log_level": logging.getLevelName(level), "chunks": len(counts),
        "fixture_sha256": hashlib.sha256(json.dumps(fixture, sort_keys=True).encode()).hexdigest(),
        "virtual_duration_seconds": fixture[-1][0],
        "event_handler_cpu_ms": handler_cpu_ns / 1e6,
        "event_handler_wall_ms": handler_wall_ns / 1e6,
        "serialization_ms": delivery.serialization_ns / 1e6,
        "dispatch_socket_write_ms": delivery.dispatch_ns / 1e6,
        "log_formatting_ms": (handler.format_ns - initial[2]) / 1e6,
        "log_file_io_ms": (handler.io_ns - initial[3]) / 1e6,
        "replay_wall_ms": elapsed / 1e6, "process_cpu_ms": process_cpu / 1e6,
        "peak_traced_bytes": peak, "memory_instrumented": memory,
        "events_emitted": delivery.count, "events_received": len(received),
        "event_bytes": delivery.bytes, "log_messages": handler.count - initial[0],
        "debug_messages": handler.debug - initial[1],
        "final_stats_sha256": hashlib.sha256(final_stats.encode()).hexdigest(),
        "provider_requests": 0, "browser_processing_ms": None, "canvas_redraws": None,
    }


async def benchmark(args):
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    fixture = list(stream_fixture(args.chunks))
    handler = TimedHandler(args.artifact.with_suffix(".log"))
    old_level, old_propagate = events._log.level, events._log.propagate
    events._log.addHandler(handler)
    events._log.propagate = False
    try:
        # Warm up all code paths, excluded rather than selectively dropping slow trials.
        for configuration in CONFIGURATIONS:
            await trial(fixture, configuration, handler, block=-1)
        rows = []
        for block in range(args.repeats):
            order = list(CONFIGURATIONS[block % 6:] + CONFIGURATIONS[:block % 6])
            if block % 2:
                order.reverse()
            for configuration in order:
                rows.append(await trial(fixture, configuration, handler, block))
        memory_rows = [await trial(fixture, config, handler, memory=True) for config in CONFIGURATIONS]
    finally:
        events._log.removeHandler(handler)
        handler.close()
        events._log.setLevel(old_level)
        events._log.propagate = old_propagate
    invalid = []
    if len({row["fixture_sha256"] for row in rows}) != 1:
        invalid.append("nonidentical fixture")
    if len({row["final_stats_sha256"] for row in rows}) != 1:
        invalid.append("final accounting differs")
    for row in rows:
        if not row["live_stats"] and row["events_emitted"] != 1:
            invalid.append("disabled live stats emitted other than one terminal event")
        if not row["console_logs"] and row["log_messages"]:
            invalid.append("disabled routine logs")
        if row["console_logs"] and row["log_level"] == "DEBUG" and row["debug_messages"] < 2:
            invalid.append("DEBUG periodic path not exercised multiple times")
    report = {
        "kind": "controlled identical-stream replay; NOT LLM inference throughput",
        "transport": "production Reporter._deliver -> JSON serialization -> local aiohttp WebSocket -> Python receiver",
        "schedule": "20ms virtual spacing; same cooperative yield after every replay action; real wall/CPU costs",
        "cpu_clock": {"implementation": time.get_clock_info("thread_time").implementation,
                      "declared_resolution_seconds": time.get_clock_info("thread_time").resolution,
                      "limitation": "Short per-callback CPU deltas may be quantized on Windows. "
                                    "High-resolution handler wall times are reported separately; "
                                    "do not treat CPU deltas as exact isolated instruction cost."},
        "outcome": "INVALID" if invalid else "VALID_ISOLATED_REPLAY", "invalid_reasons": sorted(set(invalid)),
        "summary": summarize(rows), "trials": rows, "separate_memory_trials": memory_rows,
        "limitations": [
            "Virtual time exposes periodic DEBUG work without measuring real inference or real-time paced throughput.",
            "Local socket writes include scheduling/backpressure, not browser processing or physical remote network latency.",
            "Console/file numbers use a flushed own-process file, not the installed host terminal.",
            "Memory instrumentation is separate; peaks include fixtures/transport and do not alone prove bounded long-run growth.",
            "Browser processing/redraw is unmeasured here and remains null; installed Chrome qualification is required.",
            "Relative unpaced replay percentages are not percentages of provider decode time.",
        ],
    }
    args.artifact.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"outcome": report["outcome"], "summary": report["summary"],
                      "artifact": str(args.artifact)}, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=int, default=12000)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/monitoring-replay.json"))
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("At least three repeated trials are required")
    asyncio.run(benchmark(args))
