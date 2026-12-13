"""Synthetic reporter CPU cost only; not real-provider throughput certification."""
import io
import json
import logging
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import execution_events as events


def measure(level, logging_hooks=True, count=10000):
    events._log.setLevel(level)
    sink = io.StringIO()
    handler = logging.StreamHandler(sink)
    events._log.addHandler(handler)
    old_propagate = events._log.propagate
    events._log.propagate = False
    try:
        samples = []
        for _ in range(15):
            reporter = events.Reporter(None, None, "synthetic", "42")
            if not logging_hooks:
                reporter.log = lambda *args: None
                reporter._progress = lambda: None
            reporter.generation_start("Direct", "model", "fixture", True, False)
            reporter.request_start(estimate=100)
            chunk = {"choices": [{"delta": {"content": "token "}}]}
            started = time.perf_counter()
            for index in range(count):
                # Exercise an eligible progress log every simulated 10s (1000 chunks).
                if index % 1000 == 0:
                    reporter.log_progress_at -= 10
                reporter.chunk(chunk, None)
            reporter.stage("completed")
            samples.append(time.perf_counter() - started)
        return {"median_seconds": statistics.median(samples), "chunks": count,
                "trials": len(samples), "log_bytes": sink.tell()}
    finally:
        events._log.removeHandler(handler)
        events._log.propagate = old_propagate


if __name__ == "__main__":
    original = events._log.level
    try:
        result = {"kind": "synthetic CPU reporter microbenchmark; no provider/tokenization requests",
                  "baseline_hooks_suppressed": measure(logging.CRITICAL, False),
                  "INFO": measure(logging.INFO), "DEBUG": measure(logging.DEBUG),
                  "limitation": "No inference scheduling, console/disk latency or live throughput certification."}
        baseline = result["baseline_hooks_suppressed"]["median_seconds"]
        for level in ("INFO", "DEBUG"):
            result[level]["additional_cpu_ms_per_10000_chunks"] = (
                result[level]["median_seconds"] - baseline) * 1000
        artifact = Path("artifacts/inference-logging-performance.json")
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text(
            json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
    finally:
        events._log.setLevel(original)
