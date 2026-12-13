"""Opt-in installed-host continuity comparison across monitoring preferences.

Run only after user-confirmed restart and provider-idle/resource approval.
Uses disposable memory-OFF branches; never edits existing sessions or caches.
"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sys
import uuid

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.qualify_session_continuity import (
    evidence_text, host_run, inputs, metric, preview, previews, assess_reuse,
)


async def qualify(args):
    report = {"kind": "actual installed-host Generate continuity across monitoring preferences",
              "rows": [], "limitations": [
                  "Bounded text-only branched continuation; not every provider or cache residency guarantee.",
                  "Prefix equality is independently covered at the HTTP fixture boundary.",
                  "Generation timing differences are observational, not causal throughput certification."]}
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as session:
        async with session.get(args.host + "/queue") as response:
            queue = await response.json()
        if queue.get("queue_running") or queue.get("queue_pending"):
            raise RuntimeError("Host is busy; qualification not started.")
        root = {"1": {"class_type": "LLMGenerate", "inputs": inputs(
            args.provider, args.model, evidence_text(4096, uuid.uuid4().hex),
            live_stats=False, console_logs=False)}}
        previews(root, "1", "10")
        history, events, duration = await host_run(session, args.host, root)
        inherited = preview(history, "10", 2)
        initial_stats = preview(history, "10", 3)
        eligible = int(metric(initial_stats, "Context"))
        report["root"] = {"eligible_input": eligible, "event_count": len(events),
                           "wall_seconds": duration, "monitoring": "OFF/OFF"}
        if len(events) != 1 or events[0].get("live_stats") is not False:
            raise AssertionError("Disabled root emitted unexpected intermediate status.")
        for live, logs in ((True, True), (True, False), (False, True), (False, False)):
            graph = {"1": {"class_type": "LLMGenerate", "inputs": inputs(
                args.provider, args.model, "Continue using the earlier evidence. Reply OK.",
                system_prompt="", session=inherited, live_stats=live, console_logs=logs)}}
            previews(graph, "1", "10")
            history, events, duration = await host_run(session, args.host, graph)
            statistics = preview(history, "10", 3)
            encoded = json.loads(preview(history, "10", 2))
            entry = encoded["entry"]
            total, cached, fresh = (metric(statistics, name) for name in ("Context", "Cache Read", "Input"))
            if any(value is None for value in (total, cached, fresh)):
                raise AssertionError("Missing installed-host cache accounting.")
            # Final stats retains continuation semantics even with no live metrics.
            reason = "provider_reported_current_request_cache_tokens"
            status = "reused" if fresh == 0 else "partial" if cached else "miss"
            if f"{status} ({reason})" not in statistics:
                raise AssertionError("Continuation boundary not retained in final stats.")
            assessed = assess_reuse(eligible, int(total), int(cached), int(fresh), status=status, reason=reason)
            if assessed["outcome"] != "PASS":
                raise AssertionError("Inherited cache reuse below bounded qualification target.")
            if len(entry["messages"]) != 4 or not entry["instructions"]["custom"]:
                raise AssertionError("Monitoring changed canonical inheritance.")
            if not live and (len(events) != 1 or events[0].get("live_stats") is not False):
                raise AssertionError("Disabled monitoring emitted intermediate status.")
            report["rows"].append({
                "live_stats": live, "console_logs": logs, "input_tokens": int(total),
                "cached_input_tokens": int(cached), "new_input_tokens": int(fresh),
                "events": len(events), "wall_seconds": duration, **assessed,
                "canonical_messages": len(entry["messages"]),
                "canonical_digest": hashlib.sha256(json.dumps(entry["messages"], sort_keys=True).encode()).hexdigest(),
            })
    report["outcome"] = "PASS_BOUNDED_MONITORING_CONTINUITY"
    args.artifact.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="http://127.0.0.1:8189")
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/monitoring-controls-continuity.json"))
    asyncio.run(qualify(parser.parse_args()))
