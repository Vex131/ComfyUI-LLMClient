"""Run focused Phase 3 session qualification and write sanitized evidence."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "development" / "video-support" / "evidence" / "phase-03"
PYTHON = os.environ.get("VIDEO_QUALIFICATION_PYTHON", sys.executable)
RUNTIME_SOURCES = (
    "services/video.py", "services/video_content.py", "services/images.py",
    "core/session_transport.py", "core/memory.py", "core/generation/preparation.py",
    "core/generation/direct.py", "core/generation/agent.py", "nodes/generate.py",
)


def source_hashes():
    return {
        path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        for path in RUNTIME_SOURCES
    }


def main():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    command = [PYTHON, "-m", "unittest", "tests.test_video_sessions",
               "tests.test_session_promotion", "tests.test_session_transport", "-v"]
    before_hashes = source_hashes()
    with tempfile.TemporaryDirectory() as temporary:
        observations = Path(temporary) / "observations.json"
        environment = dict(os.environ, VIDEO_SESSION_EVIDENCE=str(observations))
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True,
                                env=environment)
        measured = json.loads(observations.read_text(encoding="utf-8")) if observations.exists() else []
    after_hashes = source_hashes()
    run = {
        "command": " ".join(command),
        "exit_code": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }
    if result.returncode:
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        return result.returncode

    # Evidence is deliberately descriptive rather than a claim of cache hits:
    # no provider instrumentation is present in a local synthetic HTTP fixture.
    baseline = {
        "qualification": "current-source local sampled-video session qualification",
        "baseline_provenance": "Initial seven session tests ran before runtime edits; this expanded rerun records current sources, not historical Phase 2 hashes.",
        "focused_command": run["command"],
        "focused_exit_code": run["exit_code"],
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_source_sha256_before": before_hashes,
        "runtime_source_sha256_after": after_hashes,
        "runtime_sources_unchanged_during_qualification": before_hashes == after_hashes,
        "provider": "synthetic local aiohttp responder; no remote calls",
        "canonical_contract": {
            "image_part": {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,<omitted>"},
            },
            "raw_base64_retained": False,
            "ordered_payload_identity": "SHA-256 per decoded PNG; message-envelope SHA-256",
        },
        "session_transport": {
            "hmac": "process-local; prior-process envelope rejected",
            "maximum_bytes": 134217728,
            "media_is_allowlisted_image_url": True,
        },
        "observations": measured,
        "fixture_metadata_transitions": {
            "compatible_empty_promotion_retains_checkpoint_and_anchor":
                "tests.test_session_promotion.SessionPromotionTests.test_complete_temporary_chains_preserve_metadata_on_empty_promotion",
            "nonempty_promotion_invalidates_checkpoint_and_anchor":
                "tests.test_session_promotion.SessionPromotionTests.test_nonempty_target_keeps_destination_and_invalidates_inherited_metadata",
            "runtime_preparation_and_per-frame_PNG_encode_calls":
                "captured in observations.metrics by test_prepare_and_png_encode_once_for_agent_iterations_and_inheritance",
            "live_KV_cache_telemetry": "not asserted by local HTTP tests",
        },
        "checkpoint_anchor_fixture_values": {
            "context_checkpoint": {"end": 1, "summary": "earlier context", "pinned": []},
            "context_usage_anchor": {
                "count": 2, "digest": "a" * 64, "tokens": 123,
            },
            "compatible_empty_destination": "both values retained",
            "nonempty_destination": "both values absent before receiving run",
        },
        "limitation": "Raw Base64 is removed before evidence serialization.",
    }
    (EVIDENCE / "baseline.json").write_text(
        json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    (EVIDENCE / "qualification-session-focused.txt").write_text(
        result.stdout + result.stderr, encoding="utf-8")
    matrix_observation = next(
        item for item in measured
        if item["test"].endswith("test_memory_modes_and_exact_session_media_positions"))
    memory_matrix = {
        "sequences": matrix_observation["metrics"]["memory_matrix"],
        "video_turns_use_distinct_frame_counts": True,
        "persistent_directory_isolated": True,
        "media_representation": "canonical PNG image_url parts",
    }
    (EVIDENCE / "memory-matrix.json").write_text(
        json.dumps(memory_matrix, indent=2) + "\n", encoding="utf-8")
    safety = {
        "tested": [
            "mutated envelope rejected before inference",
            "duplicate JSON key rejected",
            "prior-process HMAC rejected",
            "reduced session limit rejects oversized envelope",
            "persistent write failure leaves prior bytes unchanged",
            "persistent reopen works after source object is removed",
            "persistent file-video reopen works after source file deletion and in a fresh process",
            "compatible empty promotion retains checkpoint and anchor; nonempty destination invalidates them",
            "concurrent independent session writes both commit",
            "inherited media over reduced advertised-image or serialized-request limit is rejected before POST",
            "exact UTF-8 signed envelope boundary accepts size and rejects size minus one",
        ],
        "limits": {"session_bytes": 134217728, "request_bytes": 134217728},
        "provider_cache_measurement": "not attempted; local fixture has no KV-cache telemetry",
    }
    (EVIDENCE / "session-safety.json").write_text(
        json.dumps(safety, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
