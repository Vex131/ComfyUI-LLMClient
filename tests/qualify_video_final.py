"""Phase 5 consolidated qualification; historical evidence is read-only."""

import argparse
import asyncio
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
HOST = Path(os.environ.get("COMFYUI_ROOT", str(Path.home() / "ComfyUI")))
sys.path.insert(0, str(HOST))
sys.path.insert(0, str(ROOT))
EVIDENCE = ROOT / "docs/development/video-support/evidence/phase-05"


def write(name, value):
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def audit():
    from tests.video_review_sources import fingerprints
    previous = json.loads((EVIDENCE.parent / "phase-04/integrity.json").read_text())
    old = previous["source_inventory_sha256"]
    current = fingerprints(ROOT)
    runtime = ("nodes/", "services/", "core/", "providers/", "web/", "api/")
    changed = sorted(name for name in old.keys() & current.keys() if old[name] != current[name])
    report = {
        "baseline": "accepted Phase 4 exact source/runtime-input inventory",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "added": sorted(current.keys() - old.keys()),
        "removed": sorted(old.keys() - current.keys()),
        "changed": changed,
        "production_runtime_differences": [
            name for name in sorted(old.keys() | current.keys())
            if name.startswith(runtime) and old.get(name) != current.get(name)
        ],
        "initial_worktree": "clean (git status --short observed before Phase 5 edits)",
        "baseline_runtime_sha256": {name: value for name, value in old.items() if name.startswith(runtime)},
    }
    assert not report["production_runtime_differences"], report
    write("audit.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "baseline_runtime_sha256"}, indent=2))


def local():
    from tests import qualify_video_generation as generation
    from tests import qualify_video_sessions as sessions
    generation.EVIDENCE = EVIDENCE
    sessions.EVIDENCE = EVIDENCE
    asyncio.run(generation.qualify())
    assert sessions.main() == 0


def resources():
    cases = ("file-short-720p", "file-90s-720p", "file-300s-720p",
             "file-4k", "high-detail", "file-composed-preroll-720p")
    results = []
    for case in cases:
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "resource_child", "--case", case],
            cwd=ROOT, check=True, text=True, capture_output=True)
        result = json.loads(completed.stdout)
        result["effective_selected_fps"] = result["selected_frames"] / result["duration_seconds"]
        results.append(result)
    write("resources.json", {
        "method": "Established isolated process RSS sampled every 2ms; upstream fixtures allocated before baseline.",
        "limitations": [
            "Observed RSS is not a certified memory bound; native codec allocations are included only if sampled.",
            "Low-detail low-FPS FFV1 long files do not qualify arbitrary movie codecs or high-FPS sources.",
            "Preparation is measured separately from inference. No GPU source in these workloads.",
            "No GPU preparation allocation measured; file decoding and PNG encoding are CPU-side.",
            "Request/session/visual estimates are separately recorded in actual-media.json and baseline.json.",
        ],
        "results": results,
    })
    print(json.dumps({"resource_cases": len(results)}, indent=2))


def resource_child():
    import io
    import tempfile
    from unittest.mock import patch
    from tests import qualify_video_preparation as profiler
    actual = profiler.VideoFromFile
    with tempfile.TemporaryDirectory(prefix="phase05-resource-") as temporary:
        count = 0

        def disk_source(source, *args, **kwargs):
            nonlocal count
            if isinstance(source, io.BytesIO):
                path = Path(temporary) / f"owned-{count}.mkv"
                count += 1
                path.write_bytes(source.getbuffer())
                source = str(path)
            return actual(source, *args, **kwargs)

        with patch.object(profiler, "VideoFromFile", side_effect=disk_source):
            result = profiler.child(sys.argv[sys.argv.index("--case") + 1])
        result["encoded_file_backing"] = "owned on-disk file" if count else "not applicable: tensor"
        print(json.dumps(result))


def examples():
    records = []
    for path in sorted((ROOT / "examples/video").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        # Playwright writes a returned JSON string as a JSON string literal.
        if isinstance(data, str):
            data = json.loads(data)
        data.pop("id", None)
        for node in data["nodes"]:
            if node["type"] == "LLMGenerate":
                node["widgets_values_named"]["sessions"] = ""
                # These are newly authored fixtures, never user workflow state.
                for name in list(node["properties"]):
                    if "owner" in name.lower() or "session" in name.lower():
                        del node["properties"][name]
                node["widgets_values"] = [
                    "" if isinstance(value, str) and len(value) == 65 and value[32] == ":" else value
                    for value in node["widgets_values"]
                ]
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        nodes = {node["id"]: node for node in data["nodes"]}
        for link_id, origin, origin_slot, target, target_slot, kind in data["links"]:
            assert nodes[target]["inputs"][target_slot]["link"] == link_id
            assert link_id in nodes[origin]["outputs"][origin_slot]["links"]
            assert nodes[target]["inputs"][target_slot]["type"] == kind
        records.append({"file": path.name, "nodes": len(nodes), "links": len(data["links"]),
                        "link_integrity": True,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    write("example-validation.json", {"format": "actual installed frontend serialization; sanitized placeholders",
                                    "files": records, "browser_import": "recorded separately"})


def browser_assets():
    from tests.video_generation_fixtures import clip, picture
    directory = HOST / "input"
    video_path = directory / "llm-phase05-owned.mkv"
    reference_path = directory / "llm-phase05-owned-reference.png"
    if video_path.exists() or reference_path.exists():
        raise ValueError("Refusing to overwrite existing host assets.")
    clip(video_path)
    picture(1).save(reference_path, format="PNG")
    write("browser-assets.json", {"owned_files": {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (video_path, reference_path)}})


def integration_profile():
    from unittest.mock import patch
    from fractions import Fraction
    import numpy as np
    import torch
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from comfy_api.latest._input_impl.video_types import VideoFromComponents
    from comfy_api.latest._util import VideoComponents
    from core import context
    from providers import client
    from services import images, video
    from tests.benchmark_video_sessions import sampled_rss
    from tests.test_timeouts import load_nodes

    async def measure():
        captured, prepared = [], []

        async def handler(request):
            raw = await request.read()
            captured.append((json.loads(raw), len(raw)))
            return web.Response(
                text='data: {"choices":[{"delta":{"content":"profile"}}]}\n\ndata: [DONE]\n\n',
                content_type="text/event-stream")

        app = web.Application(client_max_size=images.MAX_REQUEST_BYTES)
        app.router.add_post("/v1/chat/completions", handler)
        frame = torch.rand((1, 720, 1280, 3), generator=torch.Generator().manual_seed(5))
        source = VideoFromComponents(VideoComponents(images=frame.expand(8, -1, -1, -1),
                                                     frame_rate=Fraction(2)))
        references = np.full((2, 240, 320, 3), .25, dtype=np.float32)
        actual = video.prepare_video

        def observe(*args, **kwargs):
            result = actual(*args, **kwargs)
            prepared.append(result)
            return result

        records = []
        async with TestServer(app) as server:
            model = {"base_url": str(server.make_url("/v1")), "model": "synthetic-profile"}
            node = load_nodes()["generate"].LLMGenerate
            parent = None
            for inherited in (False, True):
                captured.clear()
                prepared.clear()
                options = {"session": parent[2]} if inherited else {"video": source, "image": references}
                with sampled_rss() as rss, patch.object(client, "resolve_key", return_value=""), \
                        patch.object(video, "prepare_video", side_effect=observe), \
                        patch.object(images, "encode_batch", side_effect=AssertionError("historical encode")) if inherited else nullcontext():
                    result = await node.execute(model, prompt="Profile only", live_stats=False, **options)
                payload, request_bytes = captured[-1]
                p = prepared[0] if prepared else None
                records.append({
                    "case": "inherited-video-session" if inherited else "two-references-and-tensor-video",
                    "source_dimensions": [1280, 720], "source_duration_seconds": 4,
                    "requested_fps": 2, "selected_frames": p.frame_count if p else 0,
                    "historical_video_frames": 7 if inherited else 0,
                    "decoded_or_scanned_frames": p.decoded_frames if p else 0,
                    "effective_fps": p.effective_fps if p else None,
                    "metadata_seconds": p.metadata_seconds if p else 0,
                    "preparation_seconds": p.preparation_seconds if p else 0,
                    "png_bytes": p.encoded_bytes if p else 0,
                    "base64_bytes": p.base64_bytes if p else 0,
                    "complete_request_bytes": request_bytes,
                    "signed_session_bytes": len(result[2].encode()),
                    "max_retained_raw_frames": p.max_retained_raw_frames if p else 0,
                    "max_retained_raw_bytes": p.max_retained_raw_bytes if p else 0,
                    "sampled_rss": rss, "additional_gpu_bytes": None,
                    "estimated_visual_tokens": sum(context.image_tokens(part["image_url"])
                        for message in payload["messages"] if isinstance(message.get("content"), list)
                        for part in message["content"] if part.get("type") == "image_url"),
                    "provider_usage": "unavailable: local synthetic responder, not inference",
                })
                if not inherited:
                    parent = result
        write("integration-resources.json", {
            "method": "Same 2ms RSS sampler; sources allocated before baseline; real Generate/local HTTP",
            "limitations": "Sampled RSS not certified bounds; GPU allocation not measured. Inherited run forbids image encoding.",
            "results": records})
    asyncio.run(measure())


def browser_remove_video():
    record = json.loads((EVIDENCE / "browser-assets.json").read_text())
    name = "llm-phase05-owned.mkv"
    path = HOST / "input" / name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record["owned_files"][name]:
        raise ValueError("Owned video changed or missing; refusing removal.")
    path.unlink()
    write("browser-source-removal.json", {"owned_synthetic_video_removed": True,
                                         "hash_matched_owned_manifest": True})


def host_contract():
    from tests import qualify_video_host_config as qualifier
    qualifier.EVIDENCE = EVIDENCE
    qualifier.main()


def cleanup():
    record = json.loads((EVIDENCE / "browser-assets.json").read_text())
    removed = []
    for name, digest in record["owned_files"].items():
        path = HOST / "input" / name
        if not path.exists():
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Owned asset changed; refusing cleanup.")
        path.unlink()
        removed.append(name)
    write("cleanup.json", {"hash_checked_assets_removed": removed,
                          "no_services_started_or_stopped": True,
                          "browser": "Owned isolated tab closed; original tab retained.",
                          "sessions": "Fresh-process sessions used TemporaryDirectory; installed owned identity deleted using normal API (tombstone policy retained)."})


def browser_identity_audit():
    import aiohttp

    async def inspect():
        result = []
        async with aiohttp.ClientSession() as session:
            for prompt in ("2537ecf9-9ae8-409a-9005-0c4da6ad2e6d", "d49c8cd5-d61c-4cf8-8ead-073fbadb384f"):
                async with session.get("http://127.0.0.1:8189/history/" + prompt) as response:
                    history = (await response.json())[prompt]
                result.append([{
                    "node": name, "memory": node["inputs"].get("memory"),
                    "selection_present": bool(node["inputs"].get("sessions")),
                    "selection_sha256": hashlib.sha256(node["inputs"].get("sessions", "").encode()).hexdigest(),
                    "inherited": "session" in node["inputs"],
                    "has_video": "video" in node["inputs"],
                } for name, node in history["prompt"][2].items() if node["class_type"] == "LLMGenerate"])
        write("browser-identity-audit.json", {"original_and_reopen": result})
        print(json.dumps(result, indent=2))
    asyncio.run(inspect())


def validate_owned_cleanup_graph(graph, prompt_prefix, expected_sha256):
    """Unconditional ownership validation, including optimized Python."""
    allowed = {
        "LLMProvider", "LoadVideo", "LoadImage", "GetVideoComponents", "CreateVideo",
        "LLMGenerate", "LLMTextPreview", "LLMModelConfig", "LLMAgentConfig",
    }
    if not isinstance(graph, dict) or any(
        not isinstance(node, dict) or node.get("class_type") not in allowed
        for node in graph.values()
    ):
        raise ValueError("Not the owned qualification graph.")
    node = graph.get("3", {})
    options = node.get("inputs", {})
    if not isinstance(options, dict):
        raise ValueError("Not the owned qualification graph.")
    prompt = options.get("prompt")
    selected = options.get("sessions")
    if (node.get("class_type") != "LLMGenerate" or not options.get("memory")
            or not isinstance(prompt, str) or not prompt.startswith(prompt_prefix)
            or not isinstance(selected, str) or not selected
            or hashlib.sha256(selected.encode()).hexdigest() != expected_sha256):
        raise ValueError("Qualification identity differs from audited ownership; refusing deletion.")
    return selected


def cleanup_installed_identity():
    """Remove only the exact owned identities in our two submitted API graphs."""
    import aiohttp

    async def remove():
        original_prompt = "2537ecf9-9ae8-409a-9005-0c4da6ad2e6d"
        wrong_reopen = "d49c8cd5-d61c-4cf8-8ead-073fbadb384f"
        identifiers = set()
        async with aiohttp.ClientSession() as session:
            audited = {
                original_prompt: (
                    "Compare the reference with the sampled video.",
                    "44898aa9c52fa48fca075ff8ff64c0968c09f955908c09e2ee593531747a21c6",
                ),
                wrong_reopen: (
                    "What were the first and last colored shapes",
                    "f101368de5a15663afc5177bbee163492501bb2c651e2cb74d03571255b3d57c",
                ),
            }
            for prompt_id, (prefix, expected) in audited.items():
                async with session.get("http://127.0.0.1:8189/history/" + prompt_id) as response:
                    history = (await response.json())[prompt_id]
                graph = history["prompt"][2]
                selected = validate_owned_cleanup_graph(graph, prefix, expected)
                identifiers.add(selected)
            results = []
            for identifier in identifiers:
                async with session.post("http://127.0.0.1:8189/llmclient/sessions/delete", json={
                    "kind": "generate", "session": identifier, "target": identifier,
                }) as response:
                    if response.status not in (200, 404):
                        raise RuntimeError("Owned identity cleanup failed.")
                    results.append({"identity_sha256": hashlib.sha256(identifier.encode()).hexdigest(),
                                    "http_status": response.status})
        write("installed-identity-cleanup.json", {
            "scope": "Exact memory-enabled review node selections from owned original/reopen prompt histories only",
            "results": results, "tombstone_policy_retained": True,
            "limitation": "Frontend local selector had changed on reload; original submitted identity explicitly cleaned separately.",
        })
    asyncio.run(remove())


def failures():
    command = [sys.executable, "-m", "unittest",
               "tests.test_video_final_failures", "tests.test_video_preparation",
               "tests.test_video_generation", "tests.test_timeouts",
               "tests.test_video_session_continuity", "-v"]
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True,
                            encoding="utf-8", errors="replace")
    (EVIDENCE / "failure-regressions.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
    write("failures.json", {
        "command": "host-python -m unittest tests.test_video_final_failures tests.test_video_preparation tests.test_video_generation tests.test_timeouts tests.test_video_session_continuity -v",
        "exit_code": result.returncode,
        "observational_log": "failure-regressions.txt",
        "new_full_path_tests": [
            "unsupported VIDEO implementation; invalid config; actual corrupt source bytes: zero provider POST",
            "unusable duration injected at inspection boundary; HDR tensor: zero provider POST",
            "fixed-FPS allowance rejection: zero provider POST",
            "persistent preparation failure preserves file absence/bytes",
        ],
        "existing_reused_tests": {
            "native_capability": "test_video_generation.test_file_frame_pixels_and_predecode_rejections; test_video_session_continuity.test_projected_history_vision_policy_direct_and_agent",
            "byte_frame_budgets": "test_video_generation.test_fixed_fps_limit_and_known_content_byte_budget",
            "context_recovery": "test_video_generation.test_overflow_compaction_reuses_current_frames; test_agent_overflow_retains_media_after_recovery",
            "session_atomicity": "test_video_generation.test_oversized_video_session_does_not_change_persistent_file",
            "timeout": "test_timeouts.test_streaming_total_timeout_for_chat_and_agent (existing text transport contract; not a fresh live timeout)",
            "cancel": "test_video_generation.test_cancellation_during_preparation; test_video_preparation cleanup/lifetime tests",
        },
        "installed": [
            "browser-failure.json: native rejection, no output",
            "browser-preparation-cancellation.json: interrupted at video/request0, no output",
            "browser-cancellation.json: interrupted at response/request1, no output",
        ],
        "limits": "Reduced/injected safety limits in existing boundary tests are test-only; actual scan ceilings exercised separately by test_video_final_boundaries.",
        "limitations": [
            "Duration test injects an empty inspected chunk sequence, not a malformed-container metadata certification.",
            "Timeout is existing synthetic transport regression, not intentionally timing out the live provider.",
            "No native API call, live corrupted-media submission or unrelated service interruption.",
            "Terminal reporter and OFF semantics use existing regression suite plus owned browser observations, not new per-failure browser screenshots.",
        ],
    })
    print(json.dumps({"failure_suite_exit_code": result.returncode}))
    if result.returncode:
        raise SystemExit(result.returncode)


def summarize():
    from tests.qualify_session_continuity import assess_reuse
    live = json.loads((EVIDENCE / "live-results.json").read_text())
    cases = {item["name"]: item for item in live["cases"]}
    parent = cases["default-and-persistent-parent"]
    child = cases["direct-inherited-follow-up"]
    pm = parent["requests"][0]["messages"]
    cm = child["requests"][0]["messages"]
    assert cm[:len(pm)] == pm
    assert not child["preparations"] and not cases["persistent-reopen"]["preparations"]
    e = parent["requests"][0]["usage"]["input_tokens"]
    usage = child["requests"][0]["usage"]
    state, reason = child["cache_status"]
    cache = assess_reuse(e, usage["input_tokens"], usage["cached_input_tokens"],
                        usage["new_input_tokens"], status=state, reason=reason)
    agent = cases["agent"]
    assert len(agent["requests"]) >= 2 and len(agent["preparations"]) == 1
    failed = cases["structured-explicit-json"]
    media = lambda request: [part["png_sha256"] for message in request["messages"]
                             if isinstance(message.get("content"), list)
                             for part in message["content"] if part.get("type") == "image_url"]
    assert len(failed["requests"]) == 2
    assert media(failed["requests"][0]) == media(failed["requests"][1])
    structured = json.loads(cases["structured-native-json"]["answer"])
    assert structured["limitations"] and structured["observations"]
    write("live-summary.json", {
        "recorded_cases": len(cases),
        "completed_successfully": sum("answer" in item for item in cases.values()),
        "default_parent": "acknowledgment only; not scored as visual understanding",
        "direct_followup": "Correct red circle and green triangle; content not in prompt or acknowledgment",
        "persistent_reopen": "Correct blue square after original owned source deletion",
        "exact_parent_request_prefix": True, "inherited_preparations": 0,
        "historical_image_encodes": 0,
        "cache": {"eligible_parent_input": e, **usage, "eligible_prefix_assessment": cache},
        "agent_requests": len(agent["requests"]), "agent_preparations": 1,
        "agent_semantics": "Correct ordered shapes; ungrounded black-border detail not accepted as source ground truth.",
        "longer_semantics": "All three scenes, end 89s, explicit inability to infer between samples",
        "reference_semantics": "Correct subject and observed times; incorrect assertion about unobserved interval retained, not accepted",
        "structured_native_json": "Schema validation succeeded; chronological observed shapes/times and sampling limitations",
        "structured_local_failure": "Model returned Markdown-fenced JSON (visible in repair request); strict validator correctly rejected. No session output.",
        "repair_media_identity_equal": True,
        "initial_runner_failure": "First local-JSON attempt stopped runner; four earlier results preserved. Failed-attempt request capture unavailable.",
        "runtime_corrections": "none; model noncompliance is not fixed by weakening JSON validation",
    })
    for path in sorted(EVIDENCE.glob("*.json")):
        json.loads(path.read_text(encoding="utf-8"))
    for row in json.loads((EVIDENCE / "resources.json").read_text())["results"]:
        print(json.dumps({key: row[key] for key in (
            "case", "duration_seconds", "selected_frames", "decoded_frames",
            "seconds", "metadata_seconds", "max_retained_raw_bytes",
            "peak_additional_rss", "png_bytes", "base64_bytes")}))
    print(json.dumps(cache))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "local", "resources", "resource_child", "examples", "browser_assets",
                                         "integration_profile", "browser_remove_video", "host_contract", "cleanup",
                                         "browser_identity_audit", "cleanup_installed_identity", "failures", "summarize"))
    parser.add_argument("--case")
    globals()[parser.parse_args().action]()
