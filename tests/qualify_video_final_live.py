"""Bounded Phase 5 sampled-only live matrix; no server/config/cache management."""

import asyncio
import copy
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import uuid

from qualify_video_final import EVIDENCE, HOST, write
import aiohttp
import numpy as np
from comfy_api.latest._input_impl.video_types import VideoFromFile
from core import memory, session_transport, execution_events
from core.agent import engine
from providers import client
from services import images, video
from services.video_config import DEFAULT_SETTINGS
from tests.qualify_video_session_live import request_observer
from tests.test_timeouts import load_nodes
from tests.video_generation_fixtures import clip, picture


async def qualify():
    cache = json.loads((HOST / "user/llmclient/providers.json").read_text(encoding="utf-8"))
    candidates = [base for base, entry in cache.items() if entry.get("profile") == "strata"]
    if len(candidates) != 1:
        raise RuntimeError("Require one existing configured Strata endpoint.")
    provider = candidates[0]
    key = client.resolve_key(provider)
    report = {"scope": "sampled frames only; real production pipeline with established V3 test loader",
              "cases": [], "limitations": [
                  "V3 outputs and interruption interface use test loader; browser acceptance is separate.",
                  "No native video, provider configuration, cache operation or model load requested.",
                  "Semantic observations require reviewer assessment, not HTTP success.",
              ]}
    native_json = "--native-json-only" in sys.argv
    remaining = "--remaining" in sys.argv or native_json
    if remaining:
        report = json.loads((EVIDENCE / "live-results.json").read_text(encoding="utf-8"))
    write("live-results.json", report)
    async with aiohttp.ClientSession() as session:
        async with session.get("http://127.0.0.1:8189/queue") as response:
            queue = await response.json()
        if queue.get("queue_running") or queue.get("queue_pending"):
            raise RuntimeError("Host busy; no live inference submitted.")
        health = await client._get_json(session, client.origin_root(provider) + "/health", client._headers(key))
        models = await client._get_json(session, provider.rstrip("/") + "/models", client._headers(key))
        if not isinstance(health, dict) or health.get("service") != "strata":
            report["blocker"] = "Configured Strata health unavailable or identity not confirmed."
            write("live-results.json", report)
            return
        ids = [item.get("id") for item in (models or {}).get("data", [])]
        active = health.get("model")
        # Active identity must be independently observed, not inferred from cache.
        if active not in ids:
            report["blocker"] = "Active model not confirmed in current model listing."
            report["runtime"] = {k: health[k] for k in ("service", "status", "model") if k in health}
            report["advertised_models"] = ids
            write("live-results.json", report)
            return
        report["runtime"] = {k: health[k] for k in ("service", "status", "model", "build_info") if k in health}
        report["advertised_models"] = ids
    node = load_nodes()["generate"].LLMGenerate
    requests, statuses, preparations = [], [], []
    actual_prepare = video.prepare_video
    actual_event = execution_events.call

    def prepare(*args, **kwargs):
        result = actual_prepare(*args, **kwargs)
        preparations.append({
            "selected": result.frame_count, "decoded": result.decoded_frames,
            "timestamps": [frame.timestamp for frame in result.frames],
            "preparation_seconds": result.preparation_seconds,
            "png_bytes": result.encoded_bytes, "base64_bytes": result.base64_bytes,
        })
        return result

    def event(name, *args, **kwargs):
        if name == "cache_status":
            statuses.append(list(args))
        return actual_event(name, *args, **kwargs)

    with tempfile.TemporaryDirectory(prefix="phase05-live-") as temporary, \
            patch.object(memory, "session_directory", return_value=Path(temporary)), \
            patch.object(client, "chat_stream", side_effect=request_observer(client.chat_stream, requests, "direct")), \
            patch.object(engine, "chat_turn", side_effect=request_observer(engine.chat_turn, requests, "agent")), \
            patch.object(video, "prepare_video", side_effect=prepare), \
            patch.object(execution_events, "call", side_effect=event):
        source_path = Path(temporary) / "owned.mkv"
        longer_path = Path(temporary) / "owned-longer.mkv"
        clip(source_path)
        clip(longer_path, duration=90, fps=1)
        common = {"system_prompt": "Use only supplied visual evidence. Be concise and distinguish sampled observations from unobserved intervals.",
                  "reasoning_effort": "none", "seed": 7, "live_stats": False,
                  "model_config": {"max_output_tokens": 512, "timeout_seconds": 180}}
        model = {"base_url": provider, "model": active}

        async def run(name, prompt, **overrides):
            start = len(requests)
            prep = len(preparations)
            try:
                result = await node.execute(model, prompt=prompt, **dict(common, **overrides))
            except ValueError as error:
                report["cases"].append({
                    "name": name, "error_type": type(error).__name__,
                    "error": str(error), "requests": copy.deepcopy(requests[start:]),
                    "preparations": copy.deepcopy(preparations[prep:]),
                    "session_produced": False,
                })
                write("live-results.json", report)
                return None, None
            entry, provenance = session_transport.unpack(result[2])
            calls = copy.deepcopy(requests[start:])
            # The request observer already replaces image bytes with PNG hashes.
            record = {"name": name, "answer": result[0], "stats": result[3],
                      "session_bytes": len(result[2].encode()), "requests": calls,
                      "preparations": copy.deepcopy(preparations[prep:]),
                      "cache_status": statuses[-1] if statuses else None,
                      "persistent": provenance.get("persistent"),
                      "session_media": [[p.get("image_url", {}).get("url") for p in m["content"]
                                         if p.get("type") == "image_url"]
                                        for m in entry["messages"] if isinstance(m.get("content"), list)]}
            # Preserve identity without storing Base64 or signed envelopes.
            import hashlib
            record["session_media"] = [[hashlib.sha256(url.encode()).hexdigest() for url in parts]
                                       for parts in record["session_media"]]
            report["cases"].append(record)
            write("live-results.json", report)
            return result, entry

        if not remaining:
            parent, parent_entry = await run(
                "default-and-persistent-parent",
                "Qualification " + uuid.uuid4().hex + ". Observe the sequence. Reply only ready; do not name its contents.",
                video=VideoFromFile(str(source_path)), memory=True)
            source_path.unlink()
        # Both zero preparation and zero ordinary image encoding are enforced.
        if not remaining:
            with patch.object(images, "encode_batch", side_effect=AssertionError("historical image re-encoded")):
                child, child_entry = await run(
                    "direct-inherited-follow-up",
                    "Name the first and last colored shapes in the earlier sequence.",
                    session=parent[2], memory=True, system_prompt="")
                assert child_entry["messages"][:len(parent_entry["messages"])] == parent_entry["messages"]
                assert not report["cases"][-1]["preparations"]
                # Reopen by authenticated persistent identity, without the source.
                _, provenance = session_transport.unpack(child[2])
                await run("persistent-reopen", "What colored shape was in the middle of the earlier sequence?",
                          memory=True, sessions=provenance["identifier"])
        clip(source_path)
        reference = np.asarray(picture(1), dtype=np.float32)[None] / 255
        if not remaining:
            await run("reference-and-video", "Does the reference subject appear in the sequence, and at which observed times?",
                      video=VideoFromFile(str(source_path)), image=reference)
        schema = {"type": "object", "properties": {
            "summary": {"type": "string"},
            "observations": {"type": "array", "items": {"type": "object", "properties": {
                "timestamp_seconds": {"type": "number"}, "description": {"type": "string"}},
                "required": ["timestamp_seconds", "description"], "additionalProperties": False}},
            "limitations": {"type": "array", "items": {"type": "string"}}},
            "required": ["summary", "observations", "limitations"], "additionalProperties": False}
        await run("structured-native-json" if native_json else "structured-explicit-json", "Return only a JSON object with summary, observations (timestamp_seconds and description), and limitations. Review observed changes only. State that events between unobserved frames cannot be determined.",
                  video=VideoFromFile(str(source_path)), output_format="json",
                  json_schema=json.dumps(schema), json_enforcement="native" if native_json else "local", json_retries=1)
        if native_json:
            print(json.dumps({"native_json_case_recorded": True}))
            return
        await run("agent", "Use inspect_workflow once, then describe the visible sequence in chronological order.",
                  video=VideoFromFile(str(source_path)),
                  agent_config={"assets_tool": False, "web_tool": False, "inspect_workflow_tool": True,
                                "tool_mode": "native", "tool_registration": "dynamic", "max_iterations": 3})
        await run("longer-uniform", "Describe the first, middle and last observed scenes; explain what cannot be inferred between samples.",
                  video=VideoFromFile(str(longer_path)),
                  model_config=dict(common["model_config"], video_config=dict(DEFAULT_SETTINGS.as_dict(), sampling="uniform_count", target_frames=8)))
        report["completed_cases"] = len(report["cases"])
        report["cleanup"] = "All owned source/session files in TemporaryDirectory; removed on exit."
    write("live-results.json", report)
    print(json.dumps({"completed_cases": len(report["cases"]), "model": active}, indent=2))


if __name__ == "__main__":
    asyncio.run(qualify())
