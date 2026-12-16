"""Opt-in Phase 3 installed-host/live qualification using owned synthetic assets.

Never changes inference settings or clears caches. Permanent output contains
hashes and bounded measurements, not signed sessions, Base64 or credentials.
"""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
HOST_ROOT = Path(os.environ.get("COMFYUI_ROOT", str(Path.home() / "ComfyUI")))
sys.path.insert(0, str(HOST_ROOT))
sys.path.insert(0, str(ROOT))

import aiohttp
from comfy_api.latest._input_impl.video_types import VideoFromFile
from providers import client
from core.stats import RunStats
from services.video import prepare_video
from services.video_content import content
from services.video_config import DEFAULT_SETTINGS
from tests.qualify_session_continuity import (
    assess_reuse, host_run, inputs, measurement, preview, previews, safe_runtime_metadata,
)
from tests.qualify_video_generation import sanitized_part
from tests.video_generation_fixtures import clip
from unittest.mock import patch
from core import execution_events, memory, session_transport
from core.agent import engine
from tests.test_timeouts import load_nodes
from tests.test_video_preparation import tensor_video
import tempfile
import copy

EVIDENCE = ROOT / "docs/development/video-support/evidence/phase-03"
SYSTEM = "Use the supplied visual evidence. Follow the latest request concisely."
ACK = "Look at this sequence. Reply only ready; do not describe its visual contents."
FOLLOWUP = "What are the first and last colored shapes in the earlier sequence?"
MODEL = "qwen4-35b-a3b-ud-q6_k_xl"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def media(messages):
    return [[sanitized_part(p) for p in m["content"]]
            for m in messages if m.get("role") == "user"
            and isinstance(m.get("content"), list)]


def reuse(eligible, state):
    return assess_reuse(eligible, state.get("measured_input_tokens"),
                        state.get("cached_input_tokens"), state.get("new_input_tokens"),
                        status=state.get("cache_status"), reason=state.get("cache_reason"))


def state_record(state):
    keys = ("request_index", "cache_status", "cache_reason", "measured_input_tokens",
            "cached_input_tokens", "new_input_tokens", "prompt_processing_ms",
            "time_to_first_token_ms")
    return {key: state.get(key) for key in keys}


def request_observer(actual, records, kind):
    """Observe a completed Direct or Agent call without replacing its result."""
    async def observe(session, base_url, key, payload, on_chunk=None, *args, **kwargs):
        before = {"path": kind,
                  "payload_sha256": sha(json.dumps(payload, sort_keys=True).encode()),
                  "messages_sha256": sha(json.dumps(payload["messages"], sort_keys=True).encode()),
                  "messages": [{"role": m.get("role"), "content": [
                      sanitized_part(p) for p in m["content"]] if isinstance(m.get("content"), list)
                      else m.get("content"),
                      **({"tool_calls_sha256": sha(json.dumps(m["tool_calls"], sort_keys=True).encode())}
                         if "tool_calls" in m else {})} for m in payload["messages"]],
                  "tools_sha256": sha(json.dumps(payload.get("tools"), sort_keys=True).encode()),
                  "format_sha256": sha(json.dumps(payload.get("response_format"), sort_keys=True).encode())}
        response = await actual(session, base_url, key, payload, on_chunk, *args, **kwargs)
        stats = kwargs.get("stats")
        before["usage"] = measurement(stats.requests[-1]) if stats and stats.requests else None
        records.append(before)
        return response
    return observe


async def qualify(host="http://127.0.0.1:8189"):
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    cache = json.loads((HOST_ROOT / "user/llmclient/providers.json").read_text(encoding="utf-8"))
    candidates = [(base, entry) for base, entry in cache.items()
                  if entry.get("profile") == "strata"
                  and any(m.get("id") == MODEL for m in entry.get("models", []))]
    if len(candidates) != 1:
        raise RuntimeError("A unique previously configured Strata vision model is required.")
    provider, _ = candidates[0]
    key = client.resolve_key(provider)
    report = {"kind": "controlled native and installed-host sampled-video continuity",
              "model": MODEL, "provider": "Strata", "cases": [], "native": [],
              "limitations": [
                  "Provider cache residency is best effort, not guaranteed.",
                  "Parent measured input is the conservative eligible prefix; no visual estimates used.",
                  "Per-request event usage is retained separately from Agent structural classification.",
                  "Preparation counts in host evidence use video-stage entries; exact function spies are local qualification.",
              ]}
    owned_assets, owned_sessions = [], set()
    run_id = uuid.uuid4().hex
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as session:
        async def get(path):
            async with session.get(host + path) as response:
                response.raise_for_status()
                return await response.json()

        queue = await get("/queue")
        if queue.get("queue_running") or queue.get("queue_pending"):
            raise RuntimeError("Host is busy; refusing to queue.")
        schema = (await get("/object_info/LLMGenerate"))["LLMGenerate"]
        assert "video" in schema["input"]["optional"]
        assert schema["output_name"] == ["output", "reasoning", "session", "stats"]
        system = (await get("/system_stats"))["system"]
        report["host"] = {k: system.get(k) for k in
                          ("comfyui_version", "python_version", "pytorch_version")}
        discovered = await client.probe(session, provider, key)
        if not discovered.get("ok") or discovered.get("profile") != "strata":
            raise RuntimeError("The configured provider is not a currently verified Strata runtime.")
        ids = [m.get("id") for m in discovered.get("models", [])]
        if MODEL not in ids:
            raise RuntimeError("The accepted model is not currently advertised.")
        health = await client._get_json(session, client.origin_root(provider) + "/health", client._headers(key))
        report["runtime"] = safe_runtime_metadata(health)
        report["model_currently_advertised"] = True

        def node(prompt, **overrides):
            defaults = {"system_prompt": SYSTEM,
                        "model_config": {"max_output_tokens": 256, "timeout_seconds": 600}}
            options = inputs(provider, MODEL, prompt, **dict(defaults, **overrides))
            owned_sessions.add(options["sessions"])
            return {"class_type": "LLMGenerate", "inputs": options}

        async def run(name, toggles, frames=6, new_at=(), agents=(), replace_at=None):
            nonce = uuid.uuid4().hex
            graph = {
                "v": {"class_type": "LoadVideo", "inputs": {"file": asset_names[frames]}},
                "cfg": {"class_type": "LLMVideoConfig", "inputs": dict(DEFAULT_SETTINGS.as_dict(), sampling="uniform_count", target_frames=frames)},
                "mc": {"class_type": "LLMModelConfig", "inputs": {
                    "temperature": -1.0, "top_p": -1.0, "top_k": -1,
                    "max_output_tokens": 256, "timeout_seconds": 600, "video_config": ["cfg", 0]}},
            }
            for index, enabled in enumerate(toggles, 1):
                prompt = ("Qualification " + nonce + "\n" + ACK if index == 1 else FOLLOWUP)
                if index in new_at:
                    prompt = "Look at this second sequence. Reply only ready."
                if index == len(toggles) and new_at and index not in new_at:
                    prompt = "Compare the first and last colored shapes in both sequences."
                graph[str(index)] = node(prompt, memory=enabled, system_prompt=SYSTEM if index == 1 else "")
                opts = graph[str(index)]["inputs"]
                opts["model_config"] = ["mc", 0]
                if index > 1:
                    opts["session"] = [str(index - 1), 2]
                if index == 1:
                    opts["video"] = ["v", 0]
                elif index in new_at:
                    graph["v2"] = {"class_type": "LoadVideo", "inputs": {"file": asset_names["reverse"]}}
                    opts["video"] = ["v2", 0]
                if index in agents:
                    opts["agent_config"] = {"assets_tool": False, "web_tool": False,
                                            "inspect_workflow_tool": True, "tool_mode": "native",
                                            "tool_registration": "dynamic", "max_iterations": 3}
                    opts["prompt"] = ("Use inspect_workflow once, then " +
                                      (ACK if index == 1 else FOLLOWUP))
                    if index == 1:
                        opts["prompt"] = "Qualification " + nonce + "\n" + opts["prompt"]
                if replace_at == index:
                    opts["system_prompt"] = SYSTEM + " Answer in one sentence."
                previews(graph, str(index), str(index * 10))
            # Validate every submitted class and link before queueing. No production graph.
            allowed = {"LoadVideo", "LLMGenerate", "LLMModelConfig", "LLMVideoConfig", "LLMTextPreview"}
            assert all(n["class_type"] in allowed for n in graph.values())
            queue = await get("/queue")
            if queue.get("queue_running") or queue.get("queue_pending"):
                raise RuntimeError("Host became busy.")
            history, events, elapsed = await host_run(session, host, graph)
            entries = [json.loads(preview(history, str(i * 10), 2))["entry"]
                       for i in range(1, len(toggles) + 1)]
            original = media(entries[0]["messages"])
            assert all(media(entry["messages"])[:len(original)] == original for entry in entries)
            terminal = {e["node_id"]: e for e in events if e["stage"] == "completed"}
            persisted = None
            persistent_identity = None
            if any(toggles):
                first = toggles.index(True) + 1
                persistent_identity = graph[str(first)]["inputs"]["sessions"]
                owner, sid = persistent_identity.split(":")
                path = HOST_ROOT / "user/llmclient/sessions/generate" / owner / (sid + ".json")
                saved = json.loads(path.read_text(encoding="utf-8"))
                expected = []
                for i, enabled in enumerate(toggles):
                    if enabled or i < first:
                        start = len(entries[i - 1]["messages"]) if i else 0
                        expected.extend(entries[i]["messages"][start:])
                assert saved["messages"] == expected
                persisted = {"bytes": path.stat().st_size,
                             "messages_sha256": sha(json.dumps(saved["messages"], sort_keys=True).encode()),
                             "media": media(saved["messages"]), "ordered_messages_match": True}
            rows = []
            for i in range(1, len(toggles) + 1):
                state = terminal[str(i)]
                eligible = terminal[str(i - 1)].get("measured_input_tokens") if i > 1 else None
                measured = state_record(state)
                measured.update({
                    "turn": i, "memory": toggles[i - 1],
                    "historical_frames": (sum(p["type"] == "image_url" for turn in media(entries[i - 2]["messages"]) for p in turn) if i > 1 else 0),
                    "new_frames": (frames if i == 1 or i in new_at else 0),
                    "preparation_stage_entries": sum(e["node_id"] == str(i) and e["stage"] == "video" for e in events),
                    "historical_media_equal": True, "descriptor_present": "live_continuation" in entries[i - 1],
                    "checkpoint_present": "context_checkpoint" in entries[i - 1],
                    "usage_anchor_present": "context_usage_anchor" in entries[i - 1],
                    "session_bytes": len(preview(history, str(i * 10), 2).encode()),
                    "eligible_inherited_prefix_tokens": eligible,
                    "reuse": reuse(eligible, state),
                    "answer": preview(history, str(i * 10), 0),
                })
                total, cached = state.get("measured_input_tokens"), state.get("cached_input_tokens")
                measured["overall_request_cache_percent"] = 100 * cached / total if total and cached is not None else None
                rows.append(measured)
            # Bounded final measurements for each actual request index, not aggregate cache claims.
            per_request = {}
            for event in events:
                if event.get("measured_input_tokens") is not None:
                    per_request[(event["node_id"], event.get("request_index"))] = state_record(event)
            row = {"name": name, "memory": toggles, "elapsed_seconds": elapsed, "turns": rows,
                   "canonical_media": media(entries[-1]["messages"]), "persistent": persisted,
                   "requests": [{"node": key[0], **value} for key, value in per_request.items()],
                   "submitted_classes": sorted({n["class_type"] for n in graph.values()})}
            report["cases"].append(row)
            write()
            print(json.dumps({"case": name, "turns": [{k: v for k, v in r.items() if k not in ("answer",)} for r in rows]}))
            return row

        def write():
            (EVIDENCE / "live-continuity.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        asset_names = {}
        try:
            for count in (6, 24):
                name = "llm-phase03-" + run_id + "-" + str(count) + ".mkv"
                path = HOST_ROOT / "input" / name
                clip(path, duration=6 if count == 6 else 24, fps=2)
                owned_assets.append((path, sha(path.read_bytes())))
                asset_names[count] = name
            # Reversed distinct sequence, generated entirely from owned synthetic content.
            from tests.video_generation_fixtures import picture
            from unittest.mock import patch
            name = "llm-phase03-" + run_id + "-reverse.mkv"
            path = HOST_ROOT / "input" / name
            with patch("tests.video_generation_fixtures.picture", side_effect=lambda i: picture(2 - i)):
                clip(path)
            owned_assets.append((path, sha(path.read_bytes())))
            asset_names["reverse"] = name
            for count in (6, 24):
                prepared = prepare_video(VideoFromFile(str(HOST_ROOT / "input" / asset_names[count])),
                                         dict(DEFAULT_SETTINGS.as_dict(), sampling="uniform_count", target_frames=count))
                # Native baseline nonce appears before all reusable media, equal length to chain nonce.
                parts, _ = content("Qualification " + uuid.uuid4().hex + "\n" + ACK, [], prepared)
                messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": parts}]
                native = []
                for turn in range(2):
                    stats = RunStats()
                    answer, reasoning = await client.chat_stream(
                        session, provider, key, client.build_chat_payload(
                            MODEL, messages, {"max_output_tokens": 256, "reasoning_effort": "none"}, 7),
                        lambda _: None, stats=stats)
                    native.append({**measurement(stats.requests[-1]), "answer": answer})
                    if turn == 0:
                        assistant = {"role": "assistant", "content": answer}
                        if reasoning:
                            assistant["reasoning_content"] = reasoning
                        messages = messages + [assistant, {"role": "user", "content": FOLLOWUP}]
                child = native[1]
                native_reuse = assess_reuse(native[0]["input_tokens"], child["input_tokens"],
                                           child["cached_input_tokens"], child["new_input_tokens"],
                                           status="partial" if child["new_input_tokens"] else "reused",
                                           reason="provider_reported_current_request_cache_tokens")
                report["native"].append({"frames": count, "turns": native, "reuse": native_reuse})
                write()
                await run("direct-short" if count == 6 else "direct-larger", [False, False], frames=count)
            await run("new-video-chain", [False, False, False], new_at=(2,))
            await run("persistent-on-on", [True, True])
            await run("temporary-promotion", [False, True])
            await run("mixed-on-off-on", [True, False, True], new_at=(2,))
            await run("direct-agent", [False, False], agents=(2,))
            await run("agent-direct", [False, False], agents=(1,))
            await run("agent-agent", [False, False], agents=(1, 2))
            await run("intentional-incompatibility", [False, False], replace_at=2)
        finally:
            # Delete only exact owned fixture bytes and random session identities.
            for path, digest in owned_assets:
                if path.exists() and sha(path.read_bytes()) == digest:
                    path.unlink()
            removed = 0
            for identity in owned_sessions:
                owner, sid = identity.split(":")
                directory = HOST_ROOT / "user/llmclient/sessions/generate" / owner
                for suffix in (".json", ".json.lock"):
                    path = directory / (sid + suffix)
                    if path.is_file():
                        path.unlink()
                        removed += 1
                if directory.exists() and not any(directory.iterdir()):
                    directory.rmdir()
            report["cleanup"] = {"owned_assets": len(owned_assets), "owned_session_files_removed": removed}
            write()
    return report


async def audit_requests():
    """Supplement installed-host evidence with actual per-request observations.

    Only V3 output construction and host interruption interfaces use the existing
    test loader. Preparation, generation, persistence, HTTP, usage and
    continuation are real. Neither provider results nor context logic is mocked.
    """
    cache = json.loads((HOST_ROOT / "user/llmclient/providers.json").read_text(encoding="utf-8"))
    provider = next(base for base, item in cache.items() if item.get("profile") == "strata"
                    and any(m.get("id") == MODEL for m in item.get("models", [])))
    model = {"base_url": provider, "model": MODEL}
    nodes = load_nodes()
    node_type = nodes["generate"].LLMGenerate
    requests, statuses = [], []
    actual_chat, actual_agent, actual_event = client.chat_stream, engine.chat_turn, execution_events.call
    record = {"kind": "fresh-process production Generate with real Strata; request observer only",
              "model": MODEL, "cases": [],
              "limitations": ["V3 output and host interruption interface use the established test loader.",
                              "This supplements, not replaces, installed-host acceptance.",
                              "Request hashes are evidence identities, not token counts."]}
    def event(name, *args, **kwargs):
        if name == "cache_status":
            statuses.append(list(args))
        return actual_event(name, *args, **kwargs)
    with tempfile.TemporaryDirectory(prefix="phase03-live-audit-") as directory, \
            patch.object(memory, "session_directory", return_value=Path(directory)), \
            patch.object(client, "chat_stream", side_effect=request_observer(actual_chat, requests, "direct")), \
            patch.object(engine, "chat_turn", side_effect=request_observer(actual_agent, requests, "agent")), \
            patch.object(execution_events, "call", side_effect=event):
        async with aiohttp.ClientSession() as session:
            q = await (await session.get("http://127.0.0.1:8189/queue")).json()
            if q.get("queue_running") or q.get("queue_pending"):
                raise RuntimeError("Host is busy; refusing live audit.")
            # Verify provider identity through the existing probe, without cache changes.
            discovered = await client.probe(session, provider, client.resolve_key(provider))
            if not discovered.get("ok") or discovered.get("profile") != "strata":
                raise RuntimeError("Strata runtime unavailable.")
        common = {"model_config": {"max_output_tokens": 256, "timeout_seconds": 600},
                  "system_prompt": SYSTEM, "seed": 7, "reasoning_effort": "none",
                  "live_stats": False}
        from services import video
        for label, agent_a, agent_b, persistent in (
                ("persistent-request-prefix", False, False, True),
                ("direct-agent-requests", False, True, False),
                ("agent-direct-requests", True, False, False),
                ("agent-agent-requests", True, True, False)):
            requests.clear()
            statuses.clear()
            tools = {"assets_tool": False, "web_tool": False, "inspect_workflow_tool": True,
                     "tool_mode": "native", "tool_registration": "dynamic", "max_iterations": 3}
            prompt = "Qualification " + uuid.uuid4().hex + "\n"
            prompt += "Use inspect_workflow once, then " + ACK if agent_a else ACK
            # Real synthetic tensor VIDEO with distinguishable unprompted frame values.
            with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
                first = await node_type.execute(
                    model, prompt=prompt, video=tensor_video(), memory=persistent,
                    agent_config=tools if agent_a else None, **common)
                parent_calls = copy.deepcopy(requests)
                parent = session_transport.unpack(first[2])[0]
                prepare.reset_mock()
                downstream_prompt = ("Use inspect_workflow once, then " if agent_b else "")
                downstream_prompt += "Are the earlier frames getting brighter or darker?"
                second = await node_type.execute(
                    model, prompt=downstream_prompt, session=first[2], memory=persistent,
                    agent_config=tools if agent_b else None, **dict(common, system_prompt=""))
                assert prepare.call_count == 0
            child_calls = requests[len(parent_calls):]
            assert parent_calls and child_calls
            if agent_a:
                assert any(r["path"] == "agent" for r in parent_calls)
            if agent_b:
                assert any(r["path"] == "agent" for r in child_calls)
            child = session_transport.unpack(second[2])[0]
            assert child["messages"][:len(parent["messages"])] == parent["messages"]
            record["cases"].append({
                "name": label, "memory": [persistent, persistent],
                "parent_requests": parent_calls, "child_requests": copy.deepcopy(child_calls),
                "parent_descriptor": "live_continuation" in parent,
                "child_descriptor": "live_continuation" in child,
                "structural_statuses": list(statuses), "historical_media_equal": True,
                "inherited_preparation_calls": 0, "answer": second[0],
            })
            (EVIDENCE / "live-request-audit.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


if __name__ == "__main__":
    asyncio.run(audit_requests() if "--audit-requests" in sys.argv else qualify())
