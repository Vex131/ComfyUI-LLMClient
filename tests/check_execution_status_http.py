"""Opt-in paced status acceptance against the isolated installed ComfyUI queue."""
import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path

import aiohttp

EVENT = "llmclient-execution"


def graph(base, case="success", agent=False, **options):
    inputs = {
        "model": {"base_url": base + "/acceptance/v1", "model": "acceptance-llm"},
        "system_prompt": "", "prompt": "STATUS_CASE:" + json.dumps({
            "case": case, "id": uuid.uuid4().hex, **options}),
        "reasoning_effort": "default", "image_labels": True, "seed": 7,
        "output_format": "json" if case in ("repair", "finalization") else "text",
        "json_schema": "", "json_enforcement": "native" if case == "finalization" else "local", "json_retries": 1,
        "memory": False, "sessions": "",
    }
    if agent:
        inputs["agent_config"] = {
            "assets_tool": False, "web_tool": False, "inspect_workflow_tool": True,
            "tool_registration": "discovery", "tool_mode": "native", "max_iterations": 6}
    if options.get("capacity"):
        inputs["context_management"] = {"max_context": options["capacity"],
                                        "auto_compaction": False, "include_workflow_context": False}
    result = {"1": {"class_type": "LLMGenerate", "inputs": inputs}}
    for index in range(4):
        result[str(index + 2)] = {"class_type": "LLMTextPreview", "inputs": {"text": ["1", index]}}
    return result


class Client:
    def __init__(self, session, base):
        self.session, self.base = session, base
        self.id = uuid.uuid4().hex
        self.events = []
        self.queue = asyncio.Queue()

    async def __aenter__(self):
        self.ws = await self.session.ws_connect(self.base + "/ws?clientId=" + self.id)
        self.reader = asyncio.create_task(self.read())
        return self

    async def read(self):
        async for message in self.ws:
            if message.type == aiohttp.WSMsgType.TEXT:
                event = json.loads(message.data)
                event["received"] = time.monotonic()
                self.events.append(event)
                await self.queue.put(event)

    async def submit(self, prompt, owner=True):
        body = {"prompt": prompt}
        if owner:
            body["client_id"] = self.id
        async with self.session.post(self.base + "/prompt", json=body) as response:
            result = await response.json()
            assert response.status == 200, result
            return result["prompt_id"]

    async def wait(self, prompt_id, cancel=False):
        interrupted = False
        async with asyncio.timeout(45):
            while True:
                event = await self.queue.get()
                data = event.get("data", {})
                if not isinstance(data, dict) or data.get("prompt_id") != prompt_id:
                    continue
                if cancel and not interrupted and event["type"] == EVENT and data["stage"] == "reasoning":
                    async with self.session.post(self.base + "/interrupt", json={}) as response:
                        assert response.status == 200
                    interrupted = True
                if event["type"] == "executing" and data.get("node") is None:
                    return

    def status(self, prompt_id):
        return [e for e in self.events if e["type"] == EVENT
                and e["data"].get("prompt_id") == prompt_id]

    async def __aexit__(self, *args):
        await self.ws.close()
        await self.reader


async def check(base, artifact):
    report = {"kind": "installed ComfyUI HTTP queue, synthetic paced provider",
              "scenarios": [], "cross_client": False}
    async with aiohttp.ClientSession() as session:
        async with Client(session, base) as a, Client(session, base) as b:
            async def run(case, agent=False, cancel=False, **options):
                prompt = graph(base, case, agent, **options)
                pid = await a.submit(prompt)
                await a.wait(pid, cancel)
                events = a.status(pid)
                assert events, (case, "no actual custom events")
                stages = [e["data"]["stage"] for e in events]
                terminal = "cancelled" if cancel else "failed" if case == "failure" else "completed"
                assert stages[-1] == terminal, (case, stages)
                sequences = [e["data"]["sequence"] for e in events]
                assert sequences == sorted(set(sequences)), sequences
                assert len({e["data"]["execution_id"] for e in events}) == 1
                assert all(e["data"]["node_id"] == "1" for e in events)
                assert not b.status(pid), "custom status leaked to unrelated websocket client"
                encoded = json.dumps([e["data"] for e in events])
                assert "synthetic reasoning" not in encoded and "synthetic answer" not in encoded
                if not cancel and case != "failure":
                    assert "waiting_prompt" in stages and "reasoning" in stages and "response" in stages, stages
                    async with session.get(base + "/acceptance/status-provider") as response:
                        records = await response.json()
                    run_id = json.loads(prompt["1"]["inputs"]["prompt"][12:])["id"]
                    records = [r for r in records if r["id"] == run_id]
                    assert any(
                        e["data"]["stage"] in ("reasoning", "response", "tool_call")
                        and 0 < e["data"]["request_index"] <= len(records)
                        and records[e["data"]["request_index"] - 1]["started"] < e["received"]
                        < records[e["data"]["request_index"] - 1]["finished"] - 0.05
                        for e in events), "no generation event arrived during its active request"
                    if case == "missing_usage":
                        assert events[-1]["data"]["generated_tokens"] > 0
                        assert events[-1]["data"]["token_count_source"] == "estimated"
                        assert events[-1]["data"]["generated_characters"] > 0
                    if case == "repair":
                        assert "validating" in stages, stages
                        assert any(e["data"].get("request_kind") == "repair" for e in events), stages
                        assert len(records) == 2
                    if case == "finalization":
                        assert any(e["data"].get("request_kind") == "finalization" for e in events)
                    if agent:
                        assert "tool" in stages, stages
                        tools = [e["data"] for e in events if e["data"]["stage"] == "tool"]
                        assert any(e["tool_name"] == "inspect_workflow" for e in tools), tools
                        assert all(e["generation_speed"] is None for e in tools)
                        assert max(e["data"]["iteration"] or 0 for e in events) >= 2
                        assert len(records) == (3 if case == "finalization" else 2)
                    if case == "success" and not agent:
                        assert len(records) == 1, "instrumentation added provider requests"
                    if case != "missing_usage":
                        assert events[-1]["data"]["generated_tokens"] == sum(
                            8 if r["chunks"] == 2 else 12 + r["chunks"] * 2 for r in records)
                    measured = [e["data"] for e in events if e["data"].get("context_tokens") is not None]
                    assert measured, "No usable context measurement"
                    assert events[-1]["data"].get("context_tokens") is not None, "Terminal context disappeared"
                    if options.get("capacity"):
                        assert all(e.get("context_capacity") == options["capacity"] for e in measured)
                    if options.get("final_only_usage"):
                        live = [e for e in measured if e["stage"] in ("reasoning", "response")]
                        assert any(e["token_count_source"] == "estimated" and e["generated_tokens"] > 0 for e in live)
                        assert len({e["context_tokens"] for e in live}) > 2, "Context did not update live"
                async with session.get(base + "/history/" + pid) as response:
                    history = (await response.json())[pid]
                if terminal == "completed":
                    outputs = history["outputs"]
                    answer = outputs["2"]["llm_text_preview"][0]["text"]
                    reasoning = outputs["3"]["llm_text_preview"][0]["text"]
                    transcript = outputs["4"]["llm_text_preview"][0]["text"]
                    stats = outputs["5"]["llm_text_preview"][0]["text"]
                    assert json.loads(answer)["answer"].startswith("synthetic answer")
                    assert "synthetic" in reasoning and isinstance(json.loads(transcript)["entry"]["messages"], list)
                    assert "TPS:" in stats and "Steps:" in stats
                report["scenarios"].append({
                    "case": case, "agent": agent, "cancel": cancel, "events": len(events),
                    "stages": stages, "last": events[-1]["data"],
                    "payload_bytes_max": max(len(json.dumps(e["data"]).encode()) for e in events),
                    "snapshots": [e["data"] for e in events]})
                return prompt, pid

            fixed, previous = await run("success")
            repeated = await a.submit(fixed)
            await a.wait(repeated)
            fresh = a.status(repeated)
            assert fresh and fresh[-1]["data"]["stage"] == "completed"
            assert fresh[-1]["data"]["execution_id"] != a.status(previous)[-1]["data"]["execution_id"]
            report["fixed_seed_fresh_session"] = True
            await run("missing_usage")
            await run("repair")
            await run("success", agent=True)
            await run("finalization", agent=True)
            await run("failure")
            await run("success", cancel=True, chunks=100, delay=0.08)
            await run("success", final_only_usage=True, capacity=204800, input_tokens=103521)

            # Deliberately identical node IDs, distinct requesting sockets and
            # queued prompts. This is two actual connections, not a one-client
            # routing assertion.
            pa = await a.submit(graph(base))
            pb = await b.submit(graph(base))
            await asyncio.gather(a.wait(pa), b.wait(pb))
            assert a.status(pa) and b.status(pb)
            assert not a.status(pb) and not b.status(pa)
            report["cross_client"] = True
            report["queued_identical_node_ids"] = True

            headless = await a.submit(graph(base), owner=False)
            async with asyncio.timeout(30):
                while True:
                    async with session.get(base + "/history/" + headless) as response:
                        history = await response.json()
                    if headless in history:
                        assert history[headless]["status"]["status_str"] == "success"
                        break
                    await asyncio.sleep(0.05)
            assert not a.status(headless) and not b.status(headless), "headless status broadcast"
            report["headless"] = True

            session_id = uuid.uuid4().hex + ":" + uuid.uuid4().hex
            compaction_events = []
            for turn in range(6):
                prompt = graph(base, "compaction", chunks=200, delay=0.001, wait=0.01)
                prompt["1"]["inputs"].update(
                    memory=True, sessions=session_id, model_config={"max_output_tokens": 128},
                    context_management={"max_context": 4096, "auto_compaction": True,
                                        "buffer": "50%", "keep_recent_tokens": 256,
                                        "include_workflow_context": False})
                pid = await a.submit(prompt)
                await a.wait(pid)
                snapshots = a.status(pid)
                assert snapshots and snapshots[-1]["data"]["stage"] == "completed", snapshots
                compaction_events.extend(snapshots)
            assert any(e["data"].get("request_kind") == "compaction" for e in compaction_events), (
                "No actual compaction provider request observed")
            report["compaction"] = {
                "turns": 6, "events": len(compaction_events),
                "request_kinds": sorted({e["data"].get("request_kind") or "" for e in compaction_events})}
    artifact.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"passed": len(report["scenarios"]), "cross_client": True,
                      "fixed_seed_fresh_session": True, "headless": True, "artifact": str(artifact)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8198")
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/execution-status-http.json"))
    args = parser.parse_args()
    asyncio.run(check(args.base.rstrip("/"), args.artifact))
