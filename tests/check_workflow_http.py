"""Affected live-queue acceptance against run_workflow_http.py (no model weights)."""
import argparse
import asyncio
import copy
import json
import sys
import uuid
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_workflow_frontend import lora_fixture, fixture


async def check(base, evidence):
    requests = []
    queued = []
    async with aiohttp.ClientSession() as session:
        client = uuid.uuid4().hex
        async with session.ws_connect(base + "/ws?clientId=" + client) as ws:
            async def run(prompt, workflow):
                prompt["1"]["inputs"] = {
                    "system_prompt": "", "prompt": "", "output_format": "text", "json_schema": "",
                    "json_enforcement": "auto", "json_retries": 1, "seed": -1,
                    "reasoning_effort": "default", "image_labels": True,
                    "memory": False, "sessions": "", **prompt["1"]["inputs"]}
                async with session.get(base + "/acceptance/requests") as response:
                    before = len(await response.json())
                async with session.post(base + "/prompt", json={
                    "client_id": client, "prompt": prompt,
                    "extra_data": {"extra_pnginfo": {"workflow": workflow}},
                }) as response:
                    result = await response.json()
                    assert response.status == 200, result
                prompt_id = result["prompt_id"]
                async with asyncio.timeout(60):
                    async for message in ws:
                        if message.type != aiohttp.WSMsgType.TEXT:
                            continue
                        event = json.loads(message.data)
                        data = event.get("data", {})
                        if data.get("prompt_id") != prompt_id:
                            continue
                        assert event["type"] != "execution_error", data
                        if event["type"] == "executing" and data.get("node") is None:
                            break
                async with session.get(base + "/history/" + prompt_id) as response:
                    history = (await response.json())[prompt_id]
                    assert history["status"]["status_str"] == "success", history
                async with session.get(base + "/acceptance/requests") as response:
                    calls = (await response.json())[before:]
                assert calls
                requests.extend(calls)
                queued.append(prompt_id)
                return calls

            model = {"base_url": base + "/acceptance/v1", "model": "acceptance-llm"}
            graph = {
                "1": {"class_type": "LLMGenerate", "inputs": {
                    "model": model, "prompt": "Inspect node 5", "agent_config": ["10", 0], "seed": 7}},
                "10": {"class_type": "LLMAgentConfig", "inputs": {
                    "assets_tool": False, "web_tool": False, "inspect_workflow_tool": True,
                    "tool_mode": "native", "max_iterations": 4}},
                "20": {"class_type": "PreviewAny", "inputs": {"source": ["1", 0]}}}
            initial = None
            for mode, status in ((4, "bypassed"), (2, "muted")):
                workflow = fixture({5: mode})
                workflow["nodes"][0]["type"] = "LLMGenerate"
                workflow["nodes"][4]["widgets_values"] = {"steps": 22, "prompt": "PRIVATE"}
                calls = await run(graph, workflow)
                view = json.loads(next(m["content"] for m in calls[-1]["messages"] if m["role"] == "tool"))
                record = view["nodes"][0]
                assert (record["source"], record["branch_status"], record["will_execute"]) == (
                    "configured", status, False)
                assert record["settings"]["steps"] == 22
                assert "PRIVATE" not in json.dumps(calls)
                if initial is not None:
                    assert calls[0]["messages"] == initial["messages"]
                    assert calls[0]["tools"] == initial["tools"]
                initial = calls[0]

            graph["1"]["inputs"]["prompt"] = "task"
            graph["10"]["inputs"]["inspect_workflow_tool"] = False
            graph["12"] = {"class_type": "LLMContextManagement", "inputs": {
                "max_context": -1, "auto_compaction": False, "buffer": "15%",
                "keep_recent_tokens": 2048, "include_workflow_context": True}}
            graph["1"]["inputs"]["context_management"] = ["12", 0]
            for modes in ((0,), (4,), (2,), (0, 4, 2)):
                current = copy.deepcopy(graph)
                if modes[0] == 0:
                    current.update({
                        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": ["1", 0]}},
                        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "base.safetensors"}},
                        "7": {"class_type": "LoraLoaderModelOnly", "inputs": {
                            "model": ["4", 0], "lora_name": "shared.safetensors", "strength_model": 0.8}},
                        "5": {"class_type": "KSampler", "inputs": {
                            "positive": ["2", 0], "model": ["7", 0]}}})
                workflow = lora_fixture(modes)
                workflow["nodes"][0]["type"] = "LLMGenerate"
                first = None
                for equivalent in (False, True):
                    if equivalent:
                        workflow["nodes"].reverse()
                        workflow["links"].reverse()
                        next(n for n in workflow["nodes"] if n["id"] == 5)["widgets_values"] = {"seed": 987654321}
                    calls = await run(current, workflow)
                    messages = calls[0]["messages"]
                    assert [m["role"] for m in messages] == ["system", "user"]
                    assert messages[-1]["content"] == "task"
                    text = messages[0]["content"].split("<workflow_context>\n")[1].split("\n</workflow_context>")[0]
                    assert len(text) + len("<workflow_context>\n\n</workflow_context>") <= 5000
                    assert "987654321" not in text
                    records = json.loads(text)["loras"]
                    assert {r["branch_status"] for r in records} == {
                        {0: "active", 4: "bypassed", 2: "muted"}[mode] for mode in modes}
                    assert all(r["source"] == ("execution" if r["branch_status"] == "active" else "configured")
                               for r in records)
                    if first is not None:
                        assert messages == first
                    first = messages

            # A unique persistent session per matrix cell. The second run
            # explicitly retries the previously authorized tool after revocation.
            for strategy in ("dynamic", "static", "discovery"):
                for mode in ("native", "json", "auto"):
                    current = copy.deepcopy(graph)
                    current["1"]["inputs"].update(
                        memory=True, sessions=uuid.uuid4().hex + ":" + uuid.uuid4().hex)
                    current["10"]["inputs"].update(
                        tool_registration=strategy, tool_mode=mode,
                        assets_tool=False, web_tool=True)
                    current["12"]["inputs"]["include_workflow_context"] = False
                    workflow = fixture({5: 4})
                    workflow["nodes"][0]["type"] = "LLMGenerate"
                    workflow["nodes"][4]["widgets_values"] = {"steps": 22, "prompt": "PRIVATE"}
                    runs = []
                    for enabled, direct in ([(True, False), (False, False), (True, True)]
                                            if strategy == "discovery" else
                                            [(True, False), (False, False)]):
                        current["10"]["inputs"]["inspect_workflow_tool"] = enabled
                        current["1"]["inputs"]["prompt"] = "ACCEPT_REG:{}:{}:{}".format(
                            strategy, mode, "direct" if direct else "enabled" if enabled else "disabled")
                        calls = await run(current, workflow)
                        runs.append(calls)
                        messages = calls[-1]["messages"]
                        recent = messages[next(i for i in range(len(messages) - 1, -1, -1)
                                               if str(messages[i].get("content", "")).startswith(
                                                   "ACCEPT_REG:")) + 1:]
                        result = next(
                            m["content"] if m.get("role") == "tool"
                            else m["content"].split(": ", 1)[1]
                            for m in reversed(recent)
                            if m.get("role") == "tool" or
                            (m.get("role") == "user" and str(m.get("content", "")).startswith(
                                "TOOL_RESULT(")))
                        data = json.loads(result)
                        if direct:
                            assert data["status"] == "not_exposed", data
                        elif enabled:
                            record = data["nodes"][0]
                            assert (record["source"], record["branch_status"], record["will_execute"]) == (
                                "configured", "bypassed", False), data
                        else:
                            assert data["status"] == ("not_exposed" if strategy == "dynamic"
                                                      else "disabled"), data
                        assert "PRIVATE" not in json.dumps(calls)
                        assert "_llmclient_tool_policy" not in json.dumps(calls)
                        assert all(sum(m["role"] == "system" for m in call["messages"]) == 1
                                   for call in calls)
                    earlier = runs[0][-1]["messages"][1:]
                    later = runs[1][0]["messages"][1:]
                    assert later[:len(earlier)] == earlier
                    if strategy in ("static", "discovery") and mode != "json":
                        assert runs[0][0]["tools"] == runs[1][0]["tools"]
    if evidence:
        evidence.write_text(json.dumps({"prompt_ids": queued, "requests": requests}, indent=2), encoding="utf-8")
    print(json.dumps({"successful_queues": len(queued), "captured_provider_requests": len(requests)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8190")
    parser.add_argument("--evidence", type=Path)
    options = parser.parse_args()
    if not options.base.startswith("http://127.0.0.1:"):
        parser.error("Only the isolated loopback fixture is supported")
    asyncio.run(check(options.base.rstrip("/"), options.evidence))
