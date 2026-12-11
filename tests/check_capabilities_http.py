"""Opt-in feature acceptance against the isolated run_workflow_http.py host."""

import argparse
import asyncio
import copy
import json
import uuid

import aiohttp

from capability_fixtures import SCHEMA


async def check(base):
    reports = []
    async with aiohttp.ClientSession() as session:
        client_id = uuid.uuid4().hex
        async with session.ws_connect(base + "/ws?clientId=" + client_id) as ws:
            async def run(label, graph):
                graph["2"]["inputs"] = {
                    "system_prompt": "", "prompt": "", "output_format": "text", "json_schema": "",
                    "json_enforcement": "auto", "json_retries": 1, "seed": -1,
                    "reasoning_effort": "default", "image_labels": True,
                    "memory": False, "sessions": "", **graph["2"]["inputs"]}
                async with session.get(base + "/acceptance/requests") as response:
                    before = len(await response.json())
                async with session.post(base + "/prompt", json={"client_id": client_id, "prompt": graph}) as response:
                    result = await response.json()
                    assert response.status == 200, (label, result)
                prompt_id = result["prompt_id"]
                async with asyncio.timeout(60):
                    async for message in ws:
                        if message.type != aiohttp.WSMsgType.TEXT:
                            continue
                        event = json.loads(message.data)
                        data = event.get("data", {})
                        if data.get("prompt_id") != prompt_id:
                            continue
                        assert event["type"] != "execution_error", (label, data)
                        if event["type"] == "executing" and data.get("node") is None:
                            break
                async with session.get(base + "/history/" + prompt_id) as response:
                    history = (await response.json())[prompt_id]
                    assert history["status"]["status_str"] == "success", (label, history)
                async with session.get(base + "/acceptance/requests") as response:
                    requests = (await response.json())[before:]
                assert requests, (label, "unexpected cached request")
                for body in requests:
                    parts = [part for m in body["messages"] if isinstance(m.get("content"), list)
                             for part in m["content"]]
                    assert len([p for p in parts if p["type"] == "image_url"]) == 3, label
                    assert [p["text"] for p in parts if p["type"] == "text"] == [
                        "CAPABILITY_BATCH", "Image 1", "Image 2", "Image 3"], label
                reports.append({"scenario": label, "requests": len(requests), "status": "pass"})
                return requests

            model = {"base_url": base + "/acceptance/v1", "model": "acceptance-llm"}
            chat = {
                "1": {"class_type": "CapabilityImages", "inputs": {"count": 3}},
                "2": {"class_type": "LLMGenerate", "inputs": {
                    "model": model, "prompt": "CAPABILITY_BATCH", "system_prompt": "",
                    "image": ["1", 0], "model_config": {"image_max_size": 10, "vision": "enabled"},
                    "seed": 7,
                    "output_format": "json", "json_schema": SCHEMA, "json_enforcement": "local"}},
                "4": {"class_type": "LLMTypedPatternExtract", "inputs": {
                    "text": "", "text_input": ["2", 0], "mode": "json",
                    "patterns": "positive : STRING =\nsteps : INT =\ncfg : FLOAT =\nenabled : BOOLEAN ="}},
                "20": {"class_type": "CapabilitySink", "inputs": {
                    "text": ["4", 0], "steps": ["4", 1], "cfg": ["4", 2], "enabled": ["4", 3]}}}
            await run("chat_three_images_local_schema", chat)
            native = copy.deepcopy(chat)
            native["2"]["inputs"]["json_enforcement"] = "native"
            calls = await run("chat_three_images_native_schema", native)
            assert calls[-1]["response_format"]["type"] == "json_schema"
            connected = copy.deepcopy(native)
            connected["5"] = {"class_type": "CapabilitySchema", "inputs": {}}
            connected["2"]["inputs"]["json_schema"] = ["5", 0]
            calls = await run("chat_connected_schema", connected)
            assert calls[-1]["response_format"]["json_schema"]["schema"] == json.loads(SCHEMA)
            automatic = copy.deepcopy(chat)
            automatic["2"]["inputs"]["json_enforcement"] = "auto"
            calls = await run("chat_schema_auto", automatic)
            assert "response_format" not in calls[-1]
            legacy = copy.deepcopy(chat)
            legacy["4"] = {"class_type": "LLMPatternExtract", "inputs": {
                "text": "", "text_input": ["2", 0], "mode": "json", "patterns": "positive ="}}
            legacy["20"] = {"class_type": "CapabilityLegacySink", "inputs": {"text": ["4", 0]}}
            await run("chat_legacy_extraction", legacy)
            for enforcement in ("local", "native", "auto"):
                graph = copy.deepcopy(chat)
                graph["2"]["inputs"].update(json_schema="", json_enforcement=enforcement)
                calls = await run("chat_json_free_" + enforcement, graph)
                assert len(calls) == 1
                expected = {"type": "json_object"} if enforcement == "native" else None
                assert calls[0].get("response_format") == expected
                assert "single valid JSON value" in calls[0]["messages"][0]["content"]
            text = copy.deepcopy(chat)
            text["2"]["inputs"].update(output_format="text", json_schema="not a schema",
                                       json_enforcement="native")
            calls = await run("chat_text_ignores_json", text)
            assert len(calls) == 1 and "response_format" not in calls[0]
            assert "single valid JSON" not in str(calls[0]["messages"])
            for strategy in ("dynamic", "static", "discovery"):
                for protocol in ("native", "json", "auto"):
                    graph = copy.deepcopy(chat)
                    graph["2"] = {"class_type": "LLMGenerate", "inputs": {
                        "model": model, "prompt": "CAPABILITY_BATCH", "image": ["1", 0],
                        "seed": 7, "model_config": {"image_max_size": 10, "vision": "enabled"},
                        "agent_config": ["3", 0], "output_format": "json", "json_schema": SCHEMA,
                        "json_enforcement": "native", "json_retries": 0}}
                    graph["3"] = {"class_type": "LLMAgentConfig", "inputs": {
                        "assets_tool": False, "web_tool": False, "inspect_workflow_tool": True,
                        "tool_registration": strategy, "tool_mode": protocol, "max_iterations": 6}}
                    calls = await run("agent_{}_{}_images_tools_schema".format(strategy, protocol), graph)
                    assert len(calls) == 3, (strategy, protocol, len(calls))
                    assert "response_format" not in calls[0]
                    assert "response_format" not in calls[1]
                    assert calls[-1]["response_format"]["type"] == "json_schema"
                    assert "tools" not in calls[-1]
                    assert "only to your final answer" in calls[0]["messages"][0]["content"]
                    assert calls[0]["messages"][0]["content"].count(
                        json.dumps(json.loads(SCHEMA), sort_keys=True, separators=(",", ":"))) == 1
                    assert any(m.get("role") == "tool" or str(m.get("content", "")).startswith("TOOL_RESULT(")
                               for m in calls[-1]["messages"])
                    # A valid tool-phase answer still requires native tools-off generation.
                    local = copy.deepcopy(graph)
                    local["2"]["inputs"]["json_enforcement"] = "local"
                    calls = await run("agent_{}_{}_images_tools_local".format(strategy, protocol), local)
                    assert len(calls) == 2, (strategy, protocol, len(calls))
                    assert all("response_format" not in call for call in calls)
                    for enforcement in ("local", "native", "auto"):
                        free = copy.deepcopy(graph)
                        free["2"]["inputs"].update(json_schema="", json_enforcement=enforcement)
                        calls = await run("agent_{}_{}_free_{}".format(strategy, protocol, enforcement), free)
                        native_free = enforcement == "native"
                        assert len(calls) == (3 if native_free else 2), (strategy, protocol, enforcement)
                        assert all("response_format" not in call for call in calls[:-1])
                        assert calls[-1].get("response_format") == (
                            {"type": "json_object"} if native_free else None)
                        if native_free:
                            assert "tools" not in calls[-1]
                        assert "single valid JSON value" in calls[0]["messages"][0]["content"]
                    text_agent = copy.deepcopy(graph)
                    text_agent["2"]["inputs"].update(output_format="text", json_schema="invalid schema",
                                                    json_enforcement="native")
                    calls = await run("agent_{}_{}_text".format(strategy, protocol), text_agent)
                    assert all("response_format" not in call for call in calls)
                    assert all("single valid JSON value" not in str(call["messages"]) for call in calls)
    print(json.dumps({"mock_provider_only": True, "scenarios": reports}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8190")
    args = parser.parse_args()
    asyncio.run(check(args.base.rstrip("/")))
