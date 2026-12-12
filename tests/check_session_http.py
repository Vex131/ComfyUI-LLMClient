"""Opt-in canonical session acceptance against the isolated installed HTTP host."""
import argparse
import asyncio
import copy
import json
import time
import uuid
from pathlib import Path

import aiohttp


WRITER = ("Generate a detailed positive prompt and negative prompt suitable for the selected "
          "image generation model. Resolve unspecified creative details while respecting "
          "the user's original request.")
REVIEWER = ("You are an image quality reviewer. Review the generated image against the original "
            "user's request and previously generated image prompts. Identify visual defects, "
            "anatomical inconsistencies, composition problems, missing details and failures "
            "of prompt adherence.")
ORIGINAL = "Create an anime-style illustration of a feral dragon."
SCHEMA = json.dumps({"type": "object", "properties": {
    "positive": {"type": "string"}, "negative": {"type": "string"}},
    "required": ["positive", "negative"], "additionalProperties": False})


def identifier():
    return uuid.uuid4().hex + ":" + uuid.uuid4().hex


def generate(base, prompt, **overrides):
    return {"class_type": "LLMGenerate", "inputs": {
        "model": {"base_url": base + "/acceptance/v1", "model": "SESSION_ACCEPT"},
        "prompt": prompt, "system_prompt": "", "output_format": "text",
        "json_schema": "", "json_enforcement": "local", "json_retries": 0,
        "seed": 7, "reasoning_effort": "default", "image_labels": True,
        "memory": False, "sessions": identifier(), **overrides}}


def chain(base, toggles):
    graph = {}
    for index, enabled in enumerate(toggles, 1):
        graph[str(index)] = generate(base, "SESSION_ACCEPT turn " + str(index), memory=enabled)
        if index > 1:
            graph[str(index)]["inputs"]["session"] = [str(index - 1), 2]
    graph["99"] = {"class_type": "LLMTextPreview", "inputs": {"text": [str(len(toggles)), 2]}}
    return graph


async def check(base, artifact):
    evidence = {"fixture": "isolated installed host, deterministic provider; no live model",
                "matrix": [], "chains": [], "performance": []}
    async with aiohttp.ClientSession() as client:
        async def get(path):
            async with client.get(base + path) as response:
                response.raise_for_status()
                return await response.json()

        async def run(graph, expect_error=False):
            before = len(await get("/acceptance/requests"))
            client_id = uuid.uuid4().hex
            async with client.ws_connect(base + "/ws?clientId=" + client_id) as ws:
                started = time.perf_counter()
                async with client.post(base + "/prompt", json={
                        "client_id": client_id, "prompt": graph}) as response:
                    result = await response.json()
                    assert response.status == 200, result
                prompt_id = result["prompt_id"]
                errored = False
                async with asyncio.timeout(120):
                    async for message in ws:
                        if message.type != aiohttp.WSMsgType.TEXT:
                            continue
                        event = json.loads(message.data)
                        data = event.get("data", {})
                        if data.get("prompt_id") != prompt_id:
                            continue
                        if event["type"] == "execution_error":
                            assert expect_error, data
                            errored = True
                        if event["type"] == "executing" and data.get("node") is None:
                            assert errored == expect_error
                            break
                elapsed = time.perf_counter() - started
            history = (await get("/history/" + prompt_id))[prompt_id]
            calls = (await get("/acceptance/requests"))[before:]
            return history, calls, elapsed

        info = await get("/object_info/LLMGenerate")
        assert info["LLMGenerate"]["input"]["optional"]["session"][0] == "STRING"
        assert info["LLMGenerate"]["output_name"] == ["output", "reasoning", "session", "stats"]
        evidence["registration"] = "optional STRING session; stable output names/order"

        for toggles in ((False, False), (True, False), (False, True), (True, True)):
            graph = chain(base, toggles)
            _, calls, elapsed = await run(graph)
            assert len(calls) == 2
            assert calls[1]["messages"][0]["content"] == "SESSION_ACCEPT turn 1"
            assert calls[1]["messages"][-1]["content"] == "SESSION_ACCEPT turn 2"
            owner = graph["1" if toggles[0] else "2"]["inputs"]["sessions"]
            saved = (await get("/acceptance/sessions")).get(owner)
            expected = 2 * sum(toggles) if toggles[0] else (4 if toggles[1] else 0)
            assert (len(saved["messages"]) if saved else 0) == expected
            if toggles[0]:
                assert graph["2"]["inputs"]["sessions"] not in await get("/acceptance/sessions")
            evidence["matrix"].append({"memory": toggles, "saved_messages": expected,
                                       "elapsed_seconds": elapsed})

        for toggles in ((False, False, False), (False, False, True), (False, True, True),
                        (True, False, False), (True, True, True), (True, False, True),
                        (True, False, True, False, True)):
            graph = chain(base, toggles)
            _, calls, _ = await run(graph)
            assert len(calls) == len(toggles)
            assert len(calls[-1]["messages"]) == 2 * len(toggles) - 1
            saved = await get("/acceptance/sessions")
            first = next((i for i, value in enumerate(toggles, 1) if value), None)
            expected = 0 if first is None else 2 * (first + sum(toggles[first:]))
            entry = saved.get(graph[str(first)]["inputs"]["sessions"]) if first else None
            assert (len(entry["messages"]) if entry else 0) == expected
            evidence["chains"].append({"memory": toggles, "saved_messages": expected})

        # Primary image review workflow: extraction creates real execution dependencies.
        image_graph = {
            "1": generate(base, ORIGINAL, system_prompt=WRITER,
                          output_format="json", json_schema=SCHEMA),
            "2": {"class_type": "LLMTypedPatternExtract", "inputs": {
                "text": "", "text_input": ["1", 0], "mode": "json",
                "patterns": "positive : STRING = positive\nnegative : STRING = negative"}},
            "3": {"class_type": "SessionFixtureImage", "inputs": {
                "positive": ["2", 0], "negative": ["2", 4]}},
            "4": generate(base, "Review the generated image and suggest improvements.",
                          system_prompt=REVIEWER, session=["1", 2], image=["3", 0]),
            "5": generate(base, "Revise the image prompts.", session=["4", 2],
                          output_format="json", json_schema=SCHEMA),
            "99": {"class_type": "LLMTextPreview", "inputs": {"text": ["5", 2]}}}
        _, calls, _ = await run(image_graph)
        assert len(calls) == 3
        review = calls[1]["messages"]
        assert review[0]["content"] == REVIEWER
        assert review[1]["content"] == ORIGINAL
        assert "feral dragon" in review[2]["content"]
        assert any(part.get("type") == "image_url" and
                   part["image_url"]["url"].startswith("data:image/")
                   for part in review[-1]["content"])
        assert "SESSION_ACCEPT_REVIEW" in json.dumps(calls[2]["messages"])
        evidence["image_review"] = "writer -> typed extraction -> deterministic pixels -> reviewer -> correction"

        for upstream_agent, downstream_agent in ((False, False), (False, True),
                                                  (True, False), (True, True)):
            graph = chain(base, (False, False))
            for index, agent in ((1, upstream_agent), (2, downstream_agent)):
                if agent:
                    graph[str(index)]["inputs"]["agent_config"] = {
                        "assets_tool": False, "web_tool": False,
                        "inspect_workflow_tool": False, "tool_mode": "native"}
            _, calls, _ = await run(graph)
            assert "SESSION_ACCEPT turn 1" in json.dumps(calls[-1]["messages"])
        evidence["modes"] = "all four direct/agent combinations (tools disabled)"

        graph = chain(base, (True, True))
        graph["3"] = generate(base, "SESSION_ACCEPT sibling", memory=True, session=["1", 2])
        graph["98"] = {"class_type": "LLMTextPreview", "inputs": {"text": ["3", 2]}}
        history, calls, _ = await run(graph, expect_error=True)
        assert history["status"]["status_str"] == "error"
        assert len(calls) == 2, "Stale branch must be rejected before a third inference"
        saved = await get("/acceptance/sessions")
        assert len(saved[graph["1"]["inputs"]["sessions"]]["messages"]) == 4
        evidence["branch_conflict"] = "one branch commits; stale sibling fails before inference"

        # API continuation from an explicitly captured runtime envelope, with
        # independent local selection ignored only when signed provenance allows it.
        graph = chain(base, (True,))
        history, _, _ = await run(graph)
        envelope = history["outputs"]["99"]["llm_text_preview"][0]["text"]
        continuation = {"1": generate(base, "SESSION_ACCEPT API continuation",
                                      memory=True, session=envelope),
                        "99": {"class_type": "LLMTextPreview", "inputs": {"text": ["1", 2]}}}
        _, calls, _ = await run(continuation)
        assert len(calls) == 1
        _, calls, _ = await run(continuation, expect_error=True)
        assert not calls, "Replaying an old persistent envelope must fail before inference"
        altered = json.loads(envelope)
        altered["provenance"]["identifier"] = identifier()
        continuation["1"]["inputs"]["session"] = json.dumps(altered)
        _, calls, _ = await run(continuation, expect_error=True)
        assert not calls
        evidence["api_replay_and_forgery"] = "stale replay and edited owner rejected before inference"

        # Fixed seeds deliberately re-execute: no append replay or frozen temporary root.
        for multimodal in (False, True):
            for persistent in (False, True):
                graph = copy.deepcopy(image_graph) if multimodal else chain(base, (persistent, persistent))
                if multimodal:
                    for node in graph.values():
                        if node["class_type"] == "LLMGenerate":
                            node["inputs"]["memory"] = persistent
                elapsed = []
                for iteration in range(1, 21):
                    _, calls, seconds = await run(graph)
                    assert len(calls) == (3 if multimodal else 2)
                    elapsed.append(seconds)
                    if iteration in (1, 5, 10, 20):
                        saved = await get("/acceptance/sessions")
                        root_id = graph["1"]["inputs"]["sessions"]
                        count = len(saved[root_id]["messages"]) if persistent else 0
                        expected = (6 if multimodal else 4) * iteration if persistent else 0
                        assert count == expected
                        evidence["performance"].append({
                            "multimodal": multimodal, "persistent": persistent,
                            "executions": iteration, "saved_messages": count,
                            "total_queue_seconds": sum(elapsed), "last_queue_seconds": seconds})
        evidence["limitation"] = ("Queue wall time includes synthetic transport and host work, not isolated "
                                  "session overhead or real-provider prompt processing.")
        # Exercise the actual public resource nodes against an opt-in loopback
        # lifecycle fixture, with no resident inference or diffusion weights.
        async with client.post(base + "/acceptance/resource-fixture") as response:
            response.raise_for_status()
        resources = copy.deepcopy(image_graph)
        resources.pop("5")
        resources["6"] = {"class_type": "LLMUnload", "inputs": {
            "model": resources["1"]["inputs"]["model"], "mode": "release_all", "text": ["1", 0]}}
        resources["2"]["inputs"]["text_input"] = ["6", 1]
        resources["7"] = {"class_type": "LLMFreeComfyModels", "inputs": {
            "anything": ["3", 0], "mode": "free_vram_and_ram"}}
        resources["4"]["inputs"]["image"] = ["7", 0]
        resources["99"]["inputs"]["text"] = ["4", 2]
        _, calls, _ = await run(resources)
        assert len(calls) == 2
        assert (await get("/acceptance/resource-fixture"))["events"] == ["generation", "unload", "generation"]
        assert calls[1]["messages"][1]["content"] == ORIGINAL
        assert any(part.get("type") == "image_url" for part in calls[1]["messages"][-1]["content"])
        evidence["resource_continuation"] = ("Generate -> actual LLMUnload -> extraction -> fixture image "
                                             "-> actual Free ComfyUI Models -> Generate, session bypass preserved")
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8199")
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/session-host.json"))
    args = parser.parse_args()
    asyncio.run(check(args.base.rstrip("/"), args.artifact))
