"""Opt-in real ComfyUI executor acceptance, without diffusion model loading.

Run with the host's Python:
  python tests/run_workflow_host.py --comfy-root /path/to/ComfyUI

Uses an ephemeral loopback OpenAI-compatible provider. Only LLM/config/sink
nodes execute; real downstream loader/sampler declarations are inspected.
This tests the installed executor, not a running browser or HTTP queue.
"""
import argparse
import asyncio
import copy
import importlib.util
import json
import sys
import types
from pathlib import Path


async def acceptance(root):
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    # Do not initialize CUDA or load generation weights.
    from comfy.cli_args import args
    args.cpu = True
    import execution
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from comfy_api.latest import io
    from comfy_extras.nodes_preview_any import PreviewAny
    from comfy_extras.nodes_wan import WanImageToVideo

    import nodes

    spec = importlib.util.spec_from_file_location("workflow_acceptance_extension", repo / "__init__.py",
                                                 submodule_search_locations=[str(repo)])
    extension = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = extension
    spec.loader.exec_module(extension)
    for cls in (extension.LLMAgent, extension.LLMChat, extension.LLMAgentConfig,
                extension.LLMPatternExtract, extension.LLMProvider, WanImageToVideo):
        nodes.NODE_CLASS_MAPPINGS[cls.__name__] = cls
    nodes.NODE_CLASS_MAPPINGS["PreviewAny"] = PreviewAny

    class AcceptanceSink(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="AcceptanceSink", inputs=[io.String.Input("text")],
                             outputs=[io.String.Output("text")], is_output_node=True)

        @classmethod
        def execute(cls, text):
            return io.NodeOutput(text)

    nodes.NODE_CLASS_MAPPINGS["AcceptanceSink"] = AcceptanceSink
    requests = []

    async def provider(request):
        body = await request.json()
        requests.append(body)
        tools = body.get("tools", [])
        called = any(msg.get("role") == "tool" for msg in body["messages"])
        generic = any(msg.get("role") == "user" and msg.get("content") == "What is two plus two?"
                      for msg in body["messages"])
        if generic:
            delta = {"content": "4"}
        elif tools and not called:
            inspect_args = ({"section": "node", "node_id": "5"}
                            if any(msg.get("content") == "Inspect node 5" for msg in body["messages"])
                            else {})
            delta = {"tool_calls": [{"index": 0, "id": "inspect", "type": "function", "function": {
                "name": "inspect_workflow", "arguments": json.dumps(inspect_args)}}]}
        else:
            data = [msg["content"] for msg in body["messages"] if msg.get("role") == "tool"]
            delta = {"content": json.dumps({"answer": "based on actual inspection", "evidence": data})}
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(("data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n"
                              "data: [DONE]\n\n").encode())
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/chat/completions", provider)
    server = types.SimpleNamespace(client_id=None, last_node_id=None, send_sync=lambda *a, **k: None)
    executor = execution.PromptExecutor(server, cache_args={"ram": 0, "ram_inactive": 0})
    scenarios = []
    example = json.loads((repo / "examples" / "workflow-context-api.json").read_text())["prompt"]
    example["11"]["inputs"]["model"] = (extension.config.all_cached_model_ids() or ["(run Test Connection)"])[0]
    valid, errors, outputs, node_errors = await execution.validate_prompt("example", example, None)
    assert valid, (errors, node_errors)
    assert "20" in outputs
    scenarios.append("example_schema_validation_after_model_selection")
    async with TestServer(app) as provider_server:
        model = {"base_url": str(provider_server.make_url("/v1")), "model": "acceptance-llm"}
        graph = {
            "1": {"class_type": "LLMAgent", "inputs": {
                "model": model, "prompt": "What consumes your output?", "agent_config": ["10", 0],
                "seed": 7}},
            "2": {"class_type": "LLMPatternExtract", "inputs": {
                "text_input": ["1", 0], "text": "", "mode": "json", "patterns": "positive = answer"}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": ["2", 0], "clip": ["4", 1]}},
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "flux1-dev.safetensors"}},
            "5": {"class_type": "KSampler", "inputs": {
                "positive": ["3", 0], "negative": ["3", 0], "model": ["4", 0], "steps": 20,
                "cfg": 7.0, "seed": 1, "sampler_name": "euler", "scheduler": "normal",
                "denoise": 1.0}},
            "10": {"class_type": "LLMAgentConfig", "inputs": {
                "system_prompt": "", "output_format": "text", "json_hint": "",
                "assets_tool": False, "web_tool": False, "tool_mode": "native",
                 "max_iterations": 4, "inspect_workflow_tool": True, "include_workflow_context": False}},
            "20": {"class_type": "AcceptanceSink", "inputs": {"text": ["1", 0]}},
            "30": {"class_type": "CLIPTextEncode", "inputs": {
                "text": "UNRELATED_PRIVATE_PROMPT sk-SECRET C:\\private\\document.txt",
                "clip": ["4", 1]}},
        }

        async def run(label, current, expected, forbidden=(), workflow=None):
            before = len(requests)
            extra = {"extra_pnginfo": {"workflow": workflow}} if workflow is not None else {}
            await executor.execute_async(copy.deepcopy(current), label, extra, ["20"])
            if not executor.success:
                raise AssertionError((label, executor.status_messages))
            captured = json.dumps(requests[before:])
            assert requests[before:], (label, "unexpected cached execution")
            for value in expected:
                assert value in captured, (label, "missing", value)
            for value in ("UNRELATED_PRIVATE_PROMPT", "sk-SECRET", "private\\\\document", *forbidden):
                assert value not in captured, (label, "leaked or stale", value)
            scenarios.append(label)
            return requests[before:]

        await run("A_actual_tool_and_G_privacy", graph, ["flux1-dev.safetensors", "inspect_workflow"])
        headless = json.loads(next(msg["content"] for msg in requests[-1]["messages"]
                                  if msg.get("role") == "tool"))
        assert headless["frontend_metadata"]["inactive_visibility"] == "unavailable"
        graph["4"]["inputs"]["ckpt_name"] = "moss_image_sft_bf16.safetensors"
        await run("B_model_switch", graph, ["moss_image_sft"], ["flux1-dev.safetensors"])
        graph["40"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl.safetensors"}}
        graph["50"] = {"class_type": "KSampler", "inputs": {
            "positive": ["30", 0], "negative": ["30", 0], "model": ["40", 0], "steps": 10}}
        await run("C_unrelated_branch", graph, ["moss_image_sft"], ["sdxl.safetensors"])
        graph["50"]["inputs"]["positive"] = ["3", 0]
        await run("C_shared_conditioning", graph, ["moss_image_sft", "sdxl.safetensors"])
        chat_graph = copy.deepcopy(graph)
        chat_graph["1"] = {"class_type": "LLMChat", "inputs": {
            "model": model, "system_prompt": "Generic prompt writer", "prompt": "Write a prompt",
             "seed": 7, "include_workflow_context": True}}
        await run("E_chat_auto", chat_graph, ["<workflow_context>", "moss_image_sft"],
                  ["inspect_workflow"])
        video = copy.deepcopy(graph)
        video["41"] = {"class_type": "UNETLoader", "inputs": {
            "unet_name": "wan2.2_high_noise.safetensors", "weight_dtype": "default"}}
        video["42"] = {"class_type": "UNETLoader", "inputs": {
            "unet_name": "wan2.2_low_noise.safetensors", "weight_dtype": "default"}}
        video["70"] = {"class_type": "WanImageToVideo", "inputs": {
            "positive": ["3", 0], "negative": ["3", 0], "width": 832, "height": 480,
            "length": 81, "batch_size": 1}}
        for nid, loader, start, end in (("5", "41", 0, 10), ("50", "42", 10, 20)):
            video[nid] = {"class_type": "KSamplerAdvanced", "inputs": {
                "positive": ["70", 0], "negative": ["70", 1], "model": [loader, 0],
                "steps": 20, "start_at_step": start, "end_at_step": end}}
        await run("F_registered_Wan_two_stage", video,
                  ["wan2.2_high_noise.safetensors", "wan2.2_low_noise.safetensors"])
        inspected = json.loads(next(msg["content"] for msg in requests[-1]["messages"]
                                    if msg.get("role") == "tool"))
        assert {entry["filename"] for entry in inspected["target_models"]} == {
            "wan2.2_high_noise.safetensors", "wan2.2_low_noise.safetensors"}
        assert [profile["id"] for profile in inspected["prompting_profiles"]] == ["wan-2-2"]
        workflow = {
            "version": 0.4,
            "nodes": [
                {"id": 1, "type": "LLMAgent", "mode": 0, "inputs": [],
                 "outputs": [{"name": "output", "type": "STRING", "links": [1]}]},
                {"id": 2, "type": "LLMPatternExtract", "mode": 0,
                 "inputs": [{"name": "text_input", "type": "STRING", "link": 1}],
                 "outputs": [{"name": "positive", "type": "STRING", "links": [2]}]},
                {"id": 3, "type": "CLIPTextEncode", "mode": 4,
                 "inputs": [{"name": "text", "type": "STRING", "link": 2},
                            {"name": "clip", "type": "CLIP", "link": 3}],
                 "outputs": [{"name": "CONDITIONING", "type": "CONDITIONING", "links": [4, 5]}],
                 "widgets_values": ["PRIVATE_FRONTEND_PROMPT"]},
                {"id": 4, "type": "CheckpointLoaderSimple", "mode": 4, "inputs": [],
                 "outputs": [{"name": "MODEL", "type": "MODEL", "links": [6]},
                             {"name": "CLIP", "type": "CLIP", "links": [3]},
                             {"name": "VAE", "type": "VAE", "links": []}],
                 "widgets_values": ["moss_image_sft_bf16.safetensors"],
                 "widgets_values_named": {"ckpt_name": "moss_image_sft_bf16.safetensors"},
                 "title": "MALICIOUS_TITLE sk-PRIVATE", "properties": {"api_key": "sk-PRIVATE"}},
                {"id": 5, "type": "KSampler", "mode": 4,
                 "inputs": [{"name": "model", "type": "MODEL", "link": 6},
                            {"name": "positive", "type": "CONDITIONING", "link": 4},
                            {"name": "negative", "type": "CONDITIONING", "link": 5}],
                 "outputs": [{"name": "LATENT", "type": "LATENT", "links": []}],
                 "widgets_values": [1, "fixed", 20, 7.0, "euler", "normal", 1.0],
                 "widgets_values_named": {"seed": 1, "steps": 20, "cfg": 7.0,
                                          "sampler_name": "euler", "scheduler": "normal",
                                          "denoise": 1.0}},
                {"id": 9, "type": "CheckpointLoaderSimple", "mode": 4, "inputs": [],
                 "outputs": [{"name": "MODEL", "type": "MODEL", "links": []}],
                 "widgets_values": ["unrelated_loader.safetensors"],
                 "widgets_values_named": {"ckpt_name": "unrelated_loader.safetensors"}},
            ],
            "links": [[1, 1, 0, 2, 0, "STRING"], [2, 2, 0, 3, 0, "STRING"],
                      [3, 4, 1, 3, 1, "CLIP"], [4, 3, 0, 5, 1, "CONDITIONING"],
                      [5, 3, 0, 5, 2, "CONDITIONING"], [6, 4, 0, 5, 0, "MODEL"]],
        }
        reduced = {key: copy.deepcopy(graph[key]) for key in ("1", "2", "10", "20")}
        bypass_requests = await run(
            "I_queued_frontend_bypassed_branch", reduced, ["moss_image_sft", "bypassed"],
            ["unrelated_loader", "PRIVATE_FRONTEND_PROMPT", "MALICIOUS_TITLE", "sk-PRIVATE"],
            workflow=workflow)
        bypass_view = json.loads(next(msg["content"] for msg in bypass_requests[-1]["messages"]
                                      if msg.get("role") == "tool"))
        assert not bypass_view["active_target_models"]
        assert bypass_view["configured_target_models"][0]["will_execute"] is False
        assert bypass_view["configured_target_models"][0]["branch_status"] == "bypassed"
        restored = copy.deepcopy(reduced)
        restored.update({key: copy.deepcopy(graph[key]) for key in ("3", "4", "5")})
        for serialized in workflow["nodes"]:
            if serialized["id"] in (3, 4, 5):
                serialized["mode"] = 0
        restored_requests = await run("J_restored_branch", restored, ["moss_image_sft"],
                                      ["unrelated_loader", "PRIVATE_FRONTEND_PROMPT"], workflow=workflow)
        restored_view = json.loads(next(msg["content"] for msg in restored_requests[-1]["messages"]
                                        if msg.get("role") == "tool"))
        assert restored_view["active_target_models"]
        assert restored_view["active_target_models"][0]["will_execute"] is None
        assert bypass_requests[0]["messages"] == restored_requests[0]["messages"]
        assert bypass_requests[0]["tools"] == restored_requests[0]["tools"]
        scenarios.append("K_tool_only_prefix_comparison")
        for mode, status in ((4, "bypassed"), (2, "muted")):
            individual = copy.deepcopy(reduced)
            individual["1"]["inputs"]["prompt"] = "Inspect node 5"
            workflow["nodes"][4]["mode"] = mode
            calls = await run("M_individual_" + status, individual,
                              ["KSampler", status],
                              ["PRIVATE_FRONTEND_PROMPT", "MALICIOUS_TITLE", "sk-PRIVATE"],
                              workflow=workflow)
            detail = json.loads(next(m["content"] for m in calls[-1]["messages"] if m["role"] == "tool"))
            assert detail["nodes"][0]["will_execute"] is False
            assert detail["nodes"][0]["source"] == "configured"
        sys.path.insert(0, str(repo))
        from tests.test_workflow_frontend import lora_fixture
        for modes in ((0,), (4,), (2,), (0, 4, 2)):
            lora_graph = copy.deepcopy(restored if modes[0] == 0 else reduced)
            lora_graph["10"]["inputs"].update(inspect_workflow_tool=False, include_workflow_context=True)
            if modes[0] == 0:
                lora_graph["7"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
                    "model": ["4", 0], "lora_name": "shared.safetensors", "strength_model": 0.8}}
                lora_graph["5"]["inputs"]["model"] = ["7", 0]
            snapshot = lora_fixture(modes)
            snapshot["nodes"][0]["type"] = "LLMAgent"
            first = None
            for equivalent in (False, True):
                if equivalent:
                    snapshot["nodes"].reverse()
                    snapshot["links"].reverse()
                    next(n for n in snapshot["nodes"] if n["id"] == 5)["widgets_values"] = {"seed": 987654321}
                calls = await run(f"N_lora_{modes}_{equivalent}", lora_graph,
                                  ["shared.safetensors", "<workflow_context>"], ["987654321"],
                                  workflow=snapshot)
                messages = calls[0]["messages"]
                assert [m["role"] for m in messages] == ["system", "user"]
                text = messages[0]["content"].split("<workflow_context>\n")[1].split("\n</workflow_context>")[0]
                assert len(text) + len("<workflow_context>\n\n</workflow_context>") <= 5000
                records = json.loads(text)["loras"]
                assert {r["branch_status"] for r in records} == {
                    {0: "active", 4: "bypassed", 2: "muted"}[mode] for mode in modes}
                assert all(r["source"] == ("execution" if r["branch_status"] == "active" else "configured")
                           for r in records)
                if first is not None:
                    assert messages == first
                first = messages
        legacy = copy.deepcopy(restored)
        legacy["10"]["inputs"].pop("inspect_workflow_tool")
        legacy["10"]["inputs"].pop("include_workflow_context")
        legacy["10"]["inputs"]["workflow_tool"] = True
        await run("L_legacy_tool_API", legacy, ["moss_image_sft", "inspect_workflow"])
        legacy["4"]["inputs"]["ckpt_name"] = "flux1-dev.safetensors"
        await run("L_legacy_tool_fingerprint_invalidation", legacy, ["flux1-dev"],
                  ["moss_image_sft"])
        legacy_chat = copy.deepcopy(chat_graph)
        legacy_chat["1"]["inputs"].pop("include_workflow_context")
        legacy_chat["1"]["inputs"]["workflow_context"] = "auto"
        await run("L_legacy_chat_auto_API", legacy_chat, ["<workflow_context>", "moss_image_sft"])
        legacy["10"]["inputs"].update(workflow_tool=False, workflow_context="auto")
        await run("L_legacy_agent_auto_API", legacy, ["<workflow_context>", "flux1-dev"],
                  ["inspect_workflow"])
        legacy["10"]["inputs"].update(inspect_workflow_tool=False, include_workflow_context=False,
                                      workflow_tool=True)
        await run("L_canonical_false_API_precedence", legacy, ["What consumes your output?"],
                  ["inspect_workflow", "<workflow_context>", "flux1-dev"])
        graph["1"]["inputs"]["prompt"] = "What is two plus two?"
        await run("D_generic_tool_available_not_forced", graph,
                  ["What is two plus two?", "inspect_workflow"], ["moss_image_sft"])
        graph["10"]["inputs"]["inspect_workflow_tool"] = False
        await run("D_generic_and_H_disabled", graph, ["What is two plus two?"],
                  ["inspect_workflow", "moss_image_sft"])
        before = len(requests)
        await executor.execute_async(copy.deepcopy(graph), "H_disabled_cache_reuse", {}, ["20"])
        assert executor.success
        assert len(requests) == before, "Disabled awareness must preserve normal fixed-seed caching"
        scenarios.append("H_disabled_cache_reuse")
    print(json.dumps({"host_root": str(root), "scenarios_passed": scenarios,
                      "provider_requests": len(requests),
                      "not_verified": ["browser/UI", "live HTTP prompt queue",
                                       "diffusion or video generation itself"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy-root", type=Path, required=True)
    parsed = parser.parse_args()
    # Comfy's own parser must not consume this script's arguments.
    sys.argv = [sys.argv[0]]
    asyncio.run(acceptance(parsed.comfy_root.resolve()))
