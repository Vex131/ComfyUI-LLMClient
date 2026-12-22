"""Opt-in isolated installed-host HTTP/browser acceptance fixture.

Run using ComfyUI's Python and --comfy-root. Serves its real PromptServer,
frontend, /prompt queue and executor, plus an ephemeral mock OpenAI provider.
Only test-generated requests are captured. No generation weights are needed:
connect an LLM output to PreviewAny and leave generation without an output sink.
Never point normal work at this test-only instance.
"""
import argparse
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile


EXPECTED_NODES = {
    "LLMProvider": "LLMProvider",
    "LLMModelConfig": "LLMModelConfig",
    "LLMContextManagement": "LLMContextManagement",
    "LLMGenerate": "LLMGenerate",
    "LLMAgentConfig": "LLMAgentConfig",
    "LLMLoadDocuments": "LoadDocuments",
    "LLMRagConfig": "LLMRagConfig",
    "LLMPatternExtract": "LLMPatternExtract",
    "LLMTypedPatternExtract": "LLMTypedPatternExtract",
    "LLMUnload": "LLMUnload",
    "LLMFreeComfyModels": "ComfyFreeModels",
    "LLMTextPreview": "LLMTextPreview",
    "LLMDebugConfig": "LLMDebugConfig",
    "LLMVideoConfig": "LLMVideoConfig",
    "LLMImageConfig": "LLMImageConfig",
    "LLMExtractOutput": "LLMExtractOutput",
}


def acceptance_node_mappings(classes):
    mappings = {}
    for cls in classes:
        node_id = cls.define_schema().node_id
        if node_id in mappings:
            raise ValueError("Duplicate acceptance node ID: {}".format(node_id))
        mappings[node_id] = cls
    if {node_id: cls.__name__ for node_id, cls in mappings.items()} != EXPECTED_NODES:
        raise ValueError("Unexpected acceptance node IDs or class mappings")
    return mappings


async def serve(root, port, execution_status=False):
    sys.path.insert(0, str(root))
    from comfy.cli_args import args
    args.cpu = True
    args.disable_all_custom_nodes = True
    args.enable_agent = False
    import execution
    import nodes
    import server
    from aiohttp import web
    from app.assets.manager import NoAssets
    from comfy_extras.nodes_preview_any import PreviewAny

    repo = Path(__file__).resolve().parents[1]
    temp_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Temp" / "opencode"
    temp_options = {"dir": str(temp_root)} if temp_root.is_dir() else {}
    user_temp = tempfile.TemporaryDirectory(prefix="llmclient-http-user-", **temp_options)
    import folder_paths
    folder_paths.set_input_directory(str(root / "input"))
    user_directory = Path(user_temp.name) / "user"
    user_directory.mkdir()
    folder_paths.set_user_directory(str(user_directory))
    loop = asyncio.get_running_loop()
    host = server.PromptServer(loop, NoAssets(args))
    spec = importlib.util.spec_from_file_location(
        "workflow_http_extension", repo / "__init__.py", submodule_search_locations=[str(repo)])
    extension = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = extension
    spec.loader.exec_module(extension)
    mappings = acceptance_node_mappings(await extension.LLMClientExtension().get_node_list())
    for node_id, cls in mappings.items():
        # Native Node Help resolves /extensions/<python module>/docs/<node>.md.
        # Match the web registration below, as the production loader does.
        cls.RELATIVE_PYTHON_MODULE = "custom_nodes.workflow_acceptance"
        nodes.NODE_CLASS_MAPPINGS[node_id] = cls
    await extension.LLMClientExtension().on_load()
    nodes.NODE_CLASS_MAPPINGS["PreviewAny"] = PreviewAny
    from capability_fixtures import register as register_capabilities
    register_capabilities(nodes)
    nodes.EXTENSION_WEB_DIRS["workflow_acceptance"] = str(repo / "web")
    requests = []
    resource_fixture = {"enabled": False, "loaded": True, "events": []}
    status_provider = None
    if execution_status:
        from execution_status_fixture import StatusProvider
        status_provider = StatusProvider()
        status_provider.register(host, extension)

    @host.routes.post("/acceptance/v1/chat/completions")
    async def provider(request):
        body = await request.json()
        requests.append(body)
        if status_provider is not None:
            status_response = await status_provider.respond(request, body)
            if status_response is not None:
                return status_response
        messages = body["messages"]
        current = messages[-1].get("content", "")
        current_text = current if isinstance(current, str) else " ".join(
            item.get("text", "") for item in current if isinstance(item, dict))
        if body.get("model", "").startswith("SESSION_ACCEPT"):
            resource_fixture["loaded"] = True
            if resource_fixture["enabled"]:
                resource_fixture["events"].append("generation")
            if "Review the generated image" in current_text:
                answer = "SESSION_ACCEPT_REVIEW: uneven anatomy; improve silhouette and wing symmetry."
            elif "Revise the image prompts" in current_text:
                answer = json.dumps({"positive": "Revised anime feral dragon, symmetric wings",
                                     "negative": "extra limbs, uneven anatomy"})
            elif "Create an anime-style illustration" in current_text:
                answer = json.dumps({"positive": "Anime-style feral dragon, emerald scales, dramatic wings",
                                     "negative": "extra limbs, text, malformed anatomy"})
            else:
                answer = "SESSION_ACCEPT_ANSWER: " + current_text
            return web.Response(text="data: " + json.dumps({"choices": [{"delta": {"content": answer}}]})
                                + "\n\ndata: [DONE]\n\n", content_type="text/event-stream")
        if "GENERATE_DRAFT_LARGE" in json.dumps(messages):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            answer = json.dumps({"answer": "GENERATE_ANSWER_SENTINEL_" + "x" * (256 * 1024)})
            for offset in range(0, len(answer), 4096):
                delta = {"content": answer[offset:offset + 4096]}
                await response.write(("data: " + json.dumps({"choices": [{"delta": delta}]})
                                      + "\n\n").encode())
            await response.write(b"data: [DONE]\n\n")
            await response.write_eof()
            return response
        from capability_fixtures import delta as capability_delta
        feature_delta = capability_delta(body)
        if feature_delta is not None:
            return web.Response(text="data: " + json.dumps({"choices": [{"delta": feature_delta}]}) +
                                "\n\ndata: [DONE]\n\n", content_type="text/event-stream")
        marker_index = next((i for i in range(len(messages) - 1, -1, -1)
                             if isinstance(messages[i].get("content"), str)
                             and messages[i]["content"].startswith("ACCEPT_REG:")), None)
        if marker_index is not None:
            marker = messages[marker_index]["content"].split(":")
            if len(marker) != 4 or marker[1] not in ("dynamic", "static", "discovery") \
                    or marker[2] not in ("native", "json", "auto"):
                raise web.HTTPBadRequest()
            strategy, mode = marker[1:3]
            if mode == "auto" and body.get("tools"):
                return web.Response(status=400, text="tool calling not supported")
            recent = messages[marker_index + 1:]
            has_current_result = any(
                m.get("role") == "tool" or
                (m.get("role") == "user" and str(m.get("content", "")).startswith("TOOL_RESULT("))
                for m in recent)
            if has_current_result:
                delta = {"content": '{"final":"acceptance complete"}' if not body.get("tools")
                         else "acceptance complete"}
            else:
                name = ("execute_tool" if strategy == "discovery" and marker[3] != "direct"
                        else "inspect_workflow")
                arguments = ({"name": "inspect_workflow",
                              "arguments": {"section": "node", "node_id": "5"}}
                             if strategy == "discovery" else {"section": "node", "node_id": "5"})
                if body.get("tools"):
                    delta = {"tool_calls": [{"index": 0, "id": "registration-inspection",
                                             "type": "function", "function": {
                                                 "name": name, "arguments": json.dumps(arguments)}}]}
                else:
                    delta = {"content": json.dumps({"tool": name, "args": arguments})}
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(("data: " + json.dumps({"choices": [{"delta": delta}]})
                                  + "\n\ndata: [DONE]\n\n").encode())
            await response.write_eof()
            return response
        has_result = any(msg.get("role") == "tool" for msg in body["messages"])
        if body.get("tools") and not has_result:
            inspect_args = ({"section": "node", "node_id": "5"}
                            if any(msg.get("content") == "Inspect node 5" for msg in body["messages"])
                            else {})
            delta = {"tool_calls": [{"index": 0, "id": "inspection", "type": "function",
                                     "function": {"name": "inspect_workflow",
                                                  "arguments": json.dumps(inspect_args)}}]}
        else:
            delta = {"content": '{"positive":"A lighthouse in a storm"}'}
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(("data: " + json.dumps({"choices": [{"delta": delta}]})
                              + "\n\ndata: [DONE]\n\n").encode())
        await response.write_eof()
        return response

    @host.routes.get("/acceptance/requests")
    async def captured(request):
        return web.json_response(requests)

    @host.routes.post("/acceptance/resource-fixture")
    async def enable_resource_fixture(request):
        resource_fixture.update(enabled=True, loaded=True, events=[])
        return web.json_response({"enabled": True})

    @host.routes.get("/acceptance/resource-fixture")
    async def resource_fixture_status(request):
        return web.json_response(resource_fixture)

    @host.routes.get("/acceptance/v1/models")
    async def resource_models(request):
        return web.json_response({"data": [{"id": "SESSION_ACCEPT", "capabilities": {"multimodal": True}}]})

    @host.routes.get("/health")
    async def resource_health(request):
        if not resource_fixture["enabled"]:
            raise web.HTTPNotFound()
        return web.json_response({"service": "strata", "model": "SESSION_ACCEPT"})

    @host.routes.post("/unload")
    async def resource_unload(request):
        if not resource_fixture["enabled"]:
            raise web.HTTPNotFound()
        resource_fixture["loaded"] = False
        resource_fixture["events"].append("unload")
        return web.json_response({"success": True})

    @host.routes.get("/acceptance/sessions")
    async def saved_sessions(request):
        # This server owns a fresh temporary user directory, never user sessions.
        directory = user_directory / "llmclient" / "sessions" / "generate"
        result = {}
        for path in directory.glob("*/*.json"):
            result[path.parent.name + ":" + path.stem] = json.loads(path.read_text(encoding="utf-8"))
        return web.json_response(result)

    @host.routes.get("/acceptance/fixtures/{name}")
    async def fixture(request):
        name = request.match_info["name"]
        if name not in ("agent_pre_awareness", "agent_initial_context",
                        "chat_initial_context"):
            raise web.HTTPNotFound()
        path = repo / "tests" / "fixtures" / (name + ".json")
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.json_response(json.loads(path.read_text()))

    async def worker():
        executor = execution.PromptExecutor(host, cache_args={"ram": 0, "ram_inactive": 0})
        while True:
            item = await asyncio.to_thread(host.prompt_queue.get, 1)
            if item is None:
                continue
            current, item_id = item
            extra = dict(current[3])
            extra.update(current[5])
            await executor.execute_async(current[2], current[1], extra, current[4])
            host.prompt_queue.task_done(
                item_id, executor.history_result,
                status=execution.PromptQueue.ExecutionStatus(
                    status_str="success" if executor.success else "error",
                    completed=executor.success, messages=executor.status_messages),
                process_item=lambda value: value[:5] + value[6:])
            host.send_sync("executing", {"node": None, "prompt_id": current[1]}, host.client_id)

    with tempfile.TemporaryDirectory(prefix="llmclient-http-", **temp_options) as temporary:
        # config resolves its override at import time, so isolate this module's
        # cache explicitly before any test cache write or provider execution.
        extension.config.CACHE_OVERRIDE = temporary
        extension.config.CACHE_PATH = str(Path(temporary) / "providers.json")
        extension.config.update_cache(
            f"http://127.0.0.1:{port}/acceptance/v1", "generic",
            [{"id": "acceptance-llm", "vision": False},
             {"id": "SESSION_ACCEPT", "vision": True}])
        host.add_routes()
        await host.setup()
        task = asyncio.create_task(worker())
        publisher = asyncio.create_task(host.publish_loop())
        runner = web.AppRunner(host.app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        print(json.dumps({"ready": True, "port": port, "host": str(root)}), flush=True)
        try:
            await asyncio.Event().wait()
        finally:
            task.cancel()
            publisher.cancel()
            await asyncio.gather(task, publisher, return_exceptions=True)
            await host.client_session.close()
            await runner.cleanup()
            user_temp.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8190)
    parser.add_argument("--execution-status", action="store_true",
                        help="Enable paced synthetic execution-status acceptance only.")
    parsed = parser.parse_args()
    sys.argv = [sys.argv[0]]
    asyncio.run(serve(parsed.comfy_root.resolve(), parsed.port, parsed.execution_status))
