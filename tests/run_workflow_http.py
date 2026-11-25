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


async def serve(root, port):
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
    for cls in await extension.LLMClientExtension().get_node_list():
        cls.RELATIVE_PYTHON_MODULE = "custom_nodes.workflow_http_extension"
        nodes.NODE_CLASS_MAPPINGS[cls.__name__] = cls
    await extension.LLMClientExtension().on_load()
    nodes.NODE_CLASS_MAPPINGS["PreviewAny"] = PreviewAny
    nodes.EXTENSION_WEB_DIRS["workflow_acceptance"] = str(repo / "web")
    requests = []

    @host.routes.post("/acceptance/v1/chat/completions")
    async def provider(request):
        body = await request.json()
        requests.append(body)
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
            [{"id": "acceptance-llm", "vision": False}])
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
    parsed = parser.parse_args()
    sys.argv = [sys.argv[0]]
    asyncio.run(serve(parsed.comfy_root.resolve(), parsed.port))
