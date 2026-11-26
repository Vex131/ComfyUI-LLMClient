"""Opt-in isolated installed ComfyUI server for synthetic preview acceptance.

Run with the installed Python, --comfy-root and an unused loopback --port.
All user/cache directories are temporary. No models or real providers are used.
The runtime source persists only a size and seed, never its generated text.
"""
import argparse
import asyncio
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile


async def serve(root, port):
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from comfy.cli_args import args
    args.cpu = True
    args.disable_all_custom_nodes = True
    args.enable_agent = False
    import execution
    import nodes
    import server
    import folder_paths
    from aiohttp import web
    from app.assets.manager import NoAssets
    from comfy_api.latest import io

    temporary_root = Path(os.environ["LOCALAPPDATA"]) / "Temp" / "opencode"
    with tempfile.TemporaryDirectory(prefix="preview-acceptance-", dir=temporary_root) as temp:
        user = Path(temp) / "user"
        user.mkdir()
        folder_paths.set_user_directory(str(user))
        host = server.PromptServer(asyncio.get_running_loop(), NoAssets(args))
        spec = importlib.util.spec_from_file_location(
            "preview_http_extension", repo / "__init__.py",
            submodule_search_locations=[str(repo)])
        extension = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = extension
        spec.loader.exec_module(extension)
        extension.config.CACHE_OVERRIDE = temp
        extension.config.CACHE_PATH = str(Path(temp) / "providers.json")
        for cls in await extension.LLMClientExtension().get_node_list():
            cls.RELATIVE_PYTHON_MODULE = "custom_nodes.preview_http_extension"
            nodes.NODE_CLASS_MAPPINGS[cls.define_schema().node_id] = cls
        await extension.LLMClientExtension().on_load()
        nodes.EXTENSION_WEB_DIRS["preview_acceptance"] = str(repo / "web")

        class PreviewRuntimeSource(io.ComfyNode):
            @classmethod
            def define_schema(cls):
                return io.Schema(
                    node_id="PreviewRuntimeSource", category="testing",
                    inputs=[io.Int.Input("bytes", default=1024, min=0, max=10 * 1024 * 1024),
                            io.Int.Input("seed", default=0)],
                    outputs=[io.String.Output("text")])

            @classmethod
            def execute(cls, bytes, seed):
                unit = "PREVIEW_RUNTIME_SENTINEL_{}:\n<x> 日本語 😀\n".format(seed)
                # ASCII filler makes byte sizing exact without serializing content.
                prefix = unit.encode("utf-8")[:bytes].decode("utf-8", errors="ignore")
                return io.NodeOutput(prefix + "x" * (bytes - len(prefix.encode("utf-8"))))

        class PreviewAcceptanceSink(io.ComfyNode):
            @classmethod
            def define_schema(cls):
                return io.Schema(
                    node_id="PreviewAcceptanceSink", category="testing", is_output_node=True,
                    inputs=[io.String.Input("text", force_input=True)])

            @classmethod
            def execute(cls, text):
                encoded = text.encode("utf-8")
                return io.NodeOutput(ui={"verification": [{
                    "bytes": len(encoded), "sha256": hashlib.sha256(encoded).hexdigest()}]})

        for cls in (PreviewRuntimeSource, PreviewAcceptanceSink):
            cls.RELATIVE_PYTHON_MODULE = "custom_nodes.preview_acceptance_fixture"
            nodes.NODE_CLASS_MAPPINGS[cls.define_schema().node_id] = cls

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

        host.add_routes()
        await host.setup()
        worker_task = asyncio.create_task(worker())
        publisher = asyncio.create_task(host.publish_loop())
        runner = web.AppRunner(host.app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        print(json.dumps({
            "ready": True, "port": port, "user_directory": str(user),
            "frontend": importlib.metadata.version("comfyui-frontend-package"),
        }), flush=True)
        try:
            await asyncio.Event().wait()
        finally:
            worker_task.cancel()
            publisher.cancel()
            await asyncio.gather(worker_task, publisher, return_exceptions=True)
            await host.client_session.close()
            await runner.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8197)
    parsed = parser.parse_args()
    sys.argv = [sys.argv[0]]
    asyncio.run(serve(parsed.comfy_root.resolve(), parsed.port))
