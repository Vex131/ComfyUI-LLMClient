"""Opt-in installed executor acceptance. Writes only synthetic compact metrics."""
import asyncio
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import types
import tempfile


async def main(root, artifact):
    sys.path.insert(0, str(root))
    from comfy.cli_args import args
    args.cpu = True
    import execution
    import nodes
    from comfy_api.latest import io

    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "preview_host_extension", repo / "__init__.py", submodule_search_locations=[str(repo)])
    extension = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = extension
    spec.loader.exec_module(extension)
    preview = next(c for c in await extension.LLMClientExtension().get_node_list()
                   if c.define_schema().node_id == "LLMTextPreview")
    received = []
    events = []

    class Source(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="PreviewHostSource", inputs=[io.Int.Input("size")],
                             outputs=[io.String.Output("text")])

        @classmethod
        def execute(cls, size):
            if size < 0:
                raise ValueError("synthetic source failure")
            return io.NodeOutput("x" * size)

    class Sink(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="PreviewHostSink", is_output_node=True,
                             inputs=[io.String.Input("text", force_input=True)])

        @classmethod
        def execute(cls, text):
            received.append((len(text), text == "x" * len(text)))
            return io.NodeOutput()

    nodes.NODE_CLASS_MAPPINGS.update({"LLMTextPreview": preview, "PreviewHostSource": Source, "PreviewHostSink": Sink})
    server = types.SimpleNamespace(client_id="preview", last_node_id=None,
                                   send_sync=lambda event, data, *a, **k: events.append((event, data)))
    executor = execution.PromptExecutor(server, cache_args={"ram": 0, "ram_inactive": 0})
    from comfy_extras.nodes_primitive import StringMultiline
    nodes.NODE_CLASS_MAPPINGS["PrimitiveStringMultiline"] = StringMultiline
    terminal = {
        "source": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "terminal\n😀"}},
        "preview": {"class_type": "LLMTextPreview", "inputs": {"text": ["source", 0]}},
    }
    valid, error, outputs, errors = await execution.validate_prompt("preview-terminal", terminal, None)
    assert valid and outputs == ["preview"], (error, outputs, errors)
    events.clear()
    await executor.execute_async(terminal, "preview-terminal", {"client_id": "preview"}, outputs)
    assert executor.success, executor.status_messages
    assert any(event == "executed" and data.get("node") == "preview"
               and data["output"]["llm_text_preview"][0]["text"] == "terminal\n😀"
               for event, data in events), "terminal preview event missing"
    graph = {
        "1": {"class_type": "PreviewHostSource", "inputs": {"size": 0}},
        "2": {"class_type": "LLMTextPreview", "inputs": {"text": ["1", 0]}},
        "3": {"class_type": "PreviewHostSink", "inputs": {"text": ["2", 0]}},
    }
    valid, error, outputs, errors = await execution.validate_prompt("preview", graph, None)
    assert valid, (error, errors)
    assert set(outputs) == {"2", "3"}
    metrics = []
    for size in (1024, 65536, 1048576, 5851054, 10485760, 104857600, 0):
        graph["1"]["inputs"]["size"] = size
        events.clear()
        await executor.execute_async(graph, "preview-" + str(size), {"client_id": "preview"}, ["2", "3"])
        assert executor.success, executor.status_messages
        assert received[-1] == (size, True)
        outputs = [data["output"]["llm_text_preview"][0] for event, data in events
                   if event == "executed" and data.get("node") == "2"]
        assert outputs, "missing executed UI event"
        data = outputs[-1]
        assert data["bytes"] == size and len(data["text"]) == min(size, 1048576)
        assert data["truncated"] == (size > 1048576)
        metrics.append({"input_bytes": size, "ui_bytes": len(data["text"].encode("utf-8")),
                        "event_json_bytes": len(json.dumps(data).encode("utf-8"))})
    events.clear()
    await executor.execute_async(graph, "preview-cache", {"client_id": "preview"}, ["2", "3"])
    assert executor.success
    assert any(event == "executed" and data.get("node") == "2" for event, data in events), "cached UI not replayed"
    graph["1"]["inputs"]["size"] = -1
    events.clear()
    await executor.execute_async(graph, "preview-failure", {"client_id": "preview"}, ["2", "3"])
    assert not executor.success
    assert not any(event == "executed" and data.get("node") == "2" for event, data in events)
    await provider_integration(execution, nodes, io, extension, events, executor)
    artifact.write_text(json.dumps({"metrics": metrics, "cache_replayed": True,
                                    "failure_no_preview_event": True,
                                    "llm_integration": True, "stock_terminal": True,
                                    "extract_integration": True}, indent=2), encoding="utf8")
    print("PASS: stock terminal, downstream, boundaries, cache, failure, Chat, Agent and extractors")


async def provider_integration(execution, nodes, io, extension, events, executor):
    """Exercise real Chat/Agent outputs against a synthetic loopback provider."""
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    received = {}
    requests = []

    class Capture(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="PreviewCapture", is_output_node=True,
                             inputs=[io.String.Input("text", force_input=True),
                                     io.String.Input("label")])

        @classmethod
        def execute(cls, text, label):
            received[label] = text
            return io.NodeOutput()

    nodes.NODE_CLASS_MAPPINGS.update(LLMGenerate=extension.LLMGenerate,
                                     LLMPatternExtract=extension.LLMPatternExtract,
                                     LLMTypedPatternExtract=extension.LLMTypedPatternExtract,
                                     PreviewCapture=Capture)

    async def provider(request):
        requests.append(await request.json())
        delta = {"content": '{"answer":"synthetic"}', "reasoning_content": "synthetic reasoning"}
        body = ("data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n"
                "data: " + json.dumps({"choices": [], "usage": {
                    "prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}}) +
                "\n\ndata: [DONE]\n\n")
        return web.Response(text=body, content_type="text/event-stream")

    app = web.Application()
    app.router.add_post("/v1/chat/completions", provider)
    async with TestServer(app) as mock:
        model = {"base_url": str(mock.make_url("/v1")), "model": "preview-fixture"}
        graph = {
            "chat": {"class_type": "LLMGenerate", "inputs": {
                "model": model, "system_prompt": "", "prompt": "synthetic chat",
                "output_format": "json", "json_schema": "", "json_enforcement": "auto",
                "json_retries": 1, "seed": 1, "memory": False, "sessions": ""}},
            "agent": {"class_type": "LLMGenerate", "inputs": {
                "model": model, "system_prompt": "", "prompt": "synthetic agent", "seed": 1,
                "output_format": "json", "json_schema": "", "json_enforcement": "auto",
                "json_retries": 1, "memory": False, "sessions": "",
                "agent_config": {"assets_tool": False, "web_tool": False, "tool_mode": "native",
                                 "max_iterations": 2}}},
        }
        outputs = []
        for name, slots in (("chat", (0, 1, 3)), ("agent", (0, 1, 3))):
            for label, slot in zip(("answer", "reasoning", "stats"), slots):
                key = name + "_" + label
                graph["preview_" + key] = {"class_type": "LLMTextPreview",
                                            "inputs": {"text": [name, slot]}}
                graph["sink_" + key] = {"class_type": "PreviewCapture", "inputs": {
                    "text": ["preview_" + key, 0], "label": key}}
                outputs.append("sink_" + key)
        graph.update({
            "legacy": {"class_type": "LLMPatternExtract", "inputs": {
                "text_input": ["chat", 0], "text": "", "mode": "json", "patterns": "answer = answer"}},
            "typed": {"class_type": "LLMTypedPatternExtract", "inputs": {
                "text_input": ["chat", 0], "text": "", "mode": "json", "patterns": "answer : STRING = answer"}},
            "legacy_after": {"class_type": "LLMPatternExtract", "inputs": {
                "text_input": ["preview_chat_answer", 0], "text": "", "mode": "json",
                "patterns": "answer = answer"}},
            "sink_legacy_after": {"class_type": "PreviewCapture", "inputs": {
                "text": ["legacy_after", 0], "label": "legacy_after"}},
        })
        outputs.append("sink_legacy_after")
        for kind in ("legacy", "typed"):
            graph["preview_" + kind] = {"class_type": "LLMTextPreview", "inputs": {"text": [kind, 0]}}
            graph["sink_" + kind] = {"class_type": "PreviewCapture", "inputs": {
                "text": ["preview_" + kind, 0], "label": kind}}
            outputs.append("sink_" + kind)
        valid, error, _, errors = await execution.validate_prompt("llm-preview", graph, None)
        assert valid, (error, errors)
        events.clear()
        await executor.execute_async(graph, "llm-preview", {"client_id": "preview"}, outputs)
        assert executor.success, executor.status_messages
        assert len(requests) >= 2
        for name in ("chat", "agent"):
            assert json.loads(received[name + "_answer"]) == {"answer": "synthetic"}
            assert "synthetic reasoning" in received[name + "_reasoning"]
            assert received[name + "_stats"]
            for label in ("answer", "reasoning", "stats"):
                key = name + "_" + label
                preview = [data["output"]["llm_text_preview"][0]["text"] for event, data in events
                           if event == "executed" and data.get("node") == "preview_" + key]
                assert preview == [received[key]], (key, preview)
        for kind in ("legacy", "typed"):
            assert received[kind] == "synthetic"
            assert any(event == "executed" and data.get("node") == "preview_" + kind
                       and data["output"]["llm_text_preview"][0]["text"] == "synthetic"
                       for event, data in events)
        assert received["legacy_after"] == "synthetic"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comfy_root", type=Path, help="Disposable ComfyUI installation.")
    parser.add_argument("metrics_file", type=Path, nargs="?",
                        default=Path(tempfile.gettempdir()) / "llmclient-preview-host-metrics.json")
    options = parser.parse_args()
    sys.argv = [sys.argv[0]]
    asyncio.run(main(options.comfy_root, options.metrics_file))
