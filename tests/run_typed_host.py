"""Run against the installed ComfyUI Python and executor, without loading models."""
import asyncio
import argparse
import copy
import importlib.util
import sys
import types
from pathlib import Path


async def main(root):
    sys.path.insert(0, str(root))
    from comfy.cli_args import args
    args.cpu = True
    import execution
    import nodes
    from comfy_api.latest import io

    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "typed_acceptance_extension", repo / "__init__.py",
        submodule_search_locations=[str(repo)])
    extension = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = extension
    spec.loader.exec_module(extension)
    captured = []

    class TypedAcceptanceSink(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="TypedAcceptanceSink", is_output_node=True,
                             inputs=[io.String.Input("s"), io.Int.Input("i"),
                                     io.Float.Input("f"), io.Boolean.Input("b")])

        @classmethod
        def execute(cls, s, i, f, b):
            captured.append((s, i, f, b))
            return io.NodeOutput()

    nodes.NODE_CLASS_MAPPINGS["LLMTypedPatternExtract"] = extension.LLMTypedPatternExtract
    nodes.NODE_CLASS_MAPPINGS["TypedAcceptanceSink"] = TypedAcceptanceSink
    assert tuple(extension.LLMTypedPatternExtract.RETURN_TYPES) == ("STRING", "INT", "FLOAT", "BOOLEAN") * 3
    assert tuple(extension.LLMPatternExtract.RETURN_TYPES) == ("STRING",) * 12
    graph = {
        "1": {"class_type": "LLMTypedPatternExtract", "inputs": {
            "text": '{"name":"cat","nested":{"steps":3},"cfg":1.5,"flag":false}',
            "mode": "json", "patterns": "name : STRING =\nsteps : INT = nested.steps\n"
                                        "cfg : FLOAT =\nflag : BOOLEAN ="}},
        "2": {"class_type": "TypedAcceptanceSink", "inputs": {
            "s": ["1", 0], "i": ["1", 1], "f": ["1", 2], "b": ["1", 3]}},
    }
    valid, error, outputs, errors = await execution.validate_prompt("typed", graph, None)
    assert valid, (error, errors)
    invalid = copy.deepcopy(graph)
    invalid["2"]["inputs"]["i"] = ["1", 0]
    valid, error, outputs, errors = await execution.validate_prompt("mismatch", invalid, None)
    assert not valid and any(e["type"] == "return_type_mismatch"
                             for node in errors.values() for e in node["errors"]), (error, errors)
    server = types.SimpleNamespace(client_id=None, last_node_id=None, send_sync=lambda *a, **k: None)
    executor = execution.PromptExecutor(server, cache_args={"ram": 0, "ram_inactive": 0})
    await executor.execute_async(copy.deepcopy(graph), "typed", {}, ["2"])
    assert executor.success, executor.status_messages
    assert captured == [("cat", 3, 1.5, False)], captured
    assert [type(x) for x in captured[0]] == [str, int, float, bool]
    class IntSink(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="IntSink", is_output_node=True, inputs=[io.Int.Input("value")])

        @classmethod
        def execute(cls, value):
            assert type(value) is int
            captured.append(value)
            return io.NodeOutput()

    nodes.NODE_CLASS_MAPPINGS["IntSink"] = IntSink
    optional = {
        "1": {"class_type": "LLMTypedPatternExtract", "inputs": {
            "text": '{"steps":30.0,"seed":42}', "mode": "json",
            "patterns": "steps : INT = steps\nseed : INT = seed"}},
        "2": {"class_type": "IntSink", "inputs": {"value": ["1", 1]}},
        "3": {"class_type": "IntSink", "inputs": {"value": ["1", 5]}},
        # Slot 9 is unconfigured. Its consumer must not execute.
        "4": {"class_type": "IntSink", "inputs": {"value": ["1", 9]}},
    }
    valid, error, outputs, errors = await execution.validate_prompt("optional", optional, None)
    assert valid, (error, errors)
    await executor.execute_async(optional, "typed-optional", {}, ["2", "3", "4"])
    assert executor.success, executor.status_messages
    assert sorted(captured[1:]) == [30, 42], captured
    invalid_value = copy.deepcopy(graph)
    invalid_value["1"]["inputs"]["text"] = '{"name":"cat","nested":{"steps":null},"cfg":1.5,"flag":false}'
    await executor.execute_async(invalid_value, "typed-null", {}, ["2"])
    assert not executor.success
    print("PASS: V3 fixed slots, old links, optional/repeated INT, integral decimals, "
          "per-slot blocking without consumer execution, link type validation, and null rejection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comfy_root", type=Path, help="Disposable ComfyUI installation.")
    options = parser.parse_args()
    sys.argv = [sys.argv[0]]
    asyncio.run(main(options.comfy_root))
