"""Run against the installed ComfyUI Python and executor, without loading models."""
import asyncio
import argparse
import copy
from importlib import import_module
import importlib.util
import json
import subprocess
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
    extension = import_module(f"{spec.name}.nodes.extract")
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
    nodes.NODE_CLASS_MAPPINGS["LLMPatternExtract"] = extension.LLMPatternExtract
    nodes.NODE_CLASS_MAPPINGS["LLMExtractOutput"] = extension.LLMExtractOutput
    nodes.NODE_CLASS_MAPPINGS["TypedAcceptanceSink"] = TypedAcceptanceSink
    assert tuple(extension.LLMTypedPatternExtract.RETURN_TYPES) == ("STRING", "INT", "FLOAT", "BOOLEAN") * 4 + ("LLM_EXTRACTED_FIELDS",)
    assert tuple(extension.LLMPatternExtract.RETURN_TYPES) == ("STRING",) * 12 + ("LLM_EXTRACTED_FIELDS",)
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
    sampler_schema = extension.LLMTypedPatternExtract.define_schema()
    sampler_patterns = next(item.default for item in sampler_schema.inputs if item.id == "patterns")
    sampler = {
        "1": {"class_type": "LLMTypedPatternExtract", "inputs": {
            "text": '{"positive":"cat","negative":"","seed":18446744073709551615,'
                    '"steps":30,"width":1024,"height":768,"cfg":7.5,'
                    '"sampler":"euler","scheduler":"normal","denoise":1.0}',
            "mode": "json", "patterns": sampler_patterns}},
        "2": {"class_type": "IntSink", "inputs": {"value": ["1", 1]}},
        "3": {"class_type": "IntSink", "inputs": {"value": ["1", 13]}},
    }
    valid, error, outputs, errors = await execution.validate_prompt("sampler", sampler, None)
    assert valid, (error, errors)
    before = len(captured)
    await executor.execute_async(sampler, "typed-sampler", {}, ["2", "3"])
    assert executor.success, executor.status_messages
    assert sorted(captured[before:]) == [768, (1 << 64) - 1], captured
    # Feed the actual frontend serializer's output into the installed executor,
    # including its generated routers, not a hand-transcribed approximation.
    dynamic = json.loads(subprocess.run(
        ["node", str(repo / "tests" / "fixtures" / "extract_prompt.cjs")],
        capture_output=True, text=True, check=True).stdout)["output"]
    outputs = [key for key, value in dynamic.items() if value["class_type"] == "TypedAcceptanceSink"]
    valid, error, _, errors = await execution.validate_prompt("dynamic", dynamic, None)
    assert valid, (error, errors)
    before = len(captured)
    await executor.execute_async(copy.deepcopy(dynamic), "typed-dynamic", {}, outputs)
    assert executor.success, executor.status_messages
    expected = {(f"stage-{i}", i + 20, i + 0.5, i % 2 == 0) for i in range(10)}
    expected.update((f"plain-{i}", 20, 0.5, True) for i in range(30))
    assert len(captured[before:]) == 40 and set(captured[before:]) == expected, captured[before:]
    assert all([type(value) for value in row] == [str, int, float, bool] for row in captured[before:])
    for kind, field, expected_continue, expected_block in [
        ("typed", "int9", 39, 0), ("plain", "field29", 40, 10),
    ]:
        for policy, expected_count in [("continue", expected_continue), ("block", expected_block)]:
            missing = copy.deepcopy(dynamic)
            data = json.loads(missing[kind]["inputs"]["text"])
            del data[field]
            missing[kind]["inputs"].update(text=json.dumps(data), on_missing=policy)
            before = len(captured)
            scenario = execution.PromptExecutor(server, cache_args={"ram": 0, "ram_inactive": 0})
            await scenario.execute_async(missing, f"dynamic-{kind}-{policy}", {}, outputs)
            assert scenario.success, scenario.status_messages
            assert len(captured[before:]) == expected_count, (kind, policy, captured[before:])
            if kind == "typed" and policy == "continue":
                assert ("stage-9", 29, 9.5, False) not in captured[before:]
                assert ("stage-8", 28, 8.5, True) in captured[before:]
            if kind == "plain" and policy == "continue":
                assert ("", 20, 0.5, True) in captured[before:]
    mismatch = copy.deepcopy(dynamic)
    mismatch["typed-sink9"]["inputs"]["i"][1] = 0  # Router STRING must not satisfy INT.
    valid, error, accepted_outputs, errors = await execution.validate_prompt("dynamic-mismatch", mismatch, None)
    # The executor can accept unrelated valid outputs while rejecting this sink.
    assert len(accepted_outputs) == 39 and "typed-sink9" not in accepted_outputs
    assert any(e["type"] == "return_type_mismatch"
               for node in errors.values() for e in node["errors"]), (error, errors)
    invalid_value = copy.deepcopy(graph)
    invalid_value["1"]["inputs"]["text"] = '{"name":"cat","nested":{"steps":null},"cfg":1.5,"flag":false}'
    await executor.execute_async(invalid_value, "typed-null", {}, ["2"])
    assert not executor.success
    print("PASS: old links, sampler defaults, exact 64-bit seed, optional/repeated INT, integral decimals, "
          "real frontend serialization of 40 typed / 30 normal fields, all four router types, "
          "missing-field continue/block for both nodes, unused-branch blocking, link type validation and null rejection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comfy_root", type=Path, help="Disposable ComfyUI installation.")
    options = parser.parse_args()
    sys.argv = [sys.argv[0]]
    asyncio.run(main(options.comfy_root))
