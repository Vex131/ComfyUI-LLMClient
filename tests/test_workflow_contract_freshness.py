"""Maintained workflow files must stay consistent with the live node contracts.

Guards both drift directions:

* Breakage - a saved node type, input or widget name that the current node
  schema no longer declares (renamed or removed) fails here.
* Staleness - every LLM Model Config must carry the full current widget set
  and keep all sampling controls in the provider-Default state, so the public
  templates never lag a schema change. This is the exact drift that motivated
  the file: sampling widgets were added to LLM Model Config after the examples
  were last refreshed, leaving stale saved values behind.

Node contracts are read from ``nodes/*.py`` with :mod:`ast` (the technique used
by ``test_tooltips``), so this test needs no ComfyUI runtime.
"""
import ast
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

# Node types the examples borrow from ComfyUI core or other custom packs.
EXTERNAL_NODES = frozenset({
    "CLIPTextEncode", "CheckpointLoaderSimple", "EmptyLatentImage", "ImageBatch",
    "KSampler", "LoadImage", "LoadVideo", "Note", "PreviewAny", "PreviewImage",
    "SaveImage", "StringConcatenate", "VAEDecode", "easy showAnything",
    # Bounded MOSS image-review example: core MOSS/logic and EasyUse nodes.
    "UNETLoader", "CLIPLoader", "VAELoader", "EmptyFlux2LatentImage", "Reroute",
    "StringCompare", "ComfyMathExpression", "easy whileLoopStart",
    "easy whileLoopEnd", "easy batchAnything", "easy mathInt", "easy int",
})

# LLM Model Config socket inputs; every other input it declares is a widget the
# editor templates must carry.
MODEL_CONFIG_SOCKETS = frozenset({"image_config", "video_config", "audio_config"})

# The provider-Default state for the sampling controls (see nodes/config.py).
SAMPLING_DEFAULTS = {
    "temperature": -1.0, "top_p": -1.0, "top_k": -1, "min_p": 0.05,
    "repetition_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0,
}
MAX_OUTPUT_TOKENS_DEFAULT = -1


def _declared_inputs():
    """Map each node_id to the set of input names its define_schema declares."""
    contracts = {}
    for path in sorted((ROOT / "nodes").glob("*.py")):
        if path.name == "__init__.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
            fn = next((m for m in cls.body
                       if isinstance(m, ast.FunctionDef) and m.name == "define_schema"), None)
            if fn is None:
                continue
            for call in (c for c in ast.walk(fn)
                         if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                         and c.func.attr == "Schema"):
                node_id = next((kw.value.value for kw in call.keywords
                                if kw.arg == "node_id"
                                and isinstance(kw.value, ast.Constant)), None)
                if node_id is None:
                    continue
                names = set()
                for kw in call.keywords:
                    if kw.arg != "inputs":
                        continue
                    # Compact schemas may select existing declarations by a
                    # literal ordered name tuple instead of duplicating fields.
                    for comprehension in (item for item in ast.walk(kw.value)
                                          if isinstance(item, ast.ListComp)):
                        for generator in comprehension.generators:
                            if not isinstance(generator.iter, ast.Name):
                                continue
                            for statement in fn.body:
                                if (isinstance(statement, ast.Assign)
                                        and any(isinstance(target, ast.Name)
                                                and target.id == generator.iter.id
                                                for target in statement.targets)
                                        and isinstance(statement.value, (ast.Tuple, ast.List))):
                                    selected = ast.literal_eval(statement.value)
                                    if all(isinstance(name, str) for name in selected):
                                        names.update(selected)
                    for sub in ast.walk(kw.value):
                        if (isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name)
                                and sub.value.id == "fields" and isinstance(sub.slice, ast.Constant)
                                and isinstance(sub.slice.value, str)):
                            names.add(sub.slice.value)
                        if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
                                and sub.func.id == "_media_inputs"):
                            helper = next(item for item in tree.body
                                          if isinstance(item, ast.FunctionDef)
                                          and item.name == "_media_inputs")
                            names.update(item.args[0].value for item in ast.walk(helper)
                                         if isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute)
                                         and item.func.attr == "Input" and item.args
                                         and isinstance(item.args[0], ast.Constant)
                                         and isinstance(item.args[0].value, str))
                        if (isinstance(sub, ast.Call)
                                and isinstance(sub.func, ast.Attribute)
                                and sub.func.attr == "Input" and sub.args
                                and isinstance(sub.args[0], ast.Constant)
                                and isinstance(sub.args[0].value, str)):
                            names.add(sub.args[0].value)
                contracts[node_id] = names
    # DynamicCombo API prompts use dotted widget paths; these are not literal
    # schema Input IDs. The installed-host test separately exercises grouping.
    contracts["LLMDocumentRagConfig"].add("embedding_model.embedding_model_path")
    contracts["LLMRagConfigV2"].update({
        "persistence.collection_name", "persistence.storage",
        "persistence.storage.location",
    })
    contracts["LLMRagConfigV3"].update({
        name for name in contracts["LLMRagConfigV2"] if name.startswith("persistence.")
    })
    for node in ("LLMVisualRagConfig", "LLMAudioRagConfigV2"):
        contracts[node].add("embedding_model.model_path")
    return contracts


CONTRACTS = _declared_inputs()


def _maintained_files():
    files = sorted((ROOT / "example_workflows").glob("*.json"))
    files += sorted((ROOT / "examples").rglob("*.json"))
    return files


def _is_api(graph):
    return isinstance(graph.get("prompt"), dict)


def _editor_nodes(graph):
    yield from graph.get("nodes", [])
    for definition in graph.get("definitions", {}).get("subgraphs", []):
        yield from definition.get("nodes", [])


def _assert_default_sampling(test, values, where):
    for name, default in SAMPLING_DEFAULTS.items():
        test.assertIs(values.get(name + "_use_provider_default"), True,
                      f"{where}: {name} is not in the provider-Default state")
        test.assertEqual(values.get(name), default,
                         f"{where}: {name} should be Default ({default!r})")
    test.assertEqual(values.get("max_output_tokens"), MAX_OUTPUT_TOKENS_DEFAULT,
                     f"{where}: max_output_tokens should be the default (-1)")


class WorkflowContractFreshnessTests(unittest.TestCase):
    def test_contract_extraction_is_sound(self):
        # The AST reader must see the registered nodes; otherwise every check
        # below would vacuously pass.
        for required in ("LLMGenerate", "LLMModelConfig", "LLMImageConfig",
                         "LLMPatternExtract", "LLMTypedPatternExtract",
                         "LLMProvider", "LLMVideoConfig", "LLMContextManagement"):
            with self.subTest(node=required):
                self.assertIn(required, CONTRACTS)
        self.assertIn("model", CONTRACTS["LLMGenerate"])
        self.assertIn("session_owner", CONTRACTS["LLMGenerate"])
        self.assertIn("include_metadata", CONTRACTS["LLMImageConfig"])
        self.assertIn("on_missing", CONTRACTS["LLMTypedPatternExtract"])

    def test_every_node_type_is_known(self):
        for path in _maintained_files():
            graph = json.loads(path.read_text(encoding="utf-8"))
            if _is_api(graph):
                types = [n["class_type"] for n in graph["prompt"].values()]
            else:
                types = [n["type"] for n in _editor_nodes(graph)]
            local_definitions = {g["id"] for g in graph.get("definitions", {}).get("subgraphs", [])}
            for node_type in types:
                with self.subTest(file=path.name, node=node_type):
                    self.assertTrue(
                        node_type in CONTRACTS or node_type in EXTERNAL_NODES or node_type in local_definitions,
                        f"{path.name}: {node_type!r} is neither a registered node "
                        f"nor a known external node; refresh the workflow or the "
                        f"EXTERNAL_NODES list",
                    )

    def test_saved_inputs_are_declared_by_the_current_node(self):
        for path in _maintained_files():
            graph = json.loads(path.read_text(encoding="utf-8"))
            if _is_api(graph):
                saved = [(n["class_type"], list(n["inputs"]))
                         for n in graph["prompt"].values()]
            else:
                saved = [(n["type"], [i["name"] for i in n.get("inputs", [])])
                         for n in _editor_nodes(graph)]
            for node_type, names in saved:
                if node_type not in CONTRACTS:
                    continue
                with self.subTest(file=path.name, node=node_type):
                    unknown = sorted(set(names) - CONTRACTS[node_type])
                    self.assertEqual(
                        unknown, [],
                        f"{path.name}: {node_type} saves inputs the current node "
                        f"does not declare: {unknown}",
                    )

    def test_editor_model_configs_are_current_and_default(self):
        expected_widgets = CONTRACTS["LLMModelConfig"] - MODEL_CONFIG_SOCKETS
        seen = 0
        for path in _maintained_files():
            graph = json.loads(path.read_text(encoding="utf-8"))
            if _is_api(graph):
                continue
            for node in _editor_nodes(graph):
                if node["type"] != "LLMModelConfig":
                    continue
                seen += 1
                with self.subTest(file=path.name, node=node["id"]):
                    widgets = {i["name"] for i in node["inputs"] if "widget" in i}
                    self.assertEqual(
                        widgets, expected_widgets,
                        f"{path.name}: LLMModelConfig widget set drifted from the "
                        f"current contract; refresh the saved workflow",
                    )
                    _assert_default_sampling(
                        self, node.get("widgets_values_named") or {}, path.name)
        self.assertGreaterEqual(seen, 11, "expected every editor model config to be checked")

    def test_api_model_configs_are_default(self):
        seen = 0
        for path in _maintained_files():
            graph = json.loads(path.read_text(encoding="utf-8"))
            if not _is_api(graph):
                continue
            for key, node in graph["prompt"].items():
                if node["class_type"] != "LLMModelConfig":
                    continue
                seen += 1
                with self.subTest(file=path.name, node=key):
                    _assert_default_sampling(self, node["inputs"], path.name)
        self.assertEqual(seen, 3, "expected the three API model-config recipes")


if __name__ == "__main__":
    unittest.main()
