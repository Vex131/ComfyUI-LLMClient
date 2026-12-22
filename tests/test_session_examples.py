"""Public API examples preserve native history links and typed socket contracts."""
import json
import unittest
from pathlib import Path


class SessionExampleTests(unittest.TestCase):
    def test_all_examples_use_current_media_configuration(self):
        root = Path(__file__).resolve().parents[1]
        for folder in ("examples", "example_workflows"):
            for path in (root / folder).rglob("*.json"):
                with self.subTest(path=str(path.relative_to(root))):
                    graph = json.loads(path.read_text(encoding="utf-8"))
                    for node in graph.get("prompt", {}).values():
                        if node.get("class_type") == "LLMGenerate":
                            self.assertNotIn("image_labels", node["inputs"])
                        elif node.get("class_type") == "LLMImageConfig":
                            self.assertEqual(set(node["inputs"]),
                                             {"max_megapixels", "image_labels", "include_metadata"})
                            self.assertGreaterEqual(node["inputs"]["max_megapixels"], 0)
                            self.assertIsInstance(node["inputs"]["include_metadata"], bool)
                        elif node.get("class_type") == "LLMVideoConfig":
                            self.assertNotIn("max_resolution", node["inputs"])
                            self.assertNotIn("min_resolution", node["inputs"])
                            self.assertGreaterEqual(node["inputs"]["max_megapixels"], 0)
                    nodes = {node["id"]: node for node in graph.get("nodes", [])}
                    for node in nodes.values():
                        if node["type"] in ("LLMImageConfig", "LLMVideoConfig"):
                            named = node["widgets_values_named"]
                            self.assertNotIn("max_resolution", named)
                            self.assertNotIn("min_resolution", named)
                            self.assertGreaterEqual(named["max_megapixels"], 0)
                            area = next(i for i in node["inputs"] if i["name"] == "max_megapixels")
                            self.assertEqual(area["type"], "FLOAT")
                        if node["type"] == "LLMGenerate":
                            self.assertNotIn("image_labels", node.get("widgets_values_named", {}))
                            self.assertNotIn("image_labels", [i["name"] for i in node["inputs"]])
                            named = node.get("widgets_values_named", {})
                            values = node.get("widgets_values", [])
                            if "output_format" in named:
                                # Prompt, reasoning, seed, seed controller, output format.
                                self.assertEqual(values[5], named["output_format"])
                    for link_id, origin, slot, target, input_slot, kind in graph.get("links", []):
                        self.assertEqual(nodes[target]["inputs"][input_slot]["link"], link_id)
                        self.assertIn(nodes[target]["inputs"][input_slot]["type"], (kind, "*"))
                        self.assertIn(link_id, nodes[origin]["outputs"][slot]["links"])

    def test_session_recipes(self):
        root = Path(__file__).resolve().parents[1] / "examples" / "api"
        for name in ("temporary", "persistent", "promotion", "direct-agent", "image-review"):
            with self.subTest(name=name):
                graph = json.loads((root / ("session-" + name + "-api.json")).read_text())["prompt"]
                generate = {key: node for key, node in graph.items()
                            if node["class_type"] == "LLMGenerate"}
                self.assertGreaterEqual(len(generate), 2)
                for node in generate.values():
                    inputs = node["inputs"]
                    self.assertNotIn("cache_policy", inputs)
                    self.assertNotIn("image_labels", inputs)
                    if "session" in inputs:
                        source, slot = inputs["session"]
                        self.assertIn(source, generate)
                        self.assertEqual(slot, 2)
                        self.assertIsInstance(inputs["prompt"], str)
                if name == "image-review":
                    self.assertEqual(graph["6"]["inputs"]["text"], ["3", 4])
                    self.assertEqual(graph["10"]["inputs"]["image"], ["9", 0])
                    self.assertEqual(graph["10"]["inputs"]["session"], ["2", 2])
                    self.assertTrue(all(not node["inputs"]["memory"] for node in generate.values()))
                    self.assertTrue(graph["2"]["inputs"]["system_prompt"])
                    self.assertEqual(graph["10"]["inputs"]["system_prompt"], "")
                    self.assertEqual(graph["11"]["inputs"]["system_prompt"], "")
                    for field in ("output_format", "json_schema", "json_enforcement"):
                        self.assertEqual(len({node["inputs"][field] for node in generate.values()}), 1)
                for node in graph.values():
                    for value in node["inputs"].values():
                        if isinstance(value, list) and len(value) == 2:
                            self.assertIn(value[0], graph)
                            self.assertIsInstance(value[1], int)
