"""Public API examples preserve native history links and typed socket contracts."""
import json
import unittest
from pathlib import Path


class SessionExampleTests(unittest.TestCase):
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
                    self.assertIsInstance(inputs["image_labels"], bool)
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
