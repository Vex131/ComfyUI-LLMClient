"""Public frontend workflow artifact integrity, without running inference."""

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FinalVideoExamplesTests(unittest.TestCase):
    def test_examples_are_importable_graphs_with_public_links_and_placeholders(self):
        paths = sorted((ROOT / "examples/video").glob("*.json"))
        self.assertEqual(len(paths), 6)
        for path in paths:
            with self.subTest(example=path.name):
                raw = path.read_text(encoding="utf-8")
                graph = json.loads(raw)
                self.assertIsInstance(graph, dict)
                self.assertEqual(graph["version"], 0.4)
                self.assertNotRegex(raw, r"[0-9a-f]{32}:[0-9a-f]{32}")
                nodes = {node["id"]: node for node in graph["nodes"]}
                allowed = {"LLMProvider", "LoadVideo", "LoadImage", "LLMGenerate",
                           "LLMTextPreview", "LLMModelConfig", "LLMVideoConfig", "LLMAgentConfig"}
                self.assertTrue({n["type"] for n in nodes.values()} <= allowed)
                for link_id, origin, slot, target, input_slot, kind in graph["links"]:
                    self.assertEqual(nodes[target]["inputs"][input_slot]["link"], link_id)
                    self.assertIn(link_id, nodes[origin]["outputs"][slot]["links"])
                    self.assertEqual(nodes[target]["inputs"][input_slot]["type"], kind)
                    self.assertEqual(nodes[origin]["outputs"][slot]["type"], kind)
                for node in nodes.values():
                    if node["type"] == "LLMProvider":
                        values = node["widgets_values_named"]
                        self.assertEqual(values["base_url"], "http://127.0.0.1:8080/v1")
                        self.assertEqual(values["model"], "SELECT_LOCAL_VISION_MODEL")
                    if node["type"] == "LLMGenerate":
                        self.assertEqual(node["widgets_values_named"]["sessions"], "")
                        self.assertEqual([(o["name"], o["type"]) for o in node["outputs"]],
                                         [(n, "STRING") for n in ("output", "reasoning", "session", "stats")])
                        self.assertEqual(sum(i["type"] == "VIDEO" for i in node["inputs"]), 1)
                        self.assertNotIn("video_config", [i["name"] for i in node["inputs"]])


if __name__ == "__main__":
    unittest.main()
