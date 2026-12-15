import json
import re
import unittest
from pathlib import Path


class FileExampleTests(unittest.TestCase):
    def test_file_examples_are_structurally_consistent(self):
        root = Path(__file__).resolve().parents[1] / "examples" / "advanced"
        for name in ("llm-chat-files-starter.json", "llm-agent-files-starter.json",
                     "llm-agent-rag-starter.json"):
            with self.subTest(name=name):
                raw = (root / name).read_text(encoding="utf-8")
                graph = json.loads(raw)
                nodes = {node["id"]: node for node in graph["nodes"]}
                self.assertEqual(len(nodes), len(graph["nodes"]))
                links = {link[0]: link for link in graph["links"]}
                self.assertEqual(len(links), len(graph["links"]))
                for lid, source, output, target, slot, kind in graph["links"]:
                    src = nodes[source]["outputs"][output]
                    dst = nodes[target]["inputs"][slot]
                    self.assertIn(lid, src["links"])
                    self.assertEqual(dst["link"], lid)
                    self.assertEqual(src["type"], kind)
                    self.assertIn(dst["type"], (kind, "*"))
                for node in nodes.values():
                    for item in node.get("inputs", []):
                        if item.get("link") is not None:
                            self.assertIn(item["link"], links)
                    for item in node.get("outputs", []):
                        for lid in item.get("links") or []:
                            self.assertIn(lid, links)
                loader = next(node for node in nodes.values() if node["type"] == "LLMLoadDocuments")
                self.assertEqual(loader["inputs"][0]["name"], "file_path")
                self.assertEqual(loader["outputs"][0]["name"], "files")
                for node in nodes.values():
                    if node["type"] == "LLMGenerate":
                        self.assertIn("files", [item["name"] for item in node["inputs"]])
                if "rag" not in name:
                    self.assertNotIn("LLMRagConfig", [node["type"] for node in nodes.values()])
                self.assertNotRegex(raw, r'(?i)[a-z]:\\\\|/home/|/Users/|sk-[A-Za-z0-9]{12,}')
