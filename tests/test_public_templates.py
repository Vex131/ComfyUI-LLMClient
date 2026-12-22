"""Static contract checks for the public ComfyUI editor templates."""
import json
import unittest
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "example_workflows"
NAMES = (
    "01-basic.json", "02-prompt-generator.json", "03-image-caption.json",
    "04-structured-prompts.json", "05-session-chain.json",
    "06-render-review-refine.json", "07-direct-files.json",
    "08-agent-inspection.json", "09-agent-rag.json", "10-sampled-video.json",
)


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def edges(graph):
    nodes = {n["id"]: n for n in graph["nodes"]}
    return {(nodes[s]["type"], nodes[s]["outputs"][o]["name"],
             nodes[t]["type"], nodes[t]["inputs"][i]["name"])
            for _, s, o, t, i, _ in graph["links"]}


class PublicTemplateTests(unittest.TestCase):
    def test_saved_node_rectangles_do_not_overlap(self):
        # Include the editor's 30px title strip above each saved node body.
        # No maintained public template intentionally overlays nodes.
        for name in NAMES:
            for left, right in combinations(read(name)["nodes"], 2):
                with self.subTest(name=name, nodes=(left["id"], right["id"])):
                    lx, ly = left["pos"]
                    lw, lh = left["size"]
                    rx, ry = right["pos"]
                    rw, rh = right["size"]
                    overlap_width = min(lx + lw, rx + rw) - max(lx, rx)
                    overlap_height = min(ly + lh, ry + rh) - max(ly - 30, ry - 30)
                    self.assertFalse(
                        overlap_width > 0 and overlap_height > 0,
                        f"Nodes {left['id']} and {right['id']} intersect "
                        f"by {overlap_width:g} × {overlap_height:g}",
                    )

    def test_graphs_and_links(self):
        self.assertEqual({p.name for p in ROOT.glob("*.json")}, set(NAMES))
        for name in NAMES:
            with self.subTest(name=name):
                raw = (ROOT / name).read_text(encoding="utf-8")
                graph = json.loads(raw)
                self.assertEqual(graph["version"], 0.4)
                nodes = {n["id"]: n for n in graph["nodes"]}
                self.assertEqual(len(nodes), len(graph["nodes"]))
                self.assertEqual(len({l[0] for l in graph["links"]}), len(graph["links"]))
                self.assertTrue(any(n["type"] == "Note" for n in nodes.values()))
                self.assertNotRegex(raw, r"(?i)[a-z]:\\\\|/home/|/Users/|sk-[A-Za-z0-9]{12,}")
                self.assertIn("http://127.0.0.1:8080/v1", raw)
                ids = set()
                for lid, source, output, target, slot, kind in graph["links"]:
                    ids.add(lid)
                    src = nodes[source]["outputs"][output]
                    dst = nodes[target]["inputs"][slot]
                    self.assertEqual(src["type"], kind)
                    self.assertIn(dst["type"], (kind, "*"))
                    self.assertIn(lid, src["links"])
                    self.assertEqual(dst["link"], lid)
                for node in nodes.values():
                    for item in node.get("inputs", []):
                        if item.get("link") is not None:
                            self.assertIn(item["link"], ids)
                    for item in node.get("outputs", []):
                        self.assertTrue(set(item.get("links") or []) <= ids)
                    if node["type"] == "LLMGenerate":
                        self.assertFalse(node["widgets_values_named"]["memory"])
                        self.assertEqual(node["widgets_values_named"]["sessions"], "")
                        values = node["widgets_values_named"]
                        if values["json_schema"]:
                            schema = json.loads(values["json_schema"])
                            self.assertEqual(schema["type"], "object")
                            self.assertEqual(set(schema["required"]), {"positive", "negative"})
                            self.assertEqual(schema["properties"]["positive"], {"type": "string"})
                            self.assertEqual(schema["properties"]["negative"], {"type": "string"})
                    self.assertNotIn(node["type"], {"LLMChat", "LLMAgent"})
                self.assertGreaterEqual(graph["last_link_id"], max(ids))
                self.assertGreaterEqual(graph["last_node_id"], max(nodes))

    def test_required_connections(self):
        required = {
            1: {("LLMProvider", "model", "LLMGenerate", "model"),
                ("LLMGenerate", "output", "LLMTextPreview", "text")},
            2: {("LLMGenerate", "output", "CLIPTextEncode", "text")},
            3: {("LoadImage", "IMAGE", "LLMGenerate", "image")},
            4: {("LLMGenerate", "output", "LLMTypedPatternExtract", "text_input"),
                ("LLMTypedPatternExtract", "string", "CLIPTextEncode", "text"),
                ("LLMTypedPatternExtract", "string_2", "CLIPTextEncode", "text")},
            5: {("LLMGenerate", "session", "LLMGenerate", "session")},
            6: {("VAEDecode", "IMAGE", "LLMGenerate", "image"),
                ("KSampler", "LATENT", "VAEDecode", "samples"),
                ("LLMGenerate", "session", "LLMGenerate", "session")},
            7: {("LLMLoadDocuments", "files", "LLMGenerate", "files")},
            8: {("LLMAgentConfig", "agent_config", "LLMGenerate", "agent_config")},
            9: {("LLMLoadDocuments", "files", "LLMGenerate", "files"),
                ("LLMRagConfig", "rag_config", "LLMAgentConfig", "rag_config")},
            10: {("LoadVideo", "VIDEO", "LLMGenerate", "video"),
                 ("LLMVideoConfig", "video_config", "LLMModelConfig", "video_config"),
                 ("LLMModelConfig", "model_config", "LLMGenerate", "model_config")},
        }
        for index, name in enumerate(NAMES, 1):
            with self.subTest(name=name):
                self.assertTrue(required[index] <= edges(read(name)))

    def test_review_graph_is_one_render_and_inherits_sessions(self):
        graph = read(NAMES[5])
        nodes = {n["id"]: n for n in graph["nodes"]}
        generate = [n for n in graph["nodes"] if n["type"] == "LLMGenerate"]
        self.assertEqual(len(generate), 3)
        self.assertEqual(sum(n["type"] == "KSampler" for n in nodes.values()), 1)
        session_links = [l for l in graph["links"]
                         if nodes[l[3]]["inputs"][l[4]]["name"] == "session"]
        self.assertEqual([(l[1], l[2], l[3]) for l in session_links],
                         [(generate[0]["id"], 2, generate[1]["id"]),
                          (generate[1]["id"], 2, generate[2]["id"])])
        extract = next(n for n in nodes.values() if n["type"] == "LLMTypedPatternExtract")
        self.assertEqual(extract["outputs"][0]["type"], "STRING")
        self.assertEqual(extract["outputs"][4]["type"], "STRING")
        self.assertEqual({l[2] for l in graph["links"] if l[1] == extract["id"]}, {0, 4})

    def test_agent_and_video_configuration(self):
        agent = next(n for n in read(NAMES[7])["nodes"] if n["type"] == "LLMAgentConfig")
        values = agent["widgets_values_named"]
        self.assertTrue(values["inspect_workflow_tool"])
        self.assertTrue(values["assets_tool"])
        self.assertFalse(values["web_tool"])
        self.assertFalse(values["allow_local_web"])
        generate = next(n for n in read(NAMES[7])["nodes"] if n["type"] == "LLMGenerate")
        prompts = generate["widgets_values_named"]
        self.assertEqual(generate["widgets_values"][0], prompts["system_prompt"])
        self.assertEqual(generate["widgets_values"][1], prompts["prompt"])
        self.assertIn("metadata", prompts["prompt"])
        self.assertIn("Search the installed assets", prompts["prompt"])
        self.assertIn("Do not download or render", prompts["prompt"])
        self.assertNotIn("MOSS", prompts["system_prompt"])
        config = next(n for n in read(NAMES[9])["nodes"] if n["type"] == "LLMVideoConfig")
        self.assertNotIn("config_version", config["widgets_values_named"])
        self.assertEqual(config["widgets_values_named"]["mode"], "auto")
        self.assertEqual(config["widgets_values_named"]["sampling"], "fixed_fps")
        self.assertEqual(config["widgets_values_named"]["context_overflow"], "reduce_frames")
        self.assertNotIn("max_frames", config["widgets_values_named"])
        self.assertEqual(config["widgets_values_named"]["end_time"], -1)

    def test_importable_video_v2_recipes(self):
        root = ROOT.parent / "examples" / "video" / "v2"
        expected = {
            "all-frames.json": ("all_frames", "error"),
            "sparse-interval.json": ("fixed_fps", "reduce_frames"),
            "fixed-fps.json": ("fixed_fps", "error"),
            "uniform-count.json": ("uniform_count", "reduce_frames"),
            "resolution-reduction.json": ("all_frames", "reduce_resolution"),
            "balanced-overflow.json": ("fixed_fps", "balanced"),
        }
        self.assertEqual({path.name for path in root.glob("*.json")}, set(expected))
        for name, (sampling, overflow) in expected.items():
            with self.subTest(recipe=name):
                graph = json.loads((root / name).read_text(encoding="utf-8"))
                nodes = {node["id"]: node for node in graph["nodes"]}
                config = next(node for node in nodes.values() if node["type"] == "LLMVideoConfig")
                values = config["widgets_values_named"]
                self.assertNotIn("config_version", values)
                self.assertEqual(values["sampling"], sampling)
                self.assertEqual(values["context_overflow"], overflow)
                self.assertNotIn("max_frames", values)
                self.assertFalse(values["remove_duplicates"])
                self.assertEqual(values["sampling_unit"], "interval_seconds" if name == "sparse-interval.json" else "fps")
                self.assertIn(("LLMVideoConfig", "video_config", "LLMModelConfig", "video_config"),
                              edges(graph))

    def test_video_v2_recipe_rectangles_do_not_overlap(self):
        root = ROOT.parent / "examples" / "video" / "v2"
        for path in root.glob("*.json"):
            graph = json.loads(path.read_text(encoding="utf-8"))
            for left, right in combinations(graph["nodes"], 2):
                with self.subTest(recipe=path.name, nodes=(left["id"], right["id"])):
                    lx, ly = left["pos"]
                    lw, lh = left["size"]
                    rx, ry = right["pos"]
                    rw, rh = right["size"]
                    self.assertFalse(min(lx + lw, rx + rw) > max(lx, rx)
                                     and min(ly + lh, ry + rh) > max(ly - 30, ry - 30))

    def test_temporary_session_system_instruction_inheritance(self):
        stages = [n for n in read(NAMES[4])["nodes"] if n["type"] == "LLMGenerate"]
        self.assertEqual(len(stages), 2)
        self.assertTrue(stages[0]["widgets_values_named"]["system_prompt"])
        self.assertEqual(stages[1]["widgets_values_named"]["system_prompt"], "")
        self.assertNotEqual(stages[0]["widgets_values_named"]["prompt"],
                            stages[1]["widgets_values_named"]["prompt"])

    def test_api_recipes_are_not_discovered_as_editor_templates(self):
        examples = ROOT.parent / "examples"
        self.assertEqual(list(examples.glob("*.json")), [])
        recipes = sorted((examples / "api").glob("*.json"))
        self.assertEqual(len(recipes), 14)
        for path in recipes:
            with self.subTest(recipe=path.name):
                self.assertIsInstance(json.loads(path.read_text(encoding="utf-8"))["prompt"], dict)


if __name__ == "__main__":
    unittest.main()
