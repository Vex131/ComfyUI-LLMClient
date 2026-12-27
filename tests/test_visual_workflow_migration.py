"""Explicit visual consolidation preserves known editor and API graph contracts."""
import copy
import ast
import json
import tempfile
import unittest
from pathlib import Path

from tools.migrate_workflow import VISUAL_PRESETS, convert_visual_rag, main


class VisualMigrationTests(unittest.TestCase):
    def fixture(self):
        return {"prompt": {
            "1": {"class_type": "LLMRagConfigV2", "inputs": {
                "image_rag": ["2", 0], "video_rag": ["3", 0],
                "document_rag": ["4", 0], "top_k": 7}},
            "2": {"class_type": "LLMImageRagConfig", "inputs": {}},
            "3": {"class_type": "LLMVideoRagConfig", "inputs": {}},
            "4": {"class_type": "LLMDocumentRagConfig", "inputs": {"device": "CPU"}},
            "5": {"class_type": "LLMAgentConfig", "inputs": {"rag_config": ["1", 0]}},
        }}

    def editor_fixture(self):
        def widget(name, type_, link=None):
            return {"name": name, "type": type_, "widget": {"name": name}, "link": link}

        def visual(identifier, type_, name, link_id):
            return {"id": identifier, "type": type_,
                    "inputs": [widget("visual_model", "STRING")],
                    "outputs": [{"name": name, "type": "LLM_" + name.upper() + "_CONFIG",
                                 "links": [link_id]}],
                    "widgets_values": ["openai/clip-vit-base-patch32"],
                    "widgets_values_named": {"visual_model": "openai/clip-vit-base-patch32"}}

        return {"last_node_id": 5, "last_link_id": 5, "nodes": [
            {"id": 1, "type": "LLMRagConfigV2", "pos": [500, 200],
             "inputs": [{"name": "document_rag", "link": 1},
                        {"name": "image_rag", "link": 2},
                        {"name": "video_rag", "link": 3},
                        {"name": "audio_rag", "link": 4},
                        widget("top_k", "INT")],
             "outputs": [{"name": "rag_config", "type": "LLM_RAG_CONFIG", "links": [5]}],
             "widgets_values": [7], "widgets_values_named": {"top_k": 7},
             "properties": {"Node name for S&R": "LLMRagConfigV2"}},
            visual(2, "LLMImageRagConfig", "image_rag", 2),
            visual(3, "LLMVideoRagConfig", "video_rag", 3),
            {"id": 4, "type": "LLMDocumentRagConfig",
             "inputs": [widget("device", "COMBO")],
             "outputs": [{"name": "document_rag", "links": [1]}],
             "widgets_values": ["CPU"], "widgets_values_named": {"device": "CPU"}},
            {"id": 5, "type": "LLMAudioRagConfig",
             "outputs": [{"name": "audio_rag", "links": [4]}]},
            {"id": 6, "type": "LLMAgentConfig", "inputs": [{"name": "rag_config", "link": 5}]},
        ], "links": [[1, 4, 0, 1, 0, "LLM_DOCUMENT_RAG_CONFIG"],
                     [2, 2, 0, 1, 1, "LLM_IMAGE_RAG_CONFIG"],
                     [3, 3, 0, 1, 2, "LLM_VIDEO_RAG_CONFIG"],
                     [4, 5, 0, 1, 3, "LLM_AUDIO_RAG_CONFIG"],
                     [5, 1, 0, 6, 0, "LLM_RAG_CONFIG"]]}

    def test_api_conversion_preserves_settings_and_inherited_device(self):
        source = self.fixture()
        before = copy.deepcopy(source)
        result, _, changed = convert_visual_rag(source)
        self.assertTrue(changed)
        self.assertEqual(source, before)
        prompt = result["prompt"]
        self.assertEqual(prompt["1"]["class_type"], "LLMRagConfigV3")
        self.assertEqual(prompt["1"]["inputs"]["top_k"], 7)
        self.assertEqual(prompt["5"], before["prompt"]["5"])
        visual = prompt[prompt["1"]["inputs"]["visual_rag"][0]]["inputs"]
        self.assertEqual(visual["device"], "CPU")
        self.assertTrue(visual["index_images"])
        self.assertTrue(visual["index_videos"])
        self.assertEqual(prompt["2"], before["prompt"]["2"])
        self.assertEqual(convert_visual_rag(result)[0], result)
        self.assertFalse(convert_visual_rag(result)[2])

    def test_unknown_or_conflicting_model_is_not_discarded(self):
        source = self.fixture()
        source["prompt"]["3"]["inputs"]["visual_model"] = "custom/profile"
        result, report, changed = convert_visual_rag(source)
        self.assertFalse(changed)
        self.assertEqual(result, source)
        self.assertIn("retained unchanged", report[0])
        self.assertIn("conflict", report[0])

    def test_known_preset_and_unknown_equal_custom(self):
        source = self.fixture()
        for key in ("2", "3"):
            source["prompt"][key]["inputs"]["visual_model"] = "google/siglip-base-patch16-224"
        converted, _, changed = convert_visual_rag(source)
        self.assertTrue(changed)
        visual_id = converted["prompt"]["1"]["inputs"]["visual_rag"][0]
        self.assertEqual(converted["prompt"][visual_id]["inputs"]["embedding_model"],
                         "SigLIP Base | ~203M params | ~816 MB download")
        for key in ("2", "3"):
            source["prompt"][key]["inputs"]["visual_model"] = "trusted/custom"
        converted, report, changed = convert_visual_rag(source)
        self.assertFalse(changed)
        self.assertEqual(source, converted)
        self.assertIn("custom or unknown", report[0])

    def test_preset_labels_match_registered_metadata(self):
        path = Path(__file__).resolve().parents[1] / "services/retrieval/models.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found = {}
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "ModelProfile":
                continue
            if not call.args or not isinstance(call.args[0], ast.Constant):
                continue
            model = call.args[0].value
            if model not in VISUAL_PRESETS:
                continue
            metadata = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
            found[model] = "{} | {} params | {} download".format(
                metadata["display_name"], metadata["parameters"], metadata["approximate_size"])
        self.assertEqual(VISUAL_PRESETS, found)

    def test_editor_conversion_preserves_links_widgets_and_original(self):
        source = self.editor_fixture()
        before = copy.deepcopy(source)
        converted, _, changed = convert_visual_rag(source)
        self.assertTrue(changed)
        self.assertEqual(source, before)
        nodes = {node["id"]: node for node in converted["nodes"]}
        coordinator = nodes[1]
        self.assertEqual(coordinator["type"], "LLMRagConfigV3")
        self.assertEqual([item["name"] for item in coordinator["inputs"]],
                         ["document_rag", "visual_rag", "audio_rag", "top_k"])
        self.assertEqual(coordinator["widgets_values_named"], {"top_k": 7})
        self.assertIn([4, 5, 0, 1, 2, "LLM_AUDIO_RAG_CONFIG"], converted["links"])
        self.assertIn([5, 1, 0, 6, 0, "LLM_RAG_CONFIG"], converted["links"])
        visual = next(node for node in converted["nodes"] if node["type"] == "LLMVisualRagConfig")
        self.assertEqual(visual["widgets_values"][1:], ["CPU", True, True, ""])
        new_link = coordinator["inputs"][1]["link"]
        self.assertIn([new_link, visual["id"], 0, 1, 1, "LLM_VISUAL_RAG_CONFIG"], converted["links"])
        self.assertEqual(nodes[2]["widgets_values"], before["nodes"][1]["widgets_values"])
        self.assertEqual(convert_visual_rag(converted), (converted, [], False))

    def test_editor_conflict_and_invalid_link_are_left_untouched(self):
        source = self.editor_fixture()
        source["nodes"][2]["widgets_values"][0] = "custom/profile"
        source["nodes"][2]["widgets_values_named"]["visual_model"] = "custom/profile"
        converted, report, changed = convert_visual_rag(source)
        self.assertFalse(changed)
        self.assertEqual(converted, source)
        self.assertIn("conflict", report[0])
        source = self.editor_fixture()
        source["links"][1][4] = 2
        converted, report, changed = convert_visual_rag(source)
        self.assertFalse(changed)
        self.assertEqual(converted, source)
        self.assertIn("inconsistent", report[0])

    def test_device_profile_conflicts_reported(self):
        for key, left, right in (("device", "CPU", "GPU"),
                                 ("execution_profile", "one", "two")):
            source = self.fixture()
            source["prompt"]["2"]["inputs"][key] = left
            source["prompt"]["3"]["inputs"][key] = right
            result, report, changed = convert_visual_rag(source)
            self.assertFalse(changed)
            self.assertEqual(result, source)
            self.assertIn(key + " conflict", report[0])

    def test_published_modular_examples_use_current_nodes_and_valid_links(self):
        root = Path(__file__).resolve().parents[1] / "examples"
        for name in ("mixed-media-rag.json", "video-audio-rag.json",
                     "modular-document-rag.json", "persistent-rag.json"):
            with self.subTest(name=name):
                prompt = json.loads((root / "api" / name).read_text(encoding="utf-8"))["prompt"]
                coordinators = [node for node in prompt.values() if node["class_type"] == "LLMRagConfigV3"]
                self.assertEqual(len(coordinators), 1)
                for node in prompt.values():
                    self.assertNotIn(node["class_type"], {
                        "LLMRagConfigV2", "LLMImageRagConfig", "LLMVideoRagConfig", "LLMAudioRagConfig"})
                    for value in node.get("inputs", {}).values():
                        if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                            self.assertIn(value[0], prompt)
                for node in prompt.values():
                    if node["class_type"] == "LLMVisualRagConfig":
                        self.assertIn(node["inputs"]["embedding_model"], VISUAL_PRESETS.values())
        editor = json.loads((root / "advanced" / "llm-agent-rag-starter.json").read_text(encoding="utf-8"))
        nodes = {node["id"]: node for node in editor["nodes"]}
        coordinator = next(node for node in nodes.values() if node["type"] == "LLMRagConfigV3")
        doc_input = next(item for item in coordinator["inputs"] if item["name"] == "document_rag")
        edge = next(link for link in editor["links"] if link[0] == doc_input["link"])
        self.assertEqual(nodes[edge[1]]["type"], "LLMDocumentRagConfig")
        self.assertEqual(edge[3:5], [coordinator["id"], 0])

    def test_cli_preserves_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "workflow.json"
            original = json.dumps(self.fixture()).encode()
            path.write_bytes(original)
            self.assertEqual(main([str(path), "--visual-rag"]), 0)
            self.assertEqual(path.read_bytes(), original)
            self.assertTrue(path.with_name("workflow.migrated.json").is_file())
            target = path.with_name("workflow.migrated.json")
            target.write_text("owner output", encoding="utf-8")
            self.assertEqual(main([str(path), "--visual-rag"]), 2)
            self.assertEqual(target.read_text(encoding="utf-8"), "owner output")
            self.assertEqual(path.read_bytes(), original)

    def test_cli_editor_single_modality(self):
        source = self.editor_fixture()
        source["nodes"][0]["inputs"][2]["link"] = None
        source["nodes"][2]["outputs"][0]["links"] = None
        source["links"] = [edge for edge in source["links"] if edge[0] != 3]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "workflow.json"
            original = json.dumps(source).encode()
            path.write_bytes(original)
            self.assertEqual(main([str(path), "--visual-rag"]), 0)
            self.assertEqual(path.read_bytes(), original)
            converted = json.loads(path.with_name("workflow.migrated.json").read_text(encoding="utf-8"))
            visual = next(node for node in converted["nodes"] if node["type"] == "LLMVisualRagConfig")
            self.assertEqual(visual["widgets_values"][1:], ["CPU", True, False, ""])


if __name__ == "__main__":
    unittest.main()
