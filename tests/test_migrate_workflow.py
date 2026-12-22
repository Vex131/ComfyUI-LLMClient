"""Regression tests for the 0.1.0 -> 1.0.0 workflow migration tool.

Fixtures reproduce the 0.1.0 saved shapes (verified against the published
0.1.0 registry archive) and the current editor save shape (taken from
example_workflows/01-basic.json).
"""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tools" / "migrate_workflow.py"
BASIC = ROOT / "example_workflows" / "01-basic.json"


def load_migrator():
    spec = importlib.util.spec_from_file_location("migrate_workflow", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def current_generate_reference():
    data = json.loads(BASIC.read_text(encoding="utf-8"))
    return next(node for node in data["nodes"] if node["type"] == "LLMGenerate")


def widget_entry(name, type_):
    return {"localized_name": name, "name": name, "type": type_,
            "widget": {"name": name}, "link": None}


def ui_workflow():
    """A 0.1.0-era editor workflow: provider, chat, model config, unload."""
    return {
        "revision": 0,
        "last_node_id": 6,
        "last_link_id": 6,
        "nodes": [
            {
                "id": 1, "type": "LLMProvider", "pos": [30, 250], "size": [270, 130],
                "flags": {}, "order": 1, "mode": 0,
                "inputs": [
                    widget_entry("base_url", "STRING"),
                    widget_entry("api_key", "STRING"),
                    widget_entry("model", "COMBO"),
                ],
                "outputs": [
                    {"localized_name": "model", "name": "model", "type": "LLM_PROVIDER", "links": [1, 6]},
                    {"localized_name": "info", "name": "info", "type": "STRING", "links": [2]},
                ],
                "properties": {"cnr_id": "comfyui-llmclient"},
                "widgets_values": ["http://x/v1", "secret-key", "m1", "Test Connection"],
                "widgets_values_named": {
                    "base_url": "http://x/v1", "api_key": "secret-key",
                    "model": "m1", "test_connection": "Test Connection",
                },
            },
            {
                "id": 2, "type": "LLMChat", "pos": [520, 250], "size": [400, 400],
                "flags": {}, "order": 2, "mode": 0,
                "inputs": [
                    {"localized_name": "model", "name": "model", "type": "LLM_PROVIDER", "link": 1},
                    widget_entry("system_prompt", "STRING"),
                    widget_entry("prompt", "STRING"),
                    {"localized_name": "model_config", "name": "model_config", "type": "LLM_MODEL_CONFIG",
                     "shape": 7, "link": 3},
                    {"localized_name": "image", "name": "image", "type": "IMAGE", "shape": 7, "link": None},
                    widget_entry("vision", "COMBO"),
                    widget_entry("seed", "INT"),
                ],
                "outputs": [
                    {"localized_name": "output", "name": "output", "type": "STRING", "links": [5]},
                    {"localized_name": "reasoning", "name": "reasoning", "type": "STRING", "links": None},
                ],
                "properties": {"cnr_id": "comfyui-llmclient"},
                "widgets_values": ["be kind", "hello", "auto", -1, "randomize"],
                "widgets_values_named": {
                    "system_prompt": "be kind", "prompt": "hello", "vision": "auto",
                    "seed": -1, "control_after_generate": "randomize",
                },
            },
            {
                "id": 3, "type": "LLMModelConfig", "pos": [300, 250], "size": [280, 200],
                "flags": {}, "order": 0, "mode": 0,
                "inputs": [],
                "outputs": [
                    {"localized_name": "model_config", "name": "model_config",
                     "type": "LLM_MODEL_CONFIG", "links": [3]},
                ],
                "properties": {"cnr_id": "comfyui-llmclient"},
                "widgets_values": [0.7, -1, -1, 256, "high"],
                "widgets_values_named": {
                    "temperature": 0.7, "top_p": -1, "top_k": -1,
                    "max_tokens": 256, "reasoning_effort": "high",
                },
            },
            {
                "id": 4, "type": "LLMUnload", "pos": [520, 700], "size": [280, 100],
                "flags": {}, "order": 3, "mode": 0,
                "inputs": [
                    {"localized_name": "model", "name": "model", "type": "LLM_PROVIDER", "link": 6},
                    widget_entry("mode", "COMBO"),
                ],
                "outputs": [
                    {"localized_name": "status", "name": "status", "type": "STRING", "links": None},
                ],
                "properties": {"cnr_id": "comfyui-llmclient"},
                "widgets_values": ["wake_up"],
                "widgets_values_named": {"mode": "wake_up"},
            },
            {
                "id": 5, "type": "ShowText", "pos": [1000, 250], "size": [300, 100],
                "flags": {}, "order": 4, "mode": 0,
                "inputs": [{"localized_name": "text", "name": "text", "type": "STRING", "link": 5}],
                "outputs": [], "properties": {}, "widgets_values": [""],
            },
            {
                "id": 6, "type": "ShowText", "pos": [1000, 400], "size": [300, 100],
                "flags": {}, "order": 5, "mode": 0,
                "inputs": [{"localized_name": "text", "name": "text", "type": "STRING", "link": 2}],
                "outputs": [], "properties": {}, "widgets_values": [""],
            },
        ],
        "links": [
            [1, 1, 0, 2, 0, "LLM_PROVIDER"],
            [2, 1, 1, 6, 0, "STRING"],
            [3, 3, 0, 2, 3, "LLM_MODEL_CONFIG"],
            [5, 2, 0, 5, 0, "STRING"],
            [6, 1, 0, 4, 0, "LLM_PROVIDER"],
        ],
        "groups": [],
        "config": {},
        "extra": {},
        "version": 0.4,
    }


def node_by_id(data, node_id):
    return next(node for node in data["nodes"] if node["id"] == node_id)


def input_by_name(node, name):
    return next(entry for entry in node["inputs"] if entry["name"] == name)


class MigrateUiTests(unittest.TestCase):
    def setUp(self):
        self.m = load_migrator()
        self.data = ui_workflow()
        self.new, self.report, self.changed = self.m.migrate_ui_workflow(self.data)
        self.text = "\n".join(self.report)

    def test_changed_flag(self):
        self.assertTrue(self.changed)

    def test_chat_becomes_generate_with_current_saved_shape(self):
        chat = node_by_id(self.new, 2)
        self.assertEqual(chat["type"], "LLMGenerate")
        reference = current_generate_reference()
        self.assertEqual([entry["name"] for entry in chat["inputs"]],
                         [entry["name"] for entry in reference["inputs"]])
        self.assertEqual([bool(entry.get("widget")) for entry in chat["inputs"]],
                         [bool(entry.get("widget")) for entry in reference["inputs"]])
        self.assertEqual(sorted(chat["widgets_values_named"]),
                         sorted(reference["widgets_values_named"]))
        self.assertEqual(len(chat["widgets_values"]), len(reference["widgets_values"]))

    def test_chat_widgets_carry_over(self):
        chat = node_by_id(self.new, 2)
        self.assertEqual(chat["widgets_values"],
                         ["be kind", "hello", "default", -1, "randomize",
                          "text", "", "auto", 1, False, "", True])
        self.assertEqual(chat["widgets_values_named"]["system_prompt"], "be kind")
        self.assertEqual(chat["widgets_values_named"]["prompt"], "hello")
        self.assertEqual(chat["widgets_values_named"]["seed"], -1)

    def test_chat_links_preserved(self):
        chat = node_by_id(self.new, 2)
        self.assertEqual(input_by_name(chat, "model")["link"], 1)
        self.assertEqual(input_by_name(chat, "model_config")["link"], 3)
        self.assertIsNone(input_by_name(chat, "image")["link"])
        outputs = {entry["name"]: entry for entry in chat["outputs"]}
        self.assertEqual(outputs["output"]["links"], [5])
        self.assertIsNone(outputs["reasoning"]["links"])
        self.assertIsNone(outputs["session"]["links"])
        self.assertIsNone(outputs["stats"]["links"])
        # downstream link still resolves
        self.assertEqual(input_by_name(node_by_id(self.new, 5), "text")["link"], 5)
        self.assertIn([5, 2, 0, 5, 0, "STRING"], self.new["links"])

    def test_provider_normalized_and_key_reported(self):
        provider = node_by_id(self.new, 1)
        self.assertEqual([entry["name"] for entry in provider["inputs"]], ["base_url", "model"])
        self.assertEqual(provider["widgets_values"],
                         ["http://x/v1", "m1", "Test Connection", "Manage API Keys"])
        self.assertNotIn("api_key", provider["widgets_values_named"])
        self.assertEqual([entry["name"] for entry in provider["outputs"]], ["model"])
        self.assertEqual(provider["outputs"][0]["links"], [1, 6])
        self.assertIn("API key", self.text)

    def test_provider_info_output_links_removed(self):
        self.assertNotIn([2, 1, 1, 6, 0, "STRING"], self.new["links"])
        self.assertIsNone(input_by_name(node_by_id(self.new, 6), "text")["link"])
        self.assertIn('"info"', self.text)

    def test_unload_wake_up_replaced(self):
        unload = node_by_id(self.new, 4)
        self.assertEqual([entry["name"] for entry in unload["inputs"]], ["model", "text", "mode"])
        self.assertEqual(input_by_name(unload, "model")["link"], 6)
        self.assertIsNone(input_by_name(unload, "text")["link"])
        self.assertEqual(unload["widgets_values"], ["release_all"])
        self.assertEqual(unload["widgets_values_named"], {"mode": "release_all"})
        self.assertIn("wake_up", self.text)

    def test_model_config_untouched_but_reasoning_reported(self):
        config = node_by_id(self.new, 3)
        self.assertEqual(config["widgets_values"], [0.7, -1, -1, 256, "high"])
        self.assertEqual(config["type"], "LLMModelConfig")
        self.assertIn("reasoning_effort", self.text)

    def test_positional_only_workflow_still_migrates(self):
        data = ui_workflow()
        for node in data["nodes"]:
            node.pop("widgets_values_named", None)
        node_by_id(data, 2)["widgets_values"] = ["be kind", "hello", "auto", -1]
        new, report, changed = self.m.migrate_ui_workflow(data)
        self.assertTrue(changed)
        chat = node_by_id(new, 2)
        self.assertEqual(chat["type"], "LLMGenerate")
        self.assertEqual(chat["widgets_values_named"]["system_prompt"], "be kind")
        self.assertEqual(chat["widgets_values_named"]["prompt"], "hello")
        self.assertEqual(chat["widgets_values_named"]["seed"], -1)
        provider = node_by_id(new, 1)
        self.assertEqual(provider["widgets_values_named"]["base_url"], "http://x/v1")
        self.assertEqual(provider["widgets_values_named"]["model"], "m1")
        self.assertNotIn("api_key", provider["widgets_values_named"])

    def test_vision_override_reported_when_set(self):
        data = ui_workflow()
        chat = node_by_id(data, 2)
        chat["widgets_values_named"]["vision"] = "yes"
        chat["widgets_values"][2] = "yes"
        _, report, _ = self.m.migrate_ui_workflow(data)
        self.assertIn("vision", "\n".join(report))

    def test_intermediate_era_chat_left_untouched(self):
        data = ui_workflow()
        chat = node_by_id(data, 2)
        chat["inputs"].append({"localized_name": "memory", "name": "memory",
                               "type": "BOOLEAN", "widget": {"name": "memory"}, "link": None})
        chat["widgets_values"].append(False)
        new, report, _ = self.m.migrate_ui_workflow(data)
        untouched = node_by_id(new, 2)
        self.assertEqual(untouched["type"], "LLMChat")
        self.assertIn("left untouched", "\n".join(report))

    def test_rerun_on_migrated_file_is_quiet(self):
        _, report, changed = self.m.migrate_ui_workflow(self.new)
        self.assertFalse(changed)
        # Only the deliberate Model Config reminder may remain; Chat, Provider
        # and Unload are recognized as already migrated.
        self.assertEqual(len(report), 1)
        self.assertIn("reasoning_effort", report[0])


class MigrateApiTests(unittest.TestCase):
    def setUp(self):
        self.m = load_migrator()

    def api_workflow(self):
        return {"prompt": {
            "1": {"class_type": "LLMProvider",
                  "inputs": {"base_url": "http://x/v1", "api_key": "secret", "model": "m1"}},
            "2": {"class_type": "LLMChat",
                  "inputs": {"model": ["1", 0], "system_prompt": "sys", "prompt": "hi",
                             "vision": "yes", "seed": -1}},
            "3": {"class_type": "LLMUnload", "inputs": {"model": ["1", 0], "mode": "wake_up"}},
            "4": {"class_type": "LLMModelConfig",
                  "inputs": {"temperature": 0.7, "reasoning_effort": "high"}},
            "5": {"class_type": "ShowText", "inputs": {"text": ["2", 0]}},
            "6": {"class_type": "ShowText", "inputs": {"text": ["1", 1]}},
        }}

    def test_api_conversion(self):
        data = self.api_workflow()
        new, report, changed = self.m.convert(data)
        text = "\n".join(report)
        self.assertTrue(changed)
        prompt = new["prompt"]
        self.assertEqual(prompt["2"]["class_type"], "LLMGenerate")
        self.assertNotIn("vision", prompt["2"]["inputs"])
        self.assertEqual(prompt["2"]["inputs"]["prompt"], "hi")
        self.assertNotIn("api_key", prompt["1"]["inputs"])
        self.assertEqual(prompt["3"]["inputs"]["mode"], "release_all")
        self.assertEqual(prompt["6"]["inputs"], {})
        self.assertEqual(prompt["5"]["inputs"], {"text": ["2", 0]})
        self.assertIn("vision", text)
        self.assertIn("API key", text)
        self.assertIn("wake_up", text)
        self.assertIn("info", text)
        self.assertIn("reasoning_effort", text)

    def test_bare_prompt_mapping_detected(self):
        data = self.api_workflow()["prompt"]
        new, report, changed = self.m.convert(data)
        self.assertTrue(changed)
        self.assertEqual(new["2"]["class_type"], "LLMGenerate")


class CliTests(unittest.TestCase):
    def setUp(self):
        self.m = load_migrator()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "old.json"
        self.original = json.dumps(ui_workflow())
        self.path.write_text(self.original, encoding="utf-8")

    def run_main(self, *args):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = self.m.main(list(args))
        return code, buffer.getvalue()

    def test_default_writes_sibling_file(self):
        code, out = self.run_main(str(self.path))
        self.assertEqual(code, 0)
        target = Path(self.tmp.name) / "old.migrated.json"
        self.assertTrue(target.exists())
        data = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(node_by_id(data, 2)["type"], "LLMGenerate")
        self.assertEqual(self.path.read_text(encoding="utf-8"), self.original)
        self.assertIn("wrote", out)

    def test_check_writes_nothing(self):
        code, out = self.run_main(str(self.path), "--check")
        self.assertEqual(code, 0)
        self.assertFalse((Path(self.tmp.name) / "old.migrated.json").exists())
        self.assertIn("check only", out)

    def test_in_place_backs_up(self):
        code, _ = self.run_main(str(self.path), "--in-place")
        self.assertEqual(code, 0)
        backup = Path(self.tmp.name) / "old.json.bak"
        self.assertEqual(backup.read_text(encoding="utf-8"), self.original)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(node_by_id(data, 2)["type"], "LLMGenerate")

    def test_missing_file_exits_two(self):
        code, out = self.run_main(str(Path(self.tmp.name) / "nope.json"))
        self.assertEqual(code, 2)
        self.assertIn("error", out)

    def test_unmigrated_workflow_reports_nothing(self):
        clean = json.loads(BASIC.read_text(encoding="utf-8"))
        path = Path(self.tmp.name) / "current.json"
        path.write_text(json.dumps(clean), encoding="utf-8")
        code, out = self.run_main(str(path))
        self.assertEqual(code, 0)
        self.assertIn("nothing to migrate", out)
        self.assertFalse((Path(self.tmp.name) / "current.migrated.json").exists())


if __name__ == "__main__":
    unittest.main()