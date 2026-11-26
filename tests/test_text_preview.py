import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


def load_module():
    class Output:
        def __init__(self, *args, ui=None):
            self.args, self.ui = args, ui
    io = types.SimpleNamespace(ComfyNode=object, NodeOutput=Output)
    latest = types.ModuleType("comfy_api.latest")
    latest.io = io
    spec = importlib.util.spec_from_file_location("preview_test", Path(__file__).parents[1] / "nodes/text_preview.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"comfy_api": types.ModuleType("comfy_api"), "comfy_api.latest": latest}):
        spec.loader.exec_module(module)
    return module


class PreviewTests(unittest.TestCase):
    def test_passthrough_and_metadata(self):
        node = load_module().LLMTextPreview
        for text in ("", "plain\n", '{"hello": "world"}', "# Markdown\n😀", "a\ud800b"):
            with self.subTest(text=repr(text)):
                output = node.execute(text)
                self.assertIs(output.args[0], text)
                data = output.ui["llm_text_preview"][0]
                safe = text.replace("\ud800", "\ufffd")
                self.assertEqual(data["text"], safe)
                self.assertEqual(data["codepoints"], len(text))
                self.assertEqual(data["bytes"], len(safe.encode("utf-8")))
                self.assertEqual(data["lines"], text.count("\n") + bool(text))
                self.assertFalse(data["truncated"])
                json.dumps(data, ensure_ascii=False).encode("utf-8")

    def test_limit_is_valid_prefix_and_metadata_is_complete(self):
        module = load_module()
        text = "x" * (module.UI_LIMIT - 1) + "😀\nend"
        output = module.LLMTextPreview.execute(text)
        self.assertIs(output.args[0], text)
        data = output.ui["llm_text_preview"][0]
        self.assertEqual(data["text"], "x" * (module.UI_LIMIT - 1))
        self.assertEqual(data["bytes"], len(text.encode("utf-8")))
        self.assertEqual(data["codepoints"], len(text))
        self.assertEqual(data["lines"], 2)
        self.assertTrue(data["truncated"])

    def test_escaped_wire_payload_is_bounded(self):
        module = load_module()
        data = module.preview_data("\x00" * (module.UI_LIMIT + 1))
        self.assertEqual(len(data["text"].encode("utf-8")), module.UI_LIMIT)
        self.assertTrue(data["truncated"])
        # A JSON escape may take six ASCII bytes per retained byte plus metadata.
        self.assertLessEqual(len(json.dumps(data).encode("utf-8")), 6 * module.UI_LIMIT + 512)


if __name__ == "__main__":
    unittest.main()
