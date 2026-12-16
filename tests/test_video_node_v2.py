"""Video node schema and resolver-boundary compatibility."""
import unittest
from unittest.mock import patch

from tests.test_timeouts import load_nodes


class VideoNodeV2Tests(unittest.TestCase):
    def test_schema_and_resolver_payloads(self):
        module = load_nodes()["video_config"]
        node = module.LLMVideoConfig
        schema = node.define_schema()
        fields = {field.name: field for field in schema.inputs}
        self.assertEqual(schema.node_id, "LLMVideoConfig")
        self.assertEqual(fields["sampling"].default, "smart_adaptive")
        self.assertEqual(fields["context_overflow"].default, "reduce_frames")
        self.assertEqual(fields["max_resolution"].min, 0)
        self.assertNotIn("max_frames", fields)
        self.assertNotIn("config_version", fields)
        self.assertEqual(schema.outputs[0].name, "video_config")
        self.assertIn("semantic location", fields["scene_sensitivity"].tooltip)
        self.assertIn("accumulated apparent movement", fields["motion_sensitivity"].tooltip)
        self.assertIn("novelty and quality", fields["sampling"].tooltip)
        self.assertIn("off for temporal", fields["remove_duplicates"].tooltip)
        self.assertIn("not exact tokenizer counts", fields["context_overflow"].tooltip)

        class Resolved:
            def __init__(self, value):
                self.value = value

            def as_dict(self):
                return self.value

        with patch.object(module, "resolve_video_config", side_effect=Resolved):
            fresh = node.execute()[0]
            self.assertNotIn("config_version", fresh)
            self.assertNotIn("max_frames", fresh)
            self.assertIsNone(fresh["remove_duplicates"])
            self.assertIsNone(node.execute(sampling="fixed_fps")[0]["remove_duplicates"])
            current = node.execute(mode="native", sampling="fixed_fps")[0]
            self.assertEqual(current["mode"], "native")
            with self.assertRaises(TypeError):
                node.execute(max_frames=7)


if __name__ == "__main__":
    unittest.main()
