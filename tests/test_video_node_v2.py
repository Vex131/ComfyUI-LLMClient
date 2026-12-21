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
        self.assertEqual(fields["sampling"].default, "fixed_fps")
        self.assertEqual(fields["context_overflow"].default, "reduce_frames")
        self.assertNotIn("device", fields)
        order = list(fields)
        self.assertEqual(order[order.index("context_overflow") + 1], "max_megapixels")
        self.assertEqual(fields["max_megapixels"].min, 0)
        self.assertNotIn("max_frames", fields)
        self.assertNotIn("config_version", fields)
        self.assertEqual(schema.outputs[0].name, "video_config")
        self.assertEqual(fields["sampling"].options, ["all_frames", "fixed_fps", "uniform_count"])
        self.assertTrue({"scene_sensitivity", "motion_sensitivity", "minimum_fps", "maximum_fps"}.isdisjoint(fields))
        self.assertIn("0.1 fps and a 10-second interval request the same rate", fields["sampling_unit"].tooltip)
        self.assertIn("May miss slow or subtle movement", fields["remove_duplicates"].tooltip)
        self.assertIn("not generic estimates", fields["context_overflow"].tooltip)

        class Resolved:
            def __init__(self, value):
                self.value = value

            def as_dict(self):
                return self.value

        with patch.object(module, "resolve_video_config", side_effect=Resolved):
            fresh = node.execute()[0]
            self.assertNotIn("config_version", fresh)
            self.assertNotIn("max_frames", fresh)
            self.assertFalse(fresh["remove_duplicates"])
            self.assertNotIn("device", fresh)
            self.assertFalse(node.execute(sampling="fixed_fps")[0]["remove_duplicates"])
            current = node.execute(mode="native", sampling="fixed_fps")[0]
            self.assertEqual(current["mode"], "native")
            with self.assertRaises(TypeError):
                node.execute(max_frames=7)


if __name__ == "__main__":
    unittest.main()
