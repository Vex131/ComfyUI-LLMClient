import io
import unittest
from PIL import Image

from services.retrieval.scenes import select_scene_frames


def picture(color):
    output = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(output, format="PNG")
    return output.getvalue()


class SceneSelectionTests(unittest.TestCase):
    def test_sparse_visual_transition_precedes_static_neighbors(self):
        frames = [(float(i), picture("red" if i < 7 else "blue")) for i in range(10)]
        selected, coverage = select_scene_frames(frames, 2)
        self.assertEqual([stamp for stamp, _ in selected], [0.0, 7.0])
        self.assertFalse(coverage["complete"])
        self.assertEqual(coverage["sampled_transitions"], [7.0])

    def test_dense_changes_and_static_coverage_are_bounded_deterministic(self):
        frames = [(float(i), picture("red" if i % 2 else "blue")) for i in range(12)]
        result = select_scene_frames(frames, 3)
        self.assertEqual(result, select_scene_frames(frames, 3))
        self.assertEqual(len(result[0]), 3)
        self.assertGreater(result[1]["omitted_sampled_transitions"], 0)
        static, coverage = select_scene_frames([(float(i), picture("red")) for i in range(12)], 3)
        self.assertEqual([stamp for stamp, _ in static], [0.0, 5.0, 11.0])
        self.assertEqual(coverage["sampled_transitions"], [])

    def test_invalid_timestamps_and_empty_coverage(self):
        with self.assertRaises(ValueError):
            select_scene_frames([(float("nan"), picture("red"))], 1)
        frames, coverage = select_scene_frames([], 1)
        self.assertEqual(frames, [])
        self.assertFalse(coverage["complete"])
