"""Expanded tensor workloads cross historical cumulative scan ceilings."""

from fractions import Fraction
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", str(Path.home() / "ComfyUI")))
import torch
from comfy_api.latest._input_impl.video_types import VideoFromComponents
from comfy_api.latest._util import VideoComponents
from services import video
from services.video import prepare_video

# Regression workload sizes; no corresponding runtime ceilings.
MAX_DECODED_FRAMES = 32768
MAX_DECODED_PIXELS = 64_000_000_000
from services.video_config import VideoSettings


def expanded(count, width, height):
    frame = torch.zeros((1, height, width, 1))
    return VideoFromComponents(VideoComponents(
        images=frame.expand(count, -1, -1, -1), frame_rate=Fraction(30)))


class FinalVideoBoundaryTests(unittest.TestCase):
    def test_actual_frame_scan_ceiling_not_selected_count(self):
        settings = VideoSettings(sampling="uniform_count", target_frames=2, remove_duplicates=False,
                                 max_megapixels=.004096)
        accepted = prepare_video(expanded(MAX_DECODED_FRAMES + 1, 1, 1), settings)
        self.assertEqual(accepted.source_count, MAX_DECODED_FRAMES + 1)
        self.assertEqual(accepted.decoded_frames, 2)
        self.assertEqual(accepted.frame_count, 2)

    def test_actual_pixel_scan_ceiling_despite_small_transport(self):
        width, height = 3840, 2160
        count = MAX_DECODED_PIXELS // (width * height)
        self.assertEqual(count, 7716)
        source = expanded(count + 1, width, height)
        from comfy_api.latest._input_impl.video_types import VideoFromFile, VideoFromList
        chunks = video._inspect(source, (VideoFromFile, VideoFromComponents, VideoFromList), None)
        stats = [0, 0]
        for _ in video._iter_frames(chunks, 0, chunks[0]["duration"], stats, None):
            pass
        self.assertGreater(stats[1], MAX_DECODED_PIXELS)
        with patch("services.media_resources.available_memory", return_value=100):
            with self.assertRaisesRegex(ValueError, "resource exhaustion"):
                video._dimensions(width, height)


if __name__ == "__main__":
    unittest.main()
