"""Actual unchanged scan ceilings with bounded expanded tensor fixtures."""

from fractions import Fraction
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", str(Path.home() / "ComfyUI")))
import torch
from comfy_api.latest._input_impl.video_types import VideoFromComponents
from comfy_api.latest._util import VideoComponents
from services.video import prepare_video, MAX_DECODED_FRAMES, MAX_DECODED_PIXELS
from services.video_config import VideoSettings


def expanded(count, width, height):
    frame = torch.zeros((1, height, width, 1))
    return VideoFromComponents(VideoComponents(
        images=frame.expand(count, -1, -1, -1), frame_rate=Fraction(30)))


class FinalVideoBoundaryTests(unittest.TestCase):
    def test_actual_frame_scan_ceiling_not_selected_count(self):
        settings = VideoSettings(max_frames=2, max_resolution=64)
        accepted = prepare_video(expanded(MAX_DECODED_FRAMES, 1, 1), settings)
        self.assertEqual(accepted.decoded_frames, 32768)
        self.assertEqual(accepted.frame_count, 2)
        with self.assertRaisesRegex(ValueError, "frame scan work limit"):
            prepare_video(expanded(MAX_DECODED_FRAMES + 1, 1, 1), settings)

    def test_actual_pixel_scan_ceiling_despite_small_transport(self):
        width, height = 3840, 2160
        count = MAX_DECODED_PIXELS // (width * height)
        self.assertEqual(count, 7716)
        settings = VideoSettings(max_frames=2, max_resolution=64)
        accepted = prepare_video(expanded(count, width, height), settings)
        self.assertEqual(accepted.decoded_pixels, count * width * height)
        self.assertEqual(accepted.frames[-1].transmitted_dimensions, (64, 36))
        with self.assertRaisesRegex(ValueError, "frame scan work limit"):
            prepare_video(expanded(count + 1, width, height), settings)


if __name__ == "__main__":
    unittest.main()
