import io
import unittest
import os
import sys
from types import SimpleNamespace
from fractions import Fraction
from unittest.mock import patch

import numpy as np
from PIL import Image

from services import video
from services.video_config import DEFAULT_SETTINGS, resolve_video_config


class VideoResourceV2Tests(unittest.TestCase):
    def test_reduction_uses_timeline_not_frame_index(self):
        sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
        from comfy_api.latest._input_impl.video_types import VideoFromList
        from tests.test_video_preparation import tensor_video
        source = VideoFromList([tensor_video(100, 100), tensor_video(10, 1)])
        result = video.prepare_video(source, dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames"),
                                     available_frames=3)
        self.assertEqual([frame.timestamp for frame in result.frames], [0., 5., 10.])

    def test_inactive_sensitivity_does_not_change_selection_or_scene_count(self):
        source = self._tiny_source()
        base = DEFAULT_SETTINGS.as_dict()
        for method, inactive in (("adaptive_motion", "scene_sensitivity"),
                                 ("scene_detection", "motion_sensitivity")):
            with self.subTest(method=method):
                first = video.prepare_video(source, dict(base, sampling=method, **{inactive: 0.0}),
                                            available_frames=1)
                second = video.prepare_video(source, dict(base, sampling=method, **{inactive: float("nan")}),
                                             available_frames=1)
                self.assertEqual([f.timestamp for f in first.frames], [f.timestamp for f in second.frames])
                self.assertEqual(first.scene_candidates, second.scene_candidates)

    def test_method_defaults_allow_explicit_duplicate_override(self):
        base = DEFAULT_SETTINGS.as_dict()
        for method in ("all_frames", "fixed_fps", "fixed_interval", "uniform_count",
                       "scene_detection", "adaptive_motion", "smart_adaptive"):
            with self.subTest(method=method):
                default = resolve_video_config(dict(base, sampling=method, remove_duplicates=None))
                self.assertEqual(default.remove_duplicates, method in (
                    "scene_detection", "adaptive_motion", "smart_adaptive"))
                self.assertEqual(resolve_video_config(dict(base, sampling=method,
                                                           remove_duplicates=True)).remove_duplicates,
                                 method != "all_frames")
                self.assertFalse(resolve_video_config(dict(base, sampling=method,
                                                           remove_duplicates=False)).remove_duplicates)

    def test_strategy_metadata_only_reports_applicable_settings(self):
        source = self._tiny_source()
        base = DEFAULT_SETTINGS.as_dict()
        for method in ("all_frames", "fixed_fps", "fixed_interval", "uniform_count",
                       "scene_detection", "adaptive_motion", "smart_adaptive"):
            with self.subTest(method=method):
                result = video.prepare_video(source, dict(base, sampling=method))
                self.assertEqual(result.requested_fps, 2.0 if method == "fixed_fps" else None)
                self.assertEqual(result.requested_interval, 5.0 if method == "fixed_interval" else None)
                self.assertEqual(result.requested_minimum_fps, 0.1 if method in (
                    "scene_detection", "adaptive_motion", "smart_adaptive") else None)
                if method in ("scene_detection", "smart_adaptive"):
                    self.assertGreaterEqual(result.represented_scenes, 1)
                    self.assertEqual(result.omitted_scenes, 0)
                else:
                    self.assertIsNone(result.represented_scenes)
                    self.assertIsNone(result.omitted_scenes)
                if method in ("adaptive_motion", "smart_adaptive"):
                    self.assertGreaterEqual(result.motion_selected_count, 0)
                else:
                    self.assertIsNone(result.motion_selected_count)

    def test_review_impossible_budget_rejects_every_method_before_decode(self):
        for method in ("all_frames", "fixed_fps", "fixed_interval", "uniform_count",
                       "scene_detection", "adaptive_motion", "smart_adaptive"):
            with self.subTest(method=method), \
                    patch.object(video, "_iter_frames", side_effect=AssertionError("decoded")):
                with self.assertRaisesRegex(ValueError, "available 0"):
                    video.prepare_video(
                        self._tiny_source(), dict(DEFAULT_SETTINGS.as_dict(), sampling=method),
                        available_tokens=0, token_estimator=lambda w, h: 512)

    @staticmethod
    def _tiny_source():
        sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
        from tests.test_video_preparation import tensor_video
        return tensor_video(2, 1)

    def test_review_shape_cost_is_conservative_after_aspect_resize(self):
        from core.context import visual_tokens
        chunk = dict(kind="file", dimensions=(1920, 1080), display_dimensions=(1920, 1080),
                     rotated_dimensions=(1920, 1080), duration=Fraction(2), rate=Fraction(1),
                     trim=(0., 0.), format=None, crop=None, rotation=0)
        def scan(chunks, start, end, stats, interrupt):
            for index, dimensions in enumerate(((1080, 1080), (1920, 1080))):
                chunk["display_dimensions"] = dimensions
                stats[0] += 1
                frame = SimpleNamespace(width=dimensions[0], height=dimensions[1], rotation=0,
                                        planes=[SimpleNamespace(buffer_size=16)])
                yield Fraction(index), (0, index), (chunk, frame)
        with patch.object(video, "_inspect", return_value=[chunk]), \
                patch.object(video, "_iter_frames", side_effect=scan), \
                patch.object(video, "_encode", return_value=((1080, 1080), (768, 768), b"png")):
            result = video.prepare_video(
                object(), dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames"),
                available_tokens=1800, token_estimator=visual_tokens)
        self.assertEqual(result.frame_count, 1)
        self.assertEqual(result.estimated_tokens, 1280)

    def test_balanced_fits_minimal_representation_before_rejecting(self):
        result = video.prepare_video(
            self._tiny_source(), dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                     context_overflow="balanced", min_resolution=2),
            available_tokens=2, token_estimator=lambda w, h: w * h)
        self.assertEqual(result.frame_count, 1)
        self.assertLessEqual(result.estimated_tokens, 2)
        self.assertIn("reduced_resolution", result.adjustments)
        self.assertIn("reduced_frames", result.adjustments)

    def test_cumulative_input_reads_are_not_a_limit(self):
        source = io.BytesIO(b"abcdef")
        cursor = video._MemoryCursor(source, None)
        try:
            self.assertEqual(cursor.read(3), b"abc")
            cursor.seek(0)
            self.assertEqual(cursor.read(6), b"abcdef")
        finally:
            cursor.close()

    def test_source_dimensions_use_allocation_guard_not_edge_ceiling(self):
        video._dimensions(16, 8)
        with patch("services.media_resources.available_memory", return_value=100):
            with self.assertRaisesRegex(ValueError, "Host resource exhaustion"):
                video._dimensions(16, 8)

    def test_zero_edge_preserves_original_tensor_dimensions(self):
        array = np.ones((1, 8, 12, 3), dtype=np.float32)
        chunk = {"kind": "tensor", "images": array, "alpha": None}
        original, transmitted, png = video._encode((chunk, 0), 0, None)
        self.assertEqual((original, transmitted), ((12, 8), (12, 8)))
        self.assertEqual(Image.open(io.BytesIO(png)).size, (12, 8))

    def test_versioned_settings_active_validation_and_legacy(self):
        legacy = dict(mode="auto", sampling="uniform", sample_fps=2, max_frames=100,
                      max_resolution=768, start_time=0, end_time=-1, frame_timestamps=True)
        with self.assertRaises(ValueError):
            resolve_video_config(legacy)
        settings = DEFAULT_SETTINGS.as_dict()
        self.assertEqual(resolve_video_config(dict(settings, interval_seconds=-2)).sampling, "smart_adaptive")
        with self.assertRaises(ValueError):
            resolve_video_config(dict(settings, sampling="fixed_interval", interval_seconds=-2))
        with self.assertRaises(ValueError):
            resolve_video_config(dict(settings, sampling="unknown"))

    def test_sampling_and_context_policies_entry_point(self):
        sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
        import torch
        from comfy_api.latest._input_impl.video_types import VideoFromComponents
        from comfy_api.latest._util import VideoComponents
        images = torch.stack([torch.full((8, 12, 3), i / 9) for i in range(10)])
        source = VideoFromComponents(VideoComponents(images=images, frame_rate=Fraction(2)))
        base = DEFAULT_SETTINGS.as_dict()
        def prepare(method, **kwargs):
            options = dict(base, sampling=method, **kwargs)
            return video.prepare_video(source, options)
        self.assertEqual(prepare("all_frames").frame_count, 10)
        self.assertEqual([f.timestamp for f in prepare("fixed_interval", interval_seconds=2).frames],
                         [0., 2., 4.])
        self.assertEqual([f.timestamp for f in prepare("uniform_count", target_frames=3).frames],
                         [0., 2.5, 4.5])
        for method in ("scene_detection", "adaptive_motion", "smart_adaptive"):
            first = prepare(method)
            second = prepare(method)
            self.assertEqual([f.timestamp for f in first.frames], [f.timestamp for f in second.frames])
            self.assertEqual(first.analyzed_count, 10)
        estimator = lambda w, h: w * h
        reduced = video.prepare_video(source, dict(base, sampling="all_frames"),
                                      available_tokens=96 * 3, token_estimator=estimator)
        self.assertEqual(reduced.frame_count, 3)
        self.assertEqual([f.timestamp for f in reduced.frames], [0., 2., 4.5])
        with self.assertRaisesRegex(ValueError, "estimated"):
            video.prepare_video(source, dict(base, sampling="all_frames", context_overflow="error"),
                                available_tokens=100, token_estimator=estimator)
        spatial = video.prepare_video(
            source, dict(base, sampling="all_frames", context_overflow="reduce_resolution", min_resolution=2),
            available_tokens=240, token_estimator=estimator)
        self.assertEqual(spatial.frame_count, 10)
        self.assertLessEqual(spatial.estimated_tokens, 240)
        self.assertIn("reduced_resolution", spatial.adjustments)
        balanced = video.prepare_video(
            source, dict(base, sampling="all_frames", context_overflow="balanced", min_resolution=2),
            available_tokens=200, token_estimator=estimator)
        self.assertGreater(balanced.frame_count, 0)
        self.assertLessEqual(balanced.estimated_tokens, 200)
        self.assertIn("reduced_frames", balanced.adjustments)
        with self.assertRaisesRegex(ValueError, "provider allowance"):
            video.prepare_video(source, dict(base, sampling="all_frames", context_overflow="reduce_resolution",
                                             min_resolution=2), available_frames=3)

    def test_large_scan_and_selected_count(self):
        sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
        chunk = dict(kind="file", dimensions=(1, 1), display_dimensions=(1, 1),
                     rotated_dimensions=(1, 1), duration=Fraction(33001), rate=Fraction(1),
                     trim=(0., 0.), format=None, crop=None, rotation=0)
        class Frame:
            width = height = 1
            rotation = 0
            planes = ()
        def scan(chunks, start, end, stats, interrupt):
            for index in range(33001):
                stats[0] += 1
                stats[1] += 1
                yield Fraction(index), (0, index), (chunk, Frame())
        progress = []
        with patch.object(video, "_inspect", return_value=[chunk]), \
                patch.object(video, "_iter_frames", side_effect=scan), \
                patch.object(video, "_encode", return_value=((1, 1), (1, 1), b"p")):
            result = video.prepare_video(
                object(), dict(DEFAULT_SETTINGS.as_dict(), sampling="uniform_count", target_frames=300,
                               remove_duplicates=False),
                progress=progress.append)
        self.assertEqual(result.source_count, 33001)
        self.assertEqual(result.frame_count, 300)
        self.assertEqual(result.frames[0].timestamp, 0)
        self.assertEqual(result.frames[-1].timestamp, 33000)
        self.assertEqual(progress[-1]["selected_count"], 300)

    def test_vfr_original_pts_and_scene_motion_previews(self):
        sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
        import torch
        from comfy_api.latest._input_impl.video_types import VideoFromComponents, VideoFromFile
        from comfy_api.latest._util import VideoComponents
        from tests.video_fixtures import video_bytes
        config = DEFAULT_SETTINGS.as_dict()
        source = VideoFromFile(io.BytesIO(video_bytes(pts=(0, 1, 3, 5), rate=Fraction(2))))
        result = video.prepare_video(source, dict(config, sampling="all_frames"))
        self.assertEqual([f.timestamp for f in result.frames], [0, .5, 1.5, 2.5])
        # Static/noise, gradual transition, hard cut, then moving image.
        frames = []
        for i in range(20):
            image = torch.full((32, 32, 3), .02 if i % 2 else 0.)
            if 5 <= i < 10:
                image.fill_((i - 5) * .1)
            elif i >= 10:
                image.fill_(.8)
                image[:, (i - 10):min(i - 6, 32)] = .2
            frames.append(image)
        source = VideoFromComponents(VideoComponents(images=torch.stack(frames), frame_rate=Fraction(4)))
        settings = dict(config, sampling="smart_adaptive", minimum_fps=.25, maximum_fps=4,
                        scene_sensitivity=.9, motion_sensitivity=.9)
        result = video.prepare_video(source, settings)
        self.assertGreater(result.scene_candidates, 0)
        self.assertGreater(result.frame_count, 2)
        self.assertEqual(result.frames[0].timestamp, 0.)
        self.assertEqual(result.frames[-1].timestamp, 4.75)
        self.assertEqual([x.png_bytes for x in result.frames],
                         [x.png_bytes for x in video.prepare_video(source, settings).frames])

    def test_multi_frame_packet_through_public_preparation(self):
        sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
        class Plane:
            buffer_size = 4
        class Frame:
            width = height = 2
            rotation = 0
            time_base = Fraction(1)
            planes = (Plane(),)
            def __init__(self, pts):
                self.pts = pts
        class Packet:
            def decode(self):
                return [Frame(0), Frame(1), Frame(2)]
        class Container:
            streams = type("Streams", (), {"video": [
                type("Stream", (), {"time_base": Fraction(1),
                                    "codec_context": type("Codec", (), {})()})()]})()
            def demux(self, stream):
                return iter((Packet(),))
            def close(self):
                pass
        chunk = dict(kind="file", source="fixture", dimensions=(2, 2),
                     display_dimensions=(2, 2), rotated_dimensions=(2, 2), duration=Fraction(3),
                     rate=Fraction(1), trim=(0., 0.), format=None, crop=None, rotation=0,
                     origin=Fraction(0), start=Fraction(0))
        with patch.object(video, "_inspect", return_value=[chunk]), \
                patch.object(video, "_open", side_effect=lambda *_: (Container(), io.BytesIO())), \
                patch.object(video, "_encode", return_value=((2, 2), (2, 2), b"png")):
            result = video.prepare_video(object(), dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames"))
        self.assertEqual([frame.timestamp for frame in result.frames], [0., 1., 2.])
        with patch.object(video, "_open", side_effect=lambda *_: (Container(), io.BytesIO())), \
                patch.object(video, "check_allocation", side_effect=ValueError("packet resource")), \
                self.assertRaisesRegex(ValueError, "packet resource"):
            list(video._iter_frames([chunk], 0, 3, [0, 0], None))

    def test_sparse_tensor_and_downsampled_preview(self):
        sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
        import torch
        from comfy_api.latest._input_impl.video_types import VideoFromComponents
        from comfy_api.latest._util import VideoComponents
        source = VideoFromComponents(VideoComponents(
            images=torch.zeros((10, 256, 128, 3)), frame_rate=Fraction(1)))
        settings = dict(DEFAULT_SETTINGS.as_dict(), sampling="uniform_count",
                        target_frames=3, remove_duplicates=False)
        with patch.object(video, "_iter_frames", side_effect=AssertionError("sparse tensor scan")):
            result = video.prepare_video(source, settings)
        self.assertEqual([frame.timestamp for frame in result.frames], [0., 5., 9.])
        shapes = []
        original = video._tensor_array
        def capture(frame):
            shapes.append(tuple(frame.shape))
            return original(frame)
        with patch.object(video, "_tensor_array", side_effect=capture):
            video.prepare_video(source, dict(DEFAULT_SETTINGS.as_dict(), sampling="smart_adaptive"))
        self.assertEqual(len([shape for shape in shapes if shape[0] <= 64]), 10)
        with self.assertRaisesRegex(ValueError, "unexpected or missing"):
            resolve_video_config(dict(DEFAULT_SETTINGS.as_dict(), max_frames=4))

    def test_noise_scene_priority_and_protected_coverage(self):
        sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
        import torch
        from comfy_api.latest._input_impl.video_types import VideoFromComponents
        from comfy_api.latest._util import VideoComponents
        frames = [torch.full((16, 16, 3), .005 * (i % 2) if i < 6 else .8)
                  for i in range(12)]
        source = VideoFromComponents(VideoComponents(images=torch.stack(frames), frame_rate=Fraction(2)))
        config = dict(DEFAULT_SETTINGS.as_dict(), sampling="smart_adaptive", minimum_fps=.25,
                      maximum_fps=2., scene_sensitivity=.5, motion_sensitivity=.5)
        result = video.prepare_video(source, config)
        self.assertEqual(result.scene_candidates, 1)
        self.assertIn(3., [frame.timestamp for frame in result.frames])
        self.assertEqual(result.frames[0].timestamp, 0.)
        self.assertEqual(result.frames[-1].timestamp, 5.5)
        reduced = video.prepare_video(source, config, available_frames=3)
        # The retained interior frame is a stable representative of the new
        # scene, rather than necessarily the cut boundary itself.
        self.assertEqual([frame.timestamp for frame in reduced.frames], [0., 4., 5.5])
        tiny = video.prepare_video(source, dict(config, sampling="uniform_count",
                                                target_frames=10**9, remove_duplicates=False))
        self.assertEqual(tiny.frame_count, 12)

    def test_error_overflow_rejects_before_tensor_decode(self):
        sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
        import torch
        from comfy_api.latest._input_impl.video_types import VideoFromComponents
        from comfy_api.latest._util import VideoComponents
        source = VideoFromComponents(VideoComponents(images=torch.zeros((10, 8, 12, 3)),
                                                     frame_rate=Fraction(2)))
        settings = dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames", context_overflow="error")
        with patch.object(video, "_iter_frames", side_effect=AssertionError("must not decode")), \
                patch.object(video, "_encode", side_effect=AssertionError("must not encode")), \
                self.assertRaisesRegex(ValueError, "requested at least 10"):
            video.prepare_video(source, settings, available_frames=2)

    def test_dynamic_frame_dimensions_use_maximum_cost(self):
        sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
        class Frame:
            rotation = 0
            planes = ()
            def __init__(self, size):
                self.width = self.height = size
        chunk = dict(kind="file", dimensions=(4, 4), display_dimensions=(4, 4),
                     rotated_dimensions=(4, 4), duration=Fraction(2), rate=Fraction(1),
                     trim=(0., 0.), format=None, crop=None, rotation=0)
        counts = []
        def scan(chunks, start, end, stats, interrupt):
            for i, size in enumerate((4, 1)):
                counts.append(i)
                chunk["display_dimensions"] = (size, size)
                stats[0] += 1
                stats[1] += size * size
                yield Fraction(i), (0, i), (chunk, Frame(size))
        settings = dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames", max_resolution=0)
        with patch.object(video, "_inspect", return_value=[chunk]), \
                patch.object(video, "_iter_frames", side_effect=scan), \
                patch.object(video, "_encode", return_value=((1, 1), (1, 1), b"png")):
            result = video.prepare_video(object(), settings, available_tokens=18,
                                         token_estimator=lambda w, h: w * h)
            self.assertEqual(result.frame_count, 1)
            self.assertEqual(result.estimated_tokens, 16)
            counts.clear()
            with self.assertRaisesRegex(ValueError, "requested at least 1"):
                video.prepare_video(object(), dict(settings, context_overflow="error"),
                                    available_tokens=10, token_estimator=lambda w, h: w * h)
            self.assertEqual(counts, [0])

    def test_file_preview_does_not_encode_png(self):
        sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
        from comfy_api.latest._input_impl.video_types import VideoFromFile
        from tests.video_fixtures import video_bytes
        source = VideoFromFile(io.BytesIO(video_bytes()))
        original = video._encode
        with patch.object(video, "_encode", wraps=original) as encode:
            result = video.prepare_video(source)
        self.assertEqual(encode.call_count, result.frame_count)
        again = video.prepare_video(source)
        self.assertEqual([f.png_bytes for f in result.frames], [f.png_bytes for f in again.frames])


if __name__ == "__main__":
    unittest.main()
