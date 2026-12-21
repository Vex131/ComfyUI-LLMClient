import os
import sys
import io
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))

from services import video
from services.video_config import DEFAULT_SETTINGS, resolve_video_config
from tests.video_correction_fixtures import (file_source, illumination_frames, isoluminant_scene_frames,
                                             mixed_frames, motion_frames, movement_study_frames,
                                             tensor_source, visual_frames)
from tests.video_fixtures import video_bytes


class VideoCorrectionSamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = visual_frames()
        cls.source = tensor_source(cls.frames)

    def test_inactive_settings_do_not_change_public_preparation(self):
        active = {
            "all_frames": set(), "fixed_fps": {"sample_fps"},
            "uniform_count": {"target_frames"},
        }
        names = set().union(*active.values()) | {"min_megapixels", "interval_seconds"}
        for method, used in active.items():
            with self.subTest(method=method):
                base = dict(DEFAULT_SETTINGS.as_dict(), sampling=method)
                stale = dict(base, **{name: "invalid" for name in names - used})
                if method == "all_frames":
                    stale["remove_duplicates"] = "invalid"
                first = video.prepare_video(self.source, base, available_frames=4)
                second = video.prepare_video(self.source, stale, available_frames=4)
                self.assertEqual([f.source_identity for f in first.frames],
                                 [f.source_identity for f in second.frames])
                self.assertEqual((first.scene_candidates, first.represented_scenes,
                                  first.motion_selected_count),
                                 (second.scene_candidates, second.represented_scenes,
                                  second.motion_selected_count))
        self.assertFalse(resolve_video_config().remove_duplicates)

    def test_sparse_file_matches_full_index_and_reduces_decoding(self):
        source = file_source(self.frames)
        for method in ("uniform_count", "fixed_fps"):
            with self.subTest(method=method):
                config = dict(DEFAULT_SETTINGS.as_dict(), sampling=method, target_frames=4,
                              sample_fps=0.25, interval_seconds=4)
                sparse = video.prepare_video(source, config)
                with patch.object(video, "_iter_sparse", side_effect=video._SparseSeekUnsupported):
                    sequential = video.prepare_video(source, config)
                self.assertIsNone(sparse.source_count)
                self.assertEqual([f.timestamp for f in sparse.frames], [f.timestamp for f in sequential.frames])
                self.assertEqual([f.png_bytes for f in sparse.frames], [f.png_bytes for f in sequential.frames])
                self.assertLess(sparse.decoded_frames, sequential.decoded_frames)

    def test_composed_sequential_and_reduced_all_frames_remain_exact(self):
        from comfy_api.latest._input_impl.video_types import VideoFromList
        composed = VideoFromList([file_source(self.frames[:30]), file_source(self.frames[30:60])])
        with patch.object(video, "_iter_sparse", side_effect=AssertionError("unexpected sparse path")):
            result = video.prepare_video(composed, dict(DEFAULT_SETTINGS.as_dict(),
                                                       sampling="fixed_fps", sampling_unit="interval_seconds", interval_seconds=2))
        reduced = video.prepare_video(file_source(self.frames), dict(DEFAULT_SETTINGS.as_dict(),
                                                                     sampling="all_frames"),
                                      available_frames=4)
        with patch.object(video, "_iter_sparse", side_effect=video._SparseSeekUnsupported):
            full = video.prepare_video(file_source(self.frames), dict(DEFAULT_SETTINGS.as_dict(),
                                                                  sampling="all_frames"), available_frames=4)
        self.assertGreater(result.frame_count, 0)
        self.assertEqual(reduced.frame_count, 4)
        self.assertIsNotNone(result.source_count)
        self.assertIsNotNone(reduced.source_count)
        self.assertEqual([(f.timestamp, f.png_bytes) for f in reduced.frames],
                         [(f.timestamp, f.png_bytes) for f in full.frames])

    def test_sparse_variable_pts_trim_matches_sequential(self):
        from comfy_api.latest._input_impl.video_types import VideoFromFile
        positions = tuple(i + i // 7 for i in range(120))
        source = VideoFromFile(io.BytesIO(video_bytes(pts=positions, rate=10, codec="mpeg4")),
                               start_time=1.2, duration=9.0)
        config = dict(DEFAULT_SETTINGS.as_dict(), sampling="fixed_fps", sampling_unit="interval_seconds",
                      interval_seconds=2.3)
        sparse = video.prepare_video(source, config)
        self.assertIsNone(sparse.source_count)
        with patch.object(video, "_iter_sparse", side_effect=video._SparseSeekUnsupported):
            full = video.prepare_video(source, config)
        self.assertEqual([f.timestamp for f in sparse.frames], [f.timestamp for f in full.frames])
        self.assertEqual([f.png_bytes for f in sparse.frames], [f.png_bytes for f in full.frames])

    def test_partial_sparse_failure_restarts_safely_and_counts_work(self):
        source = file_source(self.frames)
        config = dict(DEFAULT_SETTINGS.as_dict(), sampling="uniform_count", target_frames=4)
        original = video._iter_sparse
        def interrupted(*args):
            iterator = original(*args)
            try:
                yield next(iterator)
                raise video._SparseSeekUnsupported()
            finally:
                iterator.close()
        with patch.object(video, "_iter_sparse", side_effect=interrupted):
            fallback = video.prepare_video(source, config)
        with patch.object(video, "_iter_sparse", side_effect=video._SparseSeekUnsupported):
            sequential = video.prepare_video(source, config)
        self.assertEqual([f.timestamp for f in fallback.frames], [f.timestamp for f in sequential.frames])
        self.assertEqual([f.png_bytes for f in fallback.frames], [f.png_bytes for f in sequential.frames])
        self.assertGreater(fallback.decoded_frames, sequential.decoded_frames)

    def test_repeated_target_identity_is_not_visual_deduplication(self):
        source = tensor_source(visual_frames(2), fps=1)
        config = dict(DEFAULT_SETTINGS.as_dict(), sampling="fixed_fps", sample_fps=2.0,
                      remove_duplicates=False)
        result = video.prepare_video(source, config)
        self.assertEqual(result.frame_count, 2)
        self.assertEqual(len({f.source_identity for f in result.frames}), 2)
        self.assertEqual(result.duplicate_removals, 0)

    def test_compensation_and_gradual_scene_change_have_distinct_signals(self):
        from services.video_analysis import VisualAnalyzer, _distance, _features, _motion
        rng = np.random.default_rng(914)
        texture = rng.integers(30, 220, size=(32, 32), dtype=np.uint8).astype(np.int16)
        translated = np.roll(texture, 1, axis=1)
        local = texture.copy()
        local[9:23, 9:23] = 255 - local[9:23, 9:23]
        self.assertLess(_motion(texture, translated), _motion(texture, local))
        flash = np.clip(texture + 25, 0, 255)
        noise = np.clip(texture + rng.integers(-2, 3, (32, 32)), 0, 255)
        self.assertLess(_motion(texture, flash), _motion(texture, local))
        self.assertLess(_motion(texture, noise), _motion(texture, local))
        stripes = np.zeros((32, 32, 3), dtype=np.uint8)
        stripes[:, ::2] = 180
        horizontal = np.transpose(stripes, (1, 0, 2))
        self.assertGreater(_distance(_features(stripes), _features(horizontal)), .01)
        first = np.tile(np.arange(32, dtype=np.int16) * 7, (32, 1))
        last = first.T.copy()
        analyzer = VisualAnalyzer(.5, .5, True, False)
        changes = [analyzer.observe(((first * (20 - i) + last * i) // 20))[0]
                   for i in range(21)]
        self.assertTrue(any(changes))


if __name__ == "__main__":
    unittest.main()
