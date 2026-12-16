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
            "fixed_interval": {"interval_seconds"}, "uniform_count": {"target_frames"},
            "scene_detection": {"minimum_fps", "maximum_fps", "scene_sensitivity"},
            "adaptive_motion": {"minimum_fps", "maximum_fps", "motion_sensitivity"},
            "smart_adaptive": {"minimum_fps", "maximum_fps", "scene_sensitivity", "motion_sensitivity"},
        }
        names = set().union(*active.values()) | {"min_resolution"}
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
        omitted = DEFAULT_SETTINGS.as_dict()
        omitted.pop("remove_duplicates")
        self.assertFalse(resolve_video_config(dict(omitted, sampling="uniform_count")).remove_duplicates)
        self.assertTrue(resolve_video_config(dict(omitted, sampling="smart_adaptive")).remove_duplicates)

    def test_short_scene_represented_with_same_three_frame_budget(self):
        base = DEFAULT_SETTINGS.as_dict()
        uniform = video.prepare_video(self.source, dict(base, sampling="uniform_count", target_frames=3))
        scenes = video.prepare_video(self.source, dict(base, sampling="scene_detection"),
                                     available_frames=3)
        self.assertFalse(any(4.6 <= f.timestamp < 5.1 for f in uniform.frames))
        self.assertTrue(any(4.6 <= f.timestamp < 5.1 for f in scenes.frames))
        self.assertEqual(scenes.frame_count, uniform.frame_count)

    def test_motion_represents_short_movement_at_equal_budget(self):
        source = tensor_source(motion_frames())
        base = DEFAULT_SETTINGS.as_dict()
        uniform = video.prepare_video(source, dict(base, sampling="uniform_count", target_frames=3))
        motion = video.prepare_video(source, dict(base, sampling="adaptive_motion"), available_frames=3)
        smart = video.prepare_video(source, dict(base, sampling="smart_adaptive"), available_frames=3)
        self.assertFalse(any(3.5 <= f.timestamp < 5.1 for f in uniform.frames))
        self.assertTrue(any(3.5 <= f.timestamp < 5.1 for f in motion.frames),
                        [f.timestamp for f in motion.frames])
        self.assertEqual(motion.frame_count, uniform.frame_count)
        self.assertTrue(any(3.5 <= f.timestamp < 5.1 for f in smart.frames),
                        [f.timestamp for f in smart.frames])

    def test_equal_luma_color_layout_short_scene_is_not_lost(self):
        source = tensor_source(isoluminant_scene_frames())
        base = DEFAULT_SETTINGS.as_dict()
        uniform = video.prepare_video(source, dict(base, sampling="uniform_count", target_frames=3))
        scenes = video.prepare_video(source, dict(base, sampling="scene_detection"), available_frames=3)
        self.assertFalse(any(4.6 <= f.timestamp < 5.1 for f in uniform.frames))
        self.assertTrue(any(4.6 <= f.timestamp < 5.1 for f in scenes.frames),
                        [f.timestamp for f in scenes.frames])

    def test_tiny_scene_budgets_choose_distinct_scene_and_report_omissions(self):
        source = tensor_source(isoluminant_scene_frames())
        for method in ("scene_detection", "smart_adaptive"):
            for budget in (1, 2):
                with self.subTest(method=method, budget=budget):
                    result = video.prepare_video(source, dict(DEFAULT_SETTINGS.as_dict(), sampling=method),
                                                 available_frames=budget)
                    times = [frame.timestamp for frame in result.frames]
                    self.assertEqual(len(times), budget)
                    self.assertEqual(times, sorted(times))
                    self.assertTrue(any(4.6 <= t < 5.1 for t in times), times)
                    self.assertEqual(result.represented_scenes + result.omitted_scenes,
                                     result.scene_candidates + 1)
                    self.assertGreater(result.omitted_scenes, 0)

    def test_exposure_flash_noise_is_not_local_motion(self):
        base = dict(DEFAULT_SETTINGS.as_dict(), sampling="adaptive_motion")
        illumination = video.prepare_video(tensor_source(illumination_frames()), base)
        movement = video.prepare_video(tensor_source(motion_frames()), base)
        self.assertEqual(illumination.motion_selected_count, 0)
        self.assertGreater(movement.motion_selected_count, illumination.motion_selected_count)

    def test_content_candidates_respect_maximum_fps_and_report_omissions(self):
        source = tensor_source(mixed_frames())
        for method in ("scene_detection", "adaptive_motion", "smart_adaptive"):
            config = dict(DEFAULT_SETTINGS.as_dict(), sampling=method, maximum_fps=0.5)
            result = video.prepare_video(source, config)
            times = [f.timestamp for f in result.frames]
            self.assertTrue(all(b - a >= 2.0 - 1e-9 for a, b in zip(times, times[1:])),
                            (method, times))
            if method != "adaptive_motion":
                self.assertEqual(result.represented_scenes + result.omitted_scenes,
                                 result.scene_candidates + 1)

    def test_close_scene_cuts_cannot_exceed_density(self):
        class Cuts:
            def __init__(self, *args):
                self.index = -1
            def observe(self, preview):
                self.index += 1
                return (1.0 if self.index in (4, 6) else 0.0, 0.0, 0.0)
        source = tensor_source(visual_frames(30))
        config = dict(DEFAULT_SETTINGS.as_dict(), sampling="scene_detection",
                      minimum_fps=0.1, maximum_fps=1.0)
        with patch.object(video, "VisualAnalyzer", Cuts):
            result = video.prepare_video(source, config)
        times = [f.timestamp for f in result.frames]
        self.assertTrue(all(b-a >= 1-1e-9 for a, b in zip(times, times[1:])), times)
        self.assertGreaterEqual(result.omitted_scenes, 1)

    def test_motion_peak_before_spacing_boundary_cannot_be_selected(self):
        class Burst:
            def __init__(self, *args):
                self.index = -1
            def observe(self, preview):
                self.index += 1
                return (0.0, 1.0 if self.index == 1 else 0.0, 0.0)
        source = tensor_source(visual_frames(30))
        config = dict(DEFAULT_SETTINGS.as_dict(), sampling="adaptive_motion",
                      minimum_fps=0.1, maximum_fps=1.0, remove_duplicates=False)
        with patch.object(video, "VisualAnalyzer", Burst):
            result = video.prepare_video(source, config)
        times = [f.timestamp for f in result.frames]
        self.assertNotIn(.1, times)
        self.assertIn(1.0, times)
        self.assertTrue(all(b-a >= 1-1e-9 for a, b in zip(times, times[1:])), times)

    def test_motion_deduplication_removes_redundant_candidates(self):
        source = tensor_source(mixed_frames())
        config = dict(DEFAULT_SETTINGS.as_dict(), sampling="adaptive_motion")
        without = video.prepare_video(source, dict(config, remove_duplicates=False))
        with_dedup = video.prepare_video(source, dict(config, remove_duplicates=True))
        self.assertGreater(with_dedup.duplicate_removals, 0)
        self.assertLess(with_dedup.selected_count, without.selected_count)
        self.assertTrue(any(15 <= f.timestamp < 18 for f in with_dedup.frames))

    def test_sustained_slow_progression_uses_temporal_motion_anchor(self):
        source = tensor_source(movement_study_frames("slow"))
        for method in ("adaptive_motion", "smart_adaptive"):
            with self.subTest(method=method):
                result = video.prepare_video(source, dict(DEFAULT_SETTINGS.as_dict(), sampling=method),
                                             available_frames=5)
                times = [frame.timestamp for frame in result.frames]
                self.assertEqual(len(times), 5)
                self.assertEqual(times, sorted(times))
                self.assertGreaterEqual(result.motion_selected_count, 2)
                self.assertGreaterEqual(len({frame.png_bytes for frame in result.frames}), 4)
                self.assertLessEqual(max(b - a for a, b in zip(times, times[1:])), 4.0)
        noise = video.prepare_video(tensor_source(illumination_frames()),
                                    dict(DEFAULT_SETTINGS.as_dict(), sampling="adaptive_motion"),
                                    available_frames=5)
        self.assertEqual(noise.motion_selected_count, 0)

    def test_smart_preserves_distinct_insert_and_action_at_equal_budget(self):
        source = tensor_source(mixed_frames(combined_camera=True))
        base = DEFAULT_SETTINGS.as_dict()
        smart = video.prepare_video(source, dict(base, sampling="smart_adaptive"),
                                    available_frames=8)
        uniform = video.prepare_video(source, dict(base, sampling="uniform_count", target_frames=8),
                                      available_frames=8)
        smart_times = [f.timestamp for f in smart.frames]
        uniform_times = [f.timestamp for f in uniform.frames]
        self.assertEqual(len(smart_times), len(uniform_times))
        self.assertTrue(any(22.5 <= t < 23 for t in smart_times), smart_times)
        self.assertFalse(any(22.5 <= t < 23 for t in uniform_times), uniform_times)
        self.assertTrue(any(15 <= t < 18 for t in smart_times), smart_times)
        for budget in (2, 3):
            limited = video.prepare_video(source, dict(base, sampling="smart_adaptive"),
                                          available_frames=budget)
            self.assertLessEqual(limited.frame_count, budget)

    def test_sparse_file_matches_full_index_and_reduces_decoding(self):
        source = file_source(self.frames)
        for method in ("uniform_count", "fixed_fps", "fixed_interval"):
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

    def test_composed_and_reduced_all_frames_use_safe_sequential_path(self):
        from comfy_api.latest._input_impl.video_types import VideoFromList
        composed = VideoFromList([file_source(self.frames[:30]), file_source(self.frames[30:60])])
        with patch.object(video, "_iter_sparse", side_effect=AssertionError("unexpected sparse path")):
            result = video.prepare_video(composed, dict(DEFAULT_SETTINGS.as_dict(),
                                                       sampling="fixed_interval", interval_seconds=2))
            reduced = video.prepare_video(file_source(self.frames), dict(DEFAULT_SETTINGS.as_dict(),
                                                                         sampling="all_frames"),
                                          available_frames=4)
        self.assertGreater(result.frame_count, 0)
        self.assertEqual(reduced.frame_count, 4)
        self.assertIsNotNone(result.source_count)
        self.assertIsNotNone(reduced.source_count)

    def test_sparse_variable_pts_trim_matches_sequential(self):
        from comfy_api.latest._input_impl.video_types import VideoFromFile
        positions = tuple(i + i // 7 for i in range(120))
        source = VideoFromFile(io.BytesIO(video_bytes(pts=positions, rate=10, codec="mpeg4")),
                               start_time=1.2, duration=9.0)
        config = dict(DEFAULT_SETTINGS.as_dict(), sampling="fixed_interval",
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
