"""Exact grouped seeking against real encoded frames."""
import io
import os
import sys
import unittest
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))

from comfy_api.latest._input_impl.video_types import VideoFromFile, VideoFromComponents, VideoFromList
from services import video
from services.video_config import VideoSettings
from tests.video_fixtures import video_bytes


class GroupedDecodeTests(unittest.TestCase):
    def test_duplicate_previews_only_temporal_candidates(self):
        source = io.BytesIO(video_bytes(pts=tuple(range(80)), rate=Fraction(4)))
        settings = VideoSettings(sampling="uniform_count", target_frames=4, remove_duplicates=True)
        with patch.object(video, "_preview", wraps=video._preview) as previews:
            result = video.prepare_video(VideoFromFile(source), settings)
        self.assertEqual(previews.call_count, 4)
        self.assertEqual(result.requested_count, 4)
        self.assertEqual(result.frames[0].timestamp, 0)
        self.assertEqual(result.frames[-1].timestamp, 19.75)
        self.assertEqual(result.selected_count + result.duplicate_removals, 4)
        self.assertFalse(source.closed)

    def test_dedup_compares_last_retained_and_protects_last(self):
        source = io.BytesIO(video_bytes(pts=tuple(range(80)), rate=Fraction(4)))
        settings = VideoSettings(sampling="uniform_count", target_frames=4, remove_duplicates=True)
        previews = [np.full((32, 32, 3), value, dtype=np.int16) for value in (0, 2, 5, 5)]
        with patch.object(video, "_preview", side_effect=previews):
            result = video.prepare_video(VideoFromFile(source), settings)
        self.assertEqual([f.timestamp for f in result.frames], [0., 13.25, 19.75])
        self.assertEqual(result.duplicate_removals, 1)

    def test_long_sparse_hint_work_is_bounded_cached_and_missing_hints_seek_separately(self):
        visited = []
        def packets(_stream):
            for i in range(1000000):
                visited.append(i)
                yield SimpleNamespace(pts=i, time_base=Fraction(1), is_keyframe=False)
        container = SimpleNamespace(streams=SimpleNamespace(video=[SimpleNamespace(
            time_base=Fraction(1))]), demux=packets)
        chunk = dict(kind="file", source="synthetic-long-input", origin=Fraction(0),
                     start=Fraction(0))
        entries = [(Fraction(i), (0, i), (dict(kind="tensor"), i)) for i in (0, 1000)]
        def decode_entries(*args, **kwargs):
            yield from entries
        with patch.object(video, "KEYFRAME_HINT_PACKET_LIMIT", 4), \
                patch.object(video, "_open", return_value=(container, None)) as opened, \
                patch.object(video, "_close"), \
                patch.object(video, "_iter_frames", side_effect=decode_entries) as decode:
            for _ in range(2):
                result = list(video._iter_sparse([chunk], (Fraction(0), Fraction(1000)),
                                                Fraction(0), Fraction(1001),
                                                video._DecodeStats(), None))
                self.assertEqual([item[0] for item in result], [0, 1000])
        self.assertEqual(opened.call_count, 1)
        self.assertEqual(len(visited), 5)  # bounded work, not a million-packet traversal
        self.assertEqual(decode.call_count, 4)  # independent seeks without useful hints

    def test_keyframe_index_cancellation_releases_cursor(self):
        source = io.BytesIO(video_bytes(pts=tuple(range(80)), rate=Fraction(4)))
        chunks = video._inspect(VideoFromFile(source),
                                (VideoFromFile, VideoFromComponents, VideoFromList), None)
        def interrupt():
            if sys._getframe(2).f_code.co_name == "_iter_sparse":
                raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            list(video._iter_sparse(chunks, (Fraction(1),), 0, 20,
                                    video._DecodeStats(), interrupt))
        source.write(b"more")  # no exported buffer remains pinned

    def test_vfr_all_frames_reduction_uses_source_pts(self):
        source = io.BytesIO(video_bytes(pts=(0, 1, 3, 4, 8, 13), rate=Fraction(2)))
        settings = VideoSettings(sampling="all_frames")
        all_frames = video.prepare_video(VideoFromFile(source), settings)
        reduced = video.prepare_video(VideoFromFile(source), settings, available_frames=3)
        self.assertEqual([f.timestamp for f in all_frames.frames],
                         [0., .5, 1.5, 2., 4., 6.5])
        self.assertEqual([f.timestamp for f in reduced.frames], [0., 4., 6.5])
        self.assertEqual(reduced.requested_count, 6)
        self.assertGreaterEqual(reduced.resize_encode_seconds, 0)

    def test_public_interval_sampling_uses_interval(self):
        source = io.BytesIO(video_bytes(pts=tuple(range(16)), rate=Fraction(4)))
        settings = VideoSettings(sampling_unit="interval_seconds", interval_seconds=1.0,
                                 sample_fps=9.0)
        result = video.prepare_video(VideoFromFile(source), settings)
        self.assertEqual([f.timestamp for f in result.frames], [0., 1., 2., 3.])
        self.assertEqual(result.requested_interval, 1.0)
        self.assertIsNone(result.requested_fps)
        self.assertFalse(source.closed)

    def test_grouped_targets_match_sequential_nearest_and_close(self):
        source = io.BytesIO(video_bytes(pts=tuple(range(80)), rate=Fraction(4)))
        chunks = video._inspect(VideoFromFile(source),
                                (VideoFromFile, VideoFromComponents, VideoFromList), None)
        targets = tuple(Fraction(i, 2) for i in range(40))
        sparse_stats = video._DecodeStats()
        grouped = list(video._iter_sparse(chunks, targets, Fraction(0), Fraction(20),
                                          sparse_stats, None))
        stats = video._DecodeStats()
        sequential = list(video.select_nearest(
            video._iter_frames(chunks, Fraction(0), Fraction(20), stats, None),
            targets, 0, 20))
        self.assertEqual([(item[0], item[1]) for item in grouped],
                         [(item[2], item[3]) for item in sequential])
        self.assertLessEqual(sparse_stats[0], stats[0])
        self.assertFalse(source.closed)


if __name__ == "__main__":
    unittest.main()
