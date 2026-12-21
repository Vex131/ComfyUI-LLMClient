"""Strategy-specific provenance must never expose inactive configuration."""
from types import SimpleNamespace
import unittest

from core.media_stats import media_lines
from services.video_content import video_description, video_summary


class VideoReportingCorrections(unittest.TestCase):
    def prepared(self, method):
        return SimpleNamespace(
            sampling=method, segment_start=0, segment_end=11, frame_count=3,
            effective_fps=3 / 11, budget_reduced=True, source_count=110,
            selected_count=20, analyzed_count=110, submitted_count=3,
            requested_fps=999, requested_interval=None, requested_target_count=8,
            requested_minimum_fps=.1, requested_maximum_fps=2,
            scene_candidates=4, represented_scenes=3, omitted_scenes=1,
            motion_selected_count=2, duplicate_removals=4, adjustments=("reduced_frames",))

    def test_every_method_only_reports_applicable_requests(self):
        allowed = {
            "all_frames": set(), "fixed_fps": {"requested_fps"},
            "uniform_count": {"requested_target_count"}}
        for method, expected in allowed.items():
            with self.subTest(method=method):
                prepared = self.prepared(method)
                summary = video_summary(prepared)
                self.assertEqual({k for k in summary if k.startswith("requested_")}, expected)
                text = video_description(prepared, summary)
                lines = "\n".join(media_lines(
                    [{"media_kind": "video_frame", "video_summary": summary}] * prepared.frame_count))
                if method != "fixed_fps":
                    self.assertNotIn("999", text)
                    self.assertNotIn("999", lines)
                if method not in ("scene_detection", "smart_adaptive"):
                    self.assertNotIn("scene_candidates", summary)
                    self.assertNotIn("Visual scenes:", lines)
                if method == "all_frames":
                    self.assertNotIn("duplicate_removals", summary)
                    self.assertNotIn("Visual dedup:", lines)
                else:
                    self.assertIn("Visual dedup:  4 frames removed", lines)
                self.assertIn("Video Frames:  3", lines)
                self.assertNotIn("3 submitted", lines)
                self.assertIn("not continuous observation", text)

    def test_removed_analysis_statistics_are_not_reported_for_temporal(self):
        prepared = self.prepared("fixed_fps")
        text = video_description(prepared, video_summary(prepared))
        self.assertNotIn("scene/shot", text)
        self.assertNotIn("action recognition", text)

    def test_unknown_source_count_is_not_fabricated_for_sparse_decode(self):
        prepared = self.prepared("fixed_fps")
        prepared.requested_fps = None
        prepared.requested_interval = 5
        prepared.source_count = None
        summary = video_summary(prepared)
        self.assertNotIn("source_count", summary)
        self.assertIn("requested interval 5 seconds", video_description(prepared, summary))

    def test_all_frames_reports_eligible_density_and_actual_submitted_span(self):
        prepared = self.prepared("all_frames")
        prepared.segment_duration = 11
        prepared.frames = (SimpleNamespace(timestamp=.1), SimpleNamespace(timestamp=10.2))
        summary = video_summary(prepared)
        self.assertEqual(summary["eligible_source_fps"], 10)
        text = video_description(prepared, summary)
        self.assertIn("110 eligible source frames", text)
        self.assertIn("submitted timestamp span 0.1–10.2 seconds", text)
        lines = media_lines([{"media_kind": "video_frame", "video_summary": summary}] * prepared.frame_count)
        self.assertIn("Sampling:      All Frames, 0.273 frames/s", lines)
        self.assertIn("Source density: 10 frames/s", lines)
