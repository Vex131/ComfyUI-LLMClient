import unittest

from core.media_stats import media_lines


class MediaStatsTests(unittest.TestCase):
    def test_empty_and_grouped_mixed_media(self):
        self.assertEqual(media_lines([]), [])
        image = {"original": [100, 50], "transmitted": [50, 25], "encoded_bytes": 500_000}
        unchanged = {"original": [20, 10], "transmitted": [20, 10], "encoded_bytes": 100_000}
        frame = dict(unchanged, media_kind="video_frame",
                     video_summary={"sampling": "uniform_count", "effective_fps": 1.5,
                                    "budget_reduced": True, "duplicate_reductions": 2,
                                    "requested_target_count": 8})
        lines = media_lines([image, image, unchanged, frame, dict(frame, video_summary=None)])
        self.assertEqual(lines, [
            "", "Images:        3", "Resolution:    100x50 -> 50x25 (2)",
            "               20x10 (1)", "Payload:       1.10 MB", "",
            "Video Frames:  2", "Sampling:      Uniform Count, 1.5 frames/s, "
            "frame budget reduced, 2 duplicate selections removed",
            "Requested:     8 frames", "Resolution:    20x10", "Payload:       0.20 MB"])

    def test_missing_metadata_is_not_invented(self):
        lines = media_lines([{"media_kind": "video_frame", "video_summary": {
            "budget_reduced": False, "duplicate_reductions": 0}}])
        self.assertEqual(lines, ["", "Video Frames:  1"])

    def test_image_encoding_and_calibration_fallback_are_reported(self):
        image = {"encoding": "jpeg", "mime": "image/jpeg"}
        self.assertIn("Encoding:      JPEG / image/jpeg (1)", media_lines([image]))
        frame = {"media_kind": "video_frame", "video_summary": {
            "frame_calibration": {"reason": "unverified_visual_usage", "probe_requests": 0}}}
        self.assertIn("Calibration:   unverified", media_lines([frame]))
        frame["video_summary"]["frame_calibration"]["reason"] = "disabled"
        self.assertFalse(any("Calibration:" in line for line in media_lines([frame])))

    def test_video_summary_omits_token_estimates_and_repeated_counts(self):
        frame = {"media_kind": "video_frame", "original": [1344, 768],
                 "transmitted": [768, 439], "encoded_bytes": 1000000,
                 "video_summary": {
                     "sampling": "all_frames", "effective_fps": 24, "eligible_source_fps": 24,
                     "source_count": 362, "analyzed_count": 362, "selected_count": 362,
                     "submitted_count": 362, "estimated_visual_tokens": 286704,
                     "available_tokens": 219726,
                     "frame_calibration": {"reason": "unverified_visual_usage", "probe_requests": 0}}}
        self.assertEqual(media_lines([frame] * 362), [
            "", "Video Frames:  362", "Sampling:      All Frames, 24 frames/s",
            "Calibration:   unverified", "Resolution:    1344x768 -> 768x439",
            "Payload:       362.00 MB"])
        frame["video_summary"]["analyzed_count"] = 0
        self.assertFalse(any(line.startswith("Frames:") for line in media_lines([frame] * 362)))
        frame["video_summary"]["eligible_source_fps"] = 30
        self.assertIn("Source density: 30 frames/s", media_lines([frame] * 362))
        frame["video_summary"]["eligible_source_fps"] = 24.00001
        self.assertFalse(any(line.startswith("Source density:") for line in media_lines([frame] * 362)))

    def test_video_summary_retains_only_distinct_preparation_counts(self):
        frame = {"media_kind": "video_frame", "video_summary": {
            "sampling": "all_frames", "effective_fps": 17.6, "budget_reduced": True,
            "source_count": 362, "analyzed_count": 362, "selected_count": 362,
            "submitted_count": 265, "overflow_adjustments": ["reduced_resolution", "reduced_frames"]}}
        self.assertEqual(media_lines([frame] * 265), [
            "", "Video Frames:  265", "Sampling:      All Frames, 17.6 frames/s",
            "Frames:        362 source", "Adjustments:   reduced_resolution; reduced_frames"])
        frame["video_summary"].update(analyzed_count=300, selected_count=280)
        self.assertIn("Frames:        362 source, 300 analyzed, 280 selected", media_lines([frame] * 265))

    def test_calibration_status_is_short_and_counts_only_actual_probes(self):
        for reason, probes, expected in (
            (None, None, "unverified"), ("", 0, "unverified"),
            ("missing_usage", 1, "unverified (1 probe)"),
            ("calibrated_unknown_revision", 6, "calibrated (6 probes)"),
            ("saved_revision", 0, "saved"), ("native_count_preferred", 0, "provider count"),
        ):
            with self.subTest(reason=reason):
                lines = media_lines([{"media_kind": "video_frame", "video_summary": {
                    "frame_calibration": {"reason": reason, "probe_requests": probes}}}])
                self.assertIn("Calibration:   " + expected, lines)

    def test_small_nonzero_payload_is_not_displayed_as_zero(self):
        self.assertEqual(media_lines([{"encoded_bytes": 1568}]), [
            "", "Images:        1", "Payload:       0.00157 MB"])
        self.assertEqual(media_lines([{"encoded_bytes": 0}]), [
            "", "Images:        1", "Payload:       0.00 MB"])

    def test_sampling_rate_precision_and_unknown_method(self):
        frame = {"media_kind": "video_frame", "video_summary": {
            "sampling": "fixed_fps", "effective_fps": 0.1333333}}
        self.assertEqual(media_lines([frame]), [
            "", "Video Frames:  1", "Sampling:      Fixed temporal, 0.133 frames/s"])
        frame["video_summary"]["effective_fps"] = 4.02
        frame["video_summary"]["sampling"] = "uniform_count"
        self.assertEqual(media_lines([frame]), [
            "", "Video Frames:  1", "Sampling:      Uniform Count, 4.02 frames/s"])
        frame["video_summary"]["sampling"] = "unknown"
        self.assertEqual(media_lines([frame]), ["", "Video Frames:  1"])


if __name__ == "__main__":
    unittest.main()
