"""Current-only reciprocal temporal configuration and float boundaries."""
import unittest
from fractions import Fraction

from services.video_config import DEFAULT_SETTINGS, resolve_video_config
from services.video_sampling import temporal_count, temporal_rate


class TemporalUnitTests(unittest.TestCase):
    def test_reciprocal_rates_and_count_boundaries(self):
        for count in (60, 180, 270, 800):
            fps = temporal_rate(count / 888)
            interval = temporal_rate(888 / count, interval=True)
            self.assertEqual(fps, interval)
            self.assertEqual(temporal_count(888, fps), count)
        for fps, seconds in ((2, .5), (.1, 10), (.2, 5), (1 / 60, 60)):
            self.assertEqual(temporal_rate(fps), temporal_rate(seconds, interval=True))

    def test_small_rates_are_not_rounded_to_zero(self):
        self.assertGreater(temporal_rate(1e-15), 0)
        self.assertEqual(temporal_count(888, temporal_rate(1e-15)), 1)
        self.assertEqual(temporal_count(10, temporal_rate(.2000001)), 3)

    def test_inactive_numeric_value_does_not_affect_active_units(self):
        defaults = DEFAULT_SETTINGS.as_dict()
        value = resolve_video_config(dict(defaults, sampling_unit="interval_seconds",
                                          sample_fps=float("nan"), interval_seconds=60))
        self.assertEqual(value.sample_fps, defaults["sample_fps"])
        self.assertEqual(value.interval_seconds, 60)
        value = resolve_video_config(dict(defaults, interval_seconds=float("nan")))
        self.assertEqual(value.interval_seconds, defaults["interval_seconds"])

    def test_current_catalog_rejects_removed_shapes_and_methods(self):
        defaults = DEFAULT_SETTINGS.as_dict()
        for name in ("smart_adaptive", "adaptive_motion", "scene_detection", "fixed_interval"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                resolve_video_config(dict(defaults, sampling=name))
        with self.assertRaises(ValueError):
            resolve_video_config(dict(defaults, minimum_fps=.1))
        with self.assertRaises(ValueError):
            resolve_video_config(dict(defaults, sampling_unit="seconds"))
        with self.assertRaises(ValueError):
            resolve_video_config(dict(defaults, device="cpu"))
