"""Offline regression of benchmark data contracts; never calls a live provider."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tests.benchmark_monitoring_replay import CONFIGURATIONS, benchmark, stream_fixture, summarize


class ReplayInfrastructureTests(unittest.TestCase):
    def test_identical_fixture_and_boundaries(self):
        fixture = list(stream_fixture(1500))
        self.assertEqual(fixture, list(stream_fixture(1500)))
        self.assertEqual(sum(kind == "chunk" for _, kind, _ in fixture), 1500)
        self.assertEqual(sum(kind == "start" for _, kind, _ in fixture), 3)
        self.assertEqual(sum(kind == "end" for _, kind, _ in fixture), 3)
        self.assertEqual(fixture[-1][0], 30)
        encoded = json.dumps(fixture)
        for needed in ("reasoning_content", "content", "tool_calls", "usage"):
            self.assertIn(needed, encoded)
        for sensitive in ("api_key", "Authorization", "signature", "session"):
            self.assertNotIn(sensitive, encoded)

    def test_all_four_modes_and_debug_variants(self):
        self.assertEqual({(live, logs) for _, live, logs, _ in CONFIGURATIONS},
                         {(False, False), (True, False), (False, True), (True, True)})
        for bad in (0, 299, 301):
            with self.assertRaises(ValueError):
                list(stream_fixture(bad))

    def test_comparison_uses_minimal_not_first_row(self):
        rows = []
        for name, *_ in CONFIGURATIONS:
            for index in range(3):
                rows.append({"configuration": name, "replay_wall_ms": 10 if name == "minimal" else 11,
                             "event_handler_cpu_ms": 2 if name == "minimal" else 3,
                             "events_emitted": 1, "log_messages": 0, "debug_messages": index})
        result = summarize(list(reversed(rows)))
        self.assertAlmostEqual(result["monitoring"]["wall_difference_vs_minimal_percent"], 10)
        self.assertEqual(result["minimal"]["wall_difference_vs_minimal_percent"], 0)
        self.assertEqual(result["full_DEBUG"]["incremental_handler_cpu_ms"], 1)
        self.assertEqual(result["minimal"]["trials"], 3)


class ReplayRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_actual_reporting_websocket_and_nested_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "evidence" / "replay.json"
            report = await benchmark(SimpleNamespace(chunks=1500, repeats=3, artifact=path))
            self.assertEqual(report["outcome"], "VALID_ISOLATED_REPLAY", report["invalid_reasons"])
            self.assertTrue(path.is_file())
            self.assertEqual(len(report["trials"]), 18)
            for row in report["trials"]:
                self.assertEqual(row["events_received"], row["events_emitted"])
                if not row["live_stats"]:
                    self.assertEqual(row["events_emitted"], 1)
                if not row["console_logs"]:
                    self.assertEqual(row["log_messages"], 0)
                if row["console_logs"] and row["log_level"] == "DEBUG":
                    self.assertGreaterEqual(row["debug_messages"], 2)
