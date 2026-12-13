"""Offline checks for the focused live observation runner; no inference."""
import unittest

from tests.benchmark_monitoring_live import INTERVAL_CONFIGS, Sink, parse_args


class LiveIntervalBenchmarkTests(unittest.IsolatedAsyncioTestCase):
    async def test_focused_configs_and_bounded_metadata_sink(self):
        args = parse_args(["--provider", "http://localhost:8080/v1",
                           "--approved-max-context", "65536", "--interval-comparison",
                           "--targets", "32768", "--outputs", "2048", "--blocks", "1"])
        self.assertTrue(args.interval_comparison)
        self.assertEqual([config[4] for config in INTERVAL_CONFIGS], [None, 0.25, 1.0])
        sink = Sink()
        for index in range(10002):
            await sink.send_json("llmclient-execution", {
                "elapsed_ms": index, "stage": "response", "request_index": 1,
                "private": "not retained",
            }, "local")
        self.assertEqual(sink.count, 10002)
        self.assertEqual(len(sink.measurements), 10000)
        self.assertEqual(sink.measurements[0], (0, "response", 1))
        await sink.send_json("llmclient-execution", {"stage": "completed"}, "local")
        self.assertTrue(sink.terminal.is_set())
