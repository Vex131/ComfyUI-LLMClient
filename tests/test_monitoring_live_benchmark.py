"""Offline safety and accounting regressions; no provider requests."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from tests import benchmark_monitoring_live as bench


class LiveBenchmarkTests(unittest.TestCase):
    def test_calibration_rejects_implausible_counts_before_reconstruction(self):
        args = SimpleNamespace(provider="http://fixture", approved_max_context=150000)
        for tokens in (1, 200000):
            with self.subTest(tokens=tokens), patch.object(
                    bench.client, "count_chat", AsyncMock(return_value={
                        "status": "ok", "equivalent": True, "authoritative": True,
                        "tokens": tokens})) as count, patch.object(
                    bench, "prompt_for", wraps=bench.prompt_for) as construct:
                with self.assertRaises(bench.BenchmarkBlocked):
                    asyncio.run(bench.calibrated_payload(None, args, "", "model", 128000, 512))
                self.assertEqual(count.await_count, 1)
                self.assertEqual(construct.call_count, 1)

    def test_calibration_caps_construction_before_next_allocation(self):
        args = SimpleNamespace(provider="http://fixture", approved_max_context=5000)
        with patch.object(bench.client, "count_chat", AsyncMock(return_value={
                "status": "ok", "equivalent": True, "authoritative": True, "tokens": 1024})), \
                patch.object(bench, "prompt_for", wraps=bench.prompt_for) as construct:
            with self.assertRaisesRegex(bench.BenchmarkBlocked, "construction_cap"):
                asyncio.run(bench.calibrated_payload(None, args, "", "model", 4096, 512))
            self.assertEqual(construct.call_count, 1)

    def test_sustained_workload_requests_long_content_not_just_a_higher_limit(self):
        short = bench.prompt_for(4096, "synthetic")
        sustained = bench.prompt_for(4096, "synthetic", sustained=True)
        self.assertIn("160 entries", sustained)
        self.assertIn("100 words", sustained)
        self.assertNotEqual(short, sustained)

    def test_calibration_uses_native_counts_before_generation(self):
        args = SimpleNamespace(provider="http://fixture", approved_max_context=10000)
        measured = {"status": "ok", "equivalent": True, "authoritative": True}
        async def run():
            with patch.object(bench.client, "count_chat", AsyncMock(side_effect=[
                    dict(measured, tokens=2800), dict(measured, tokens=4090)])) as count:
                payload, actual = await bench.calibrated_payload(None, args, "", "model", 4096, 512)
                self.assertEqual(actual, 4090)
                self.assertEqual(count.await_count, 2)
                self.assertGreater(len(payload["messages"][0]["content"]), 16000)
        asyncio.run(run())

    def test_measurement_requires_provider_usage_and_preserves_unknown_cache(self):
        request = {"usage": None, "start": 1, "first": 2, "end": 3, "estimate": 4000}
        self.assertFalse(bench.measurement(request)["valid"])
        request.update(usage={"prompt_tokens": 100, "completion_tokens": 20},
                       raw_usage={"prompt_tokens": 100, "completion_tokens": 20})
        result = bench.measurement(request)
        self.assertTrue(result["valid"])
        self.assertIsNone(result["cached_input_tokens"])
        self.assertIsNone(result["new_input_tokens"])
        request["usage"]["prompt_tokens_details"] = {"cached_tokens": 75}
        result = bench.measurement(request)
        self.assertEqual((result["input_tokens"], result["cached_input_tokens"], result["new_input_tokens"]),
                         (100, 75, 25))

    def test_comparisons_are_paired_only_against_minimal_and_identity_observational(self):
        def row(name, speed, output):
            return dict(target=4096, output_limit=256, block=0, phase="cold_initial",
                        configuration=name, valid=True, decode_tps=speed, output_digest=output,
                        reasoning_digest="r", output_tokens=256, input_tokens=100, cached_input_tokens=0)
        summary = bench.compare([row("minimal", 10, "a"), row("live", 9, "b"),
                                 row("logs_INFO", 8, "a")])
        self.assertAlmostEqual(summary["live"]["median_change_percent"], -10)
        self.assertFalse(summary["live"]["all_output_identity_equal"])
        self.assertEqual(summary["live"]["outcome"], "OBSERVATIONAL_NOT_CAUSAL")
        self.assertAlmostEqual(summary["logs_INFO"]["median_change_percent"], -20)
        self.assertNotIn("minimal", summary)
        self.assertEqual(bench.compare([row("live", 9, "a")]), {})

    def test_caps_and_resources_are_explicit(self):
        with self.assertRaises(SystemExit):
            bench.parse_args(["--provider", "x", "--approved-max-context", "200000", "--targets", "65536"])
        with self.assertRaises(SystemExit):
            bench.parse_args(["--provider", "x", "--approved-max-context", "4096",
                              "--targets", "4096", "--outputs", "256"])
        args = bench.parse_args(["--provider", "x", "--approved-max-context", "4352",
                                 "--targets", "4096", "--outputs", "256"])
        self.assertEqual(args.targets, [4096])

    def test_preflight_failure_is_redacted_and_creates_nested_artifact(self):
        class Response:
            async def __aenter__(self):
                raise RuntimeError("secret provider response")
            async def __aexit__(self, *args):
                return False
        class Session:
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                return False
            def get(self, *_args, **_kwargs):
                return Response()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "result.json"
            args = SimpleNamespace(artifact=path, host="http://host", provider="secret provider key")
            with patch.object(bench.aiohttp, "ClientSession", return_value=Session()):
                result = asyncio.run(bench.benchmark(args))
            text = path.read_text(encoding="utf-8")
            self.assertEqual(result["outcome"], "BLOCKED_PREFLIGHT_OR_RUNTIME_REDACTED")
            self.assertNotIn("secret", text)
            self.assertEqual(json.loads(text)["trials"], [])

    def test_missing_usage_continues_matrix_and_reports_blocked(self):
        class Response:
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                return False
            def raise_for_status(self):
                pass
            async def json(self):
                return {"queue_running": [], "queue_pending": []}
        class Session:
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                return False
            def get(self, *_args, **_kwargs):
                return Response()
        async def metadata(_session, url, _headers):
            return {"model": "private-model", "status": "ok"} if url.endswith("/health") else {}
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(artifact=Path(directory) / "result.json", host="http://host",
                                   provider="http://provider/v1", targets=[4096], outputs=[256],
                                   blocks=1, approved_max_context=5000)
            with patch.object(bench.aiohttp, "ClientSession", return_value=Session()), \
                 patch.object(bench.client, "resolve_key", return_value="secret-key"), \
                 patch.object(bench.client, "probe", AsyncMock(return_value={"ok": True, "profile": "strata",
                     "models": [{"id": "private-model"}], "context": 262144})), \
                 patch.object(bench.client, "_get_json", metadata), \
                 patch.object(bench.client, "count_chat", AsyncMock(return_value={"status": "ok",
                     "equivalent": True, "authoritative": True, "tokens": 4000})), \
                 patch.object(bench, "trial", AsyncMock(return_value={"valid": False, "configuration": "minimal"})):
                result = asyncio.run(bench.benchmark(args))
            # One independent cold calibration, six identical-prefix warm modes.
            self.assertEqual(len(result["trials"]), 7)
            self.assertEqual(result["outcome"], "BLOCKED_INVALID_TRIALS")
            text = args.artifact.read_text(encoding="utf-8")
            self.assertNotIn("secret-key", text)
            self.assertNotIn("private-model", text)


if __name__ == "__main__":
    unittest.main()
