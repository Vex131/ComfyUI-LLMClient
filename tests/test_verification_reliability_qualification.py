"""Qualification accounting and frozen request construction, with no inference."""
import json
import asyncio
import contextlib
import io
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
from tools.qualify_evidence_verification import RELIABILITY_FIXTURE as FIXTURE, assess, trials
from tools import qualify_evidence_verification as runner


class QualificationTests(unittest.TestCase):
    def test_frozen_trials_keep_labels_out_of_request_candidates(self):
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cases = trials(fixture)
        self.assertEqual(len(cases), 18)
        self.assertEqual([c["split"] for c in cases[-4:]], ["heldout"] * 4)
        first = next(c for c in cases if c["id"] == "association")
        repeated = next(c for c in cases if c["id"] == "association-equivalent")
        self.assertEqual([r["text"] for r in first["candidates"]],
                         [r["text"] for r in reversed(repeated["candidates"])])
        self.assertEqual([r["index"] for r in repeated["candidates"]], [51, 109])

    def test_malformed_is_never_a_correct_negative(self):
        case = {"candidates": [{"index": 7, "text": "A source.", "expected": ["unrelated"]}]}
        failed = {"status": "malformed", "candidates": [{"index": 7, "classification": None, "quotes": []}]}
        self.assertFalse(assess(case, failed)["expected_classification"])
        valid = {"status": "ok", "candidates": [{"index": 7, "classification": "unrelated", "quotes": []}],
                 "selected_indices": []}
        self.assertTrue(assess(case, valid)["expected_classification"])
        valid["candidates"] *= 2
        self.assertFalse(assess(case, valid)["valid"])

    def test_reliability_requires_resources_and_preserves_old_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            args = ["--provider", "http://127.0.0.1:9", "--profile", "check",
                    "--output", str(Path(directory, "out.json")), "--fixture", "reliability", "--authorize-live"]
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.main(args)

    def test_missing_remote_state_stops_further_requests(self):
        for states in ({}, {"remote_state": "unknown", "resource_state": "available"},
                       {"remote_state": "completed", "resource_state": "unknown"}):
            calls = []

            async def request(*args):
                calls.append(True)
                return 200, {"status": "ok", "attempts": 1, "attempt_diagnostics": [], **states}

            with tempfile.TemporaryDirectory() as directory, \
                    patch.object(runner, "_reliability_request", side_effect=request), \
                    contextlib.redirect_stdout(io.StringIO()):
                output = Path(directory, "result.json")
                result = runner.main(["--provider", "http://127.0.0.1:9", "--profile", "check",
                    "--output", str(output), "--fixture", "reliability", "--authorize-live", "--resources-confirmed"])
                report = json.loads(output.read_text())
            self.assertEqual(result, 1)
            self.assertEqual(len(calls), 1)
            self.assertEqual(report["stop_reason"], "resource_uncertain")


class DeadlineTests(unittest.IsolatedAsyncioTestCase):
    async def test_total_deadline_interrupts_slow_response_body(self):
        class Response:
            status = 200
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                pass
            @property
            def content(self):
                async def chunks(size):
                    yield b"{"
                    await asyncio.sleep(1)
                    yield b"}"
                return types.SimpleNamespace(iter_chunked=chunks)

        class Session(Response):
            def post(self, *args, **kwargs):
                self_test.assertFalse(kwargs["allow_redirects"])
                return Response()

        self_test = self
        with patch.object(runner.aiohttp, "ClientSession", return_value=Session()):
            with self.assertRaises(TimeoutError):
                await runner._reliability_request("http://127.0.0.1:9", {}, {}, .01)
