"""The development runner refuses implicit live inference."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import qualify_evidence_verification as runner


class VerificationRunnerTests(unittest.TestCase):
    def test_authorization_required_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory, "results.json")
            args = ["--provider", "http://127.0.0.1:9", "--profile", "check", "--output", str(output)]
            with patch.object(runner.urllib.request, "urlopen", side_effect=AssertionError("live request")), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.main(args)
            output.write_text("previous evidence")
            with patch.object(runner.urllib.request, "urlopen", side_effect=AssertionError("live request")), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.main([*args, "--authorize-live"])
            self.assertEqual(output.read_text(), "previous evidence")

    def test_failures_are_partial_not_discrimination_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory, "results.json")
            with patch.object(runner.urllib.request, "urlopen", side_effect=OSError("private details")), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = runner.main(["--provider", "http://127.0.0.1:9", "--profile", "check",
                                    "--output", str(output), "--authorize-live"])
            result = json.loads(output.read_text())
            self.assertEqual(code, 1)
            self.assertEqual(result["status"], "PARTIAL")
            self.assertEqual(result["qualified"], 0)
            self.assertEqual(result["cases"], 15)
            self.assertNotIn("private details", output.read_text())

    def test_heldout_batches_fixed_selection_and_metrics_offline(self):
        rows = json.loads(runner.HELDOUT_FIXTURE.read_text(encoding="utf-8"))
        requests = []

        class Response:
            def __init__(self, payload):
                self.payload = payload
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def read(self, limit):
                return json.dumps(self.payload).encode()

        def request(req, timeout):
            body = json.loads(req.data)
            requests.append(body)
            index = len(requests) - 1
            if index == 1:
                return Response({"status": "malformed", "candidates": []})
            return Response({"status": "ok", "candidates": [
                {"index": i, "classification": item["label"], "quotes": [item["text"]]}
                for i, item in enumerate(rows[index]["candidates"])],
                "selected_indices": [i for i, item in enumerate(rows[index]["candidates"])
                                     if item["label"] in runner.ACCEPTED]})

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(runner.urllib.request, "urlopen", side_effect=request), \
                contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory, "results.json")
            code = runner.main(["--provider", "http://127.0.0.1:9", "--profile", "check",
                                "--output", str(output), "--authorize-live",
                                "--fixture", "heldout", "--evidence-policy", "strict"])
            result = json.loads(output.read_text())
        self.assertEqual(code, 1)
        self.assertEqual((result["cases"], result["qualified"]), (9, 6))
        self.assertEqual(result["malformed_rate"], 1 / 3)
        self.assertEqual(result["grounding_failure_rate"], 0)
        self.assertEqual(result["error_rate"], 1 / 3)
        self.assertGreaterEqual(result["mean_latency_seconds"], 0)
        self.assertEqual(len(requests), 3)
        for body in requests:
            self.assertEqual(set(body["config"]["accepted_classes"]), {"supporting", "contradictory"})
            self.assertEqual(body["config"]["evidence_policy"], "strict")
            self.assertNotIn("label", json.dumps(body))

    def test_independent_mapping_quotes_and_selection(self):
        items = [{"text": "x ... "}, {"text": "other"}]
        good = {"status": "ok", "candidates": [
            {"index": 1, "classification": "unrelated", "quotes": []},
            {"index": 0, "classification": "supporting", "quotes": ["x"]}],
            "selected_indices": [0]}
        self.assertEqual(runner.validate_response(good, items, "strict")[0], "ok")
        for candidates, selection, status in (
            ([{"index": True, "classification": "supporting", "quotes": ["x"]}, good["candidates"][0]], [1], "invalid_response"),
            ([{"index": 0, "classification": "supporting", "quotes": ["made up"]}, good["candidates"][0]], [0], "invalid_response"),
            ([{"index": 0, "classification": "supporting", "quotes": ["x", " ... "]}, good["candidates"][0]], [0], "ungrounded"),
            (good["candidates"], [], "invalid_response"),
            (good["candidates"], [True], "invalid_response"),
        ):
            with self.subTest(status=status, selection=selection):
                self.assertEqual(runner.validate_response({"status": "ok", "candidates": candidates,
                                                           "selected_indices": selection}, items, "strict")[0], status)
        empty = {"status": "ok", "candidates": [{"index": 0, "classification": "unrelated",
                                                   "quotes": []}], "selected_indices": []}
        self.assertEqual(runner.validate_response(empty, [items[0]], "strict")[0], "ok")

    def test_http_error_status_and_false_selection_metrics(self):
        rows = json.loads(runner.HELDOUT_FIXTURE.read_text(encoding="utf-8"))
        calls = 0
        class Response:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def read(self, limit):
                return json.dumps({"status": "ok", "candidates": [
                    {"index": 0, "classification": "unrelated", "quotes": []},
                    {"index": 1, "classification": "unrelated", "quotes": []},
                    {"index": 2, "classification": "supporting",
                     "quotes": [rows[0]["candidates"][2]["text"]]}],
                    "selected_indices": [2]}).encode()
        def request(req, timeout):
            nonlocal calls
            calls += 1
            if calls == 1:
                return Response()
            payload = json.dumps({"status": "ungrounded" if calls == 2 else "timeout",
                                  "secret": "private body"}).encode()
            raise runner.urllib.error.HTTPError(req.full_url, 503, "private reason", {},
                                                io.BytesIO(payload))
        with tempfile.TemporaryDirectory() as directory, patch.object(
                runner.urllib.request, "urlopen", side_effect=request), contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory, "result.json")
            runner.main(["--provider", "http://127.0.0.1:9", "--profile", "check",
                         "--output", str(output), "--authorize-live", "--fixture", "heldout",
                         "--evidence-policy", "strict"])
            report = json.loads(output.read_text())
            self.assertNotIn("private", output.read_text())
        self.assertEqual((report["false_accept_count"], report["false_reject_count"]), (1, 2))
        self.assertEqual(report["grounding_failure_rate"], 1 / 3)
        self.assertEqual(report["provider_failure_rate"], 1 / 3)
        self.assertEqual(report["trials"][2]["quotes"], [rows[0]["candidates"][2]["text"]])
        self.assertEqual(report["requests"][0]["output_token_usage"], "UNVERIFIED")
        self.assertGreater(report["requests"][0]["request_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
