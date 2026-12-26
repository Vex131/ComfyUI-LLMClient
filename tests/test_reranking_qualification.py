import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import qualify_reranking as q


def response(count, uuid="GPU-test"):
    return {"model": q.MODEL, "canonical_model": q.MODEL, "actual_precision": "bf16",
            "revision": "a" * 64, "identity": "b" * 64,
            "device": "cuda:0", "physical_device": {"uuid": uuid},
            "instruction_supported": True, "custom_instruction_applied": True,
            "results": [{"index": i, "relevance_score": 1.0 - i / 100}
                        for i in range(count)],
            "batches": [{"candidates": count, "padded_tokens": count * 5}]}


class QualificationTests(unittest.TestCase):
    def test_frozen_cases(self):
        cases = json.loads(q.FIXTURE.read_text(encoding="utf-8"))["cases"]
        self.assertEqual({c["id"] for c in cases}, {
            "transformation", "similar_identities", "orchard_wildfire", "negation",
            "hypothetical", "dream", "implicit_physician", "nonhuman_anthro_feral",
            "historical_current_clothing", "misleading_headings"})
        for case in cases:
            self.assertIn(0, [d["grade"] for d in case["documents"]])
            self.assertIn(2, [d["grade"] for d in case["documents"]])
            self.assertNotIn("score", json.dumps(case))
        for case in (c for c in cases if c["id"] in ("negation", "dream", "hypothetical", "orchard_wildfire")):
            self.assertTrue(any(d.get("contradiction") and d["grade"] > 0 for d in case["documents"]))

    def test_refuses_network_without_authorization(self):
        with patch.object(q, "request", side_effect=AssertionError("network")), self.assertRaises(SystemExit):
            q.main([])

    def test_response_validation(self):
        valid = response(4)
        q.validate_rerank(valid, 4, 4, "GPU-test", False)
        short = response(4)
        short["results"] = short["results"][:2]
        q.validate_rerank(short, 4, 2, "GPU-test", False)
        for change in ("duplicate", "nan", "bad_index", "bad_batch", "uuid", "precision",
                       "revision", "identity"):
            value = response(4)
            if change == "duplicate":
                value["results"][1]["index"] = 0
            elif change == "nan":
                value["results"][0]["relevance_score"] = float("nan")
            elif change == "bad_index":
                value["results"][0]["index"] = 4
            elif change == "bad_batch":
                value["batches"][0]["candidates"] = 32
            elif change == "uuid":
                value["physical_device"]["uuid"] = "wrong"
            elif change == "precision":
                value["actual_precision"] = "fp32"
            else:
                value.pop(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                q.validate_rerank(value, 4, 4, "GPU-test", False)
        # A 32-candidate request may legitimately use smaller tensor batches.
        value = response(32)
        value["batches"] = [{"candidates": 8, "padded_tokens": 80}] * 4
        q.validate_rerank(value, 32, 32, "GPU-test", False)

    def test_mocked_entrypoint_and_partial_failure(self):
        calls = []
        def fake(base, path, body=None):
            calls.append((path, body))
            if path == "/queue":
                return {"queue_running": [], "queue_pending": []}
            if path.endswith("/models"):
                return {"data": [{"id": q.MODEL, "installed": True, "externally_enabled": True}]}
            if path.endswith("/status"):
                return {"runtime": {}}
            if path.endswith("/embeddings"):
                return {"model": q.EMBED, "identity": "597697" + "a" * 58, "revision": "d7f447" + "b" * 58,
                        "device": "cpu", "data": [{"index": 0, "embedding": [1.] * 384}]}
            return response(len(body["documents"]))
        with tempfile.TemporaryDirectory() as directory, patch.object(q, "request", side_effect=fake):
            output = Path(directory) / "results.json"
            self.assertEqual(q.main(["--authorize-live", "--expected-gpu-uuid", "GPU-test",
                                     "--expected-embedding-identity", "597697" + "a" * 58,
                                     "--expected-embedding-revision", "d7f447" + "b" * 58,
                                     "--output", str(output)]), 0)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(result["benchmarks"]), 10)
            self.assertEqual(len(result["narrative"]), 20)
            self.assertEqual(calls[3][0], "/llmclient/v1/rerank")
            self.assertTrue(all("device" not in b and "precision" not in b for _, b in calls if b))
            self.assertEqual(result["first_inference"]["cold"], "unknown")
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["execution_status"], "complete")
        with tempfile.TemporaryDirectory() as directory, patch.object(q, "request", side_effect=RuntimeError("secret")):
            output = Path(directory) / "partial.json"
            self.assertEqual(q.main(["--authorize-live", "--output", str(output)]), 1)
            self.assertEqual(json.loads(output.read_text())["status"], "incomplete")
            self.assertNotIn("secret", output.read_text())

    def test_private_authentication_is_optional_and_never_retained(self):
        import io
        import os
        class Opener:
            def open(self, req, **kwargs):
                self.request = req
                return io.BytesIO(b'{"ok":true}')
        opener = Opener()
        with patch.object(q.urllib.request, "build_opener", return_value=opener), \
                patch.dict(os.environ, {"COMFYUI_LLMCLIENT_QUALIFICATION_TOKEN": "fixture-secret"}):
            self.assertEqual(q.request("http://fixture", "/llmclient/v1/models"), {"ok": True})
            self.assertEqual(opener.request.get_header("Authorization"), "Bearer fixture-secret")
            q.request("http://fixture", "/queue")
            self.assertIsNone(opener.request.get_header("Authorization"))
        with patch.object(q.urllib.request, "build_opener", return_value=opener), \
                patch.dict(os.environ, {"COMFYUI_LLMCLIENT_QUALIFICATION_TOKEN": ""}):
            q.request("http://fixture", "/llmclient/v1/models")
            self.assertIsNone(opener.request.get_header("Authorization"))


if __name__ == "__main__":
    unittest.main()
