"""Offline qualification accounting and bounded preflight, never provider inference."""
import json
import copy
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from services.retrieval import verification
from tools import qualify_evidence_verification as runner


class ScaleQualificationTests(unittest.TestCase):
    def setUp(self):
        fixture = json.loads(runner.SCALE_FIXTURE.read_text(encoding="utf-8"))
        self.cases = runner.scale_cases(fixture)

    def test_explicit_selection_separate_from_permissive_classification(self):
        self.assertEqual([len(c["candidates"]) for c in self.cases], [6, 16, 32])
        for case in self.cases:
            candidates = []
            for row in reversed(case["candidates"]):
                # The third row permits contradictory, but explicitly should not be selected.
                label = "contradictory" if row["expected"][0] == "contradictory" or len(row["expected"]) > 1 else row["expected"][0]
                candidates.append({"index": row["index"], "classification": label,
                                   "quotes": [row["text"]] if label in runner.ACCEPTED else []})
            result = {"status": "ok", "candidates": candidates,
                      "selected_indices": [r["index"] for r in candidates if r["classification"] in runner.ACCEPTED]}
            measured = runner.assess(case, result)
            self.assertTrue(measured["mapping"])
            self.assertTrue(measured["grounded"])
            self.assertTrue(measured["expected_classification"])
            self.assertFalse(measured["expected_selection"])
            self.assertGreater(measured["false_accept_count"], 0)
            self.assertEqual(measured["false_reject_count"], 0)
            candidates[0]["quotes"] = ["fabricated"]
            measured = runner.assess(case, result)
            self.assertTrue(measured["mapping"])
            self.assertFalse(measured["grounded"])
            self.assertIsNone(measured["expected_selection"])
            candidates[0]["index"] = candidates[1]["index"]
            measured = runner.assess(case, result)
            self.assertFalse(measured["mapping"])
            self.assertIsNone(measured["grounded"])

    def test_false_reject_and_unlabeled_legacy(self):
        row = self.cases[0]["candidates"][0]
        response = {"status": "ok", "candidates": [
            {"index": row["index"], "classification": "unrelated", "quotes": []}], "selected_indices": []}
        measured = runner.assess({"candidates": [row]}, response)
        self.assertEqual(measured["false_reject_count"], 1)
        legacy = dict(row)
        del legacy["expected_selected"]
        self.assertIsNone(runner.assess({"candidates": [legacy]}, response)["expected_selection"])

    def test_reliability_report_separates_selection_from_permitted_class(self):
        row = self.cases[0]["candidates"][2]
        fixture = {"config": {}, "equivalence_repeats": [], "cases": [{
            "id": "selection", "split": "primary", "query": "query", "candidates": [row]}]}

        async def response(*args):
            return 200, {"status": "ok", "attempts": 1, "attempt_diagnostics": [],
                         "remote_state": "completed", "resource_state": "available",
                         "selected_indices": [row["index"]], "candidates": [{
                             "index": row["index"], "classification": "contradictory",
                             "quotes": [row["text"]]}]}

        with tempfile.TemporaryDirectory() as directory:
            fixture_path = Path(directory, "fixture.json")
            fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
            output = Path(directory, "output.json")
            with patch.object(runner, "RELIABILITY_FIXTURE", fixture_path), \
                    patch.object(runner, "_reliability_request", side_effect=response), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = runner.main(["--provider", "http://127.0.0.1:9", "--profile", "check",
                                    "--output", str(output), "--fixture", "reliability",
                                    "--authorize-live", "--resources-confirmed"])
            summary = json.loads(output.read_text(encoding="utf-8"))["summary"]
        self.assertEqual((summary["classification_correct_candidates"],
                          summary["classification_labeled_candidates"]), (1, 1))
        self.assertEqual((summary["selection_correct_candidates"],
                          summary["selection_labeled_candidates"]), (0, 1))
        self.assertEqual(summary["false_accept_count"], 1)
        self.assertEqual(code, 1)

    def test_preflight_uses_resolved_output_and_whole_candidate_coverage(self):
        case = self.cases[-1]
        config = {"profile": "test", "max_candidates": 32}
        with patch.object(verification, "_resolve", return_value=(None, {"max_output_tokens": 1}, None, None, 8192, None)), \
                patch.object(verification, "prepare_candidates") as prepare:
            self.assertEqual(runner.scale_preflight(case, config)["reason"], "output_budget")
            prepare.assert_not_called()
        with patch.object(verification, "_resolve", return_value=(None, {"max_output_tokens": 100000}, None, None, 100000, None)), \
                patch.object(verification, "prepare_candidates", return_value=([], {"limiting_reason": "context_budget"})):
            self.assertEqual(runner.scale_preflight(case, config)["reason"], "context_budget")
            self.assertFalse(runner.scale_preflight(case, config)["fits"])

    def test_real_preflight_input_budget_without_inference(self):
        config = {"profile": "test", "max_candidates": 32, "evidence_policy": "strict"}
        model = {"base_url": "http://127.0.0.1:9", "model": "fixture"}
        with patch.object(verification.settings, "load_settings", return_value={}), \
                patch.object(verification, "_resolve",
                             return_value=(model, {"max_output_tokens": 10000}, None, None, 100000, None)):
            for case in self.cases:
                self.assertTrue(runner.scale_preflight(case, config)["fits"])
        with patch.object(verification.settings, "load_settings", return_value={}), \
                patch.object(verification, "_resolve",
                             return_value=(model, {"max_output_tokens": 10000}, None, None, 11000, None)):
            self.assertFalse(runner.scale_preflight(self.cases[-1], config)["fits"])

    def test_real_parser_mapping_completeness_and_exact_grounding_at_each_size(self):
        for case in self.cases:
            with self.subTest(size=len(case["candidates"])):
                items = [{"index": row["index"], "text": row["text"]} for row in case["candidates"]]
                rows = [{"index": item["index"], "classification": "supporting",
                         "quotes": [item["text"]], "explanation": "Synthetic response."}
                        for item in reversed(items)]
                parsed = verification._parse(json.dumps({"candidates": rows}), items, True)
                self.assertEqual([row["index"] for row in parsed], [item["index"] for item in items])
                self.assertEqual([row["quotes"][0] for row in parsed], [item["text"] for item in items])
                incomplete = rows[:-1]
                duplicate = copy.deepcopy(rows)
                duplicate[0]["index"] = duplicate[1]["index"]
                ungrounded = copy.deepcopy(rows)
                ungrounded[0]["quotes"] = ["fabricated quote"]
                wrong_source = copy.deepcopy(rows)
                wrong_source[0]["quotes"] = [items[0]["text"]]
                for invalid in (incomplete, duplicate, ungrounded, wrong_source):
                    with self.assertRaises(verification._InvalidResponse):
                        verification._parse(json.dumps({"candidates": invalid}), items, True)


if __name__ == "__main__":
    unittest.main()
