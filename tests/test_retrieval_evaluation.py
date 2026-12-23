import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path


class EvaluationTests(unittest.TestCase):
    def test_labelled_fixture_reports_failures_without_claiming_model_quality(self):
        path = Path(__file__).with_name("evaluate_retrieval.py")
        spec = importlib.util.spec_from_file_location("retrieval_evaluation_fixture", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory, "result.json")
            module.main(["--synthetic", "--output", str(output)])
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertTrue(report["synthetic"])
        self.assertIn("NOT REAL MODEL QUALITY", report["qualification"])
        for result in report["results"].values():
            self.assertEqual(len(result["cases"]), 11)
            self.assertTrue(any(case["unsupported_results"] for case in result["cases"]
                                if case["category"] == "missing-evidence")
                            or result is report["results"]["lexical"])
