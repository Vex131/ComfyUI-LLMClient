"""Pure helper checks for the opt-in live qualification tool; no provider contact."""
import unittest

from tests.qualify_session_continuity import assess_reuse, evidence_text, inputs, measurement, metric


class SessionQualificationTests(unittest.TestCase):
    def test_baseline_does_not_warm_the_chained_long_prefix(self):
        native = evidence_text(16384, "a" * 32)
        chained = evidence_text(16384, "b" * 32)
        self.assertEqual(len(native), len(chained))
        self.assertNotEqual(native, chained)
        self.assertLess(next(i for i, pair in enumerate(zip(native, chained)) if pair[0] != pair[1]), 100)

    def test_eligible_reuse_requires_valid_compatible_provider_evidence(self):
        reason = "provider_reported_current_request_cache_tokens"
        self.assertEqual(assess_reuse(10000, 10010, 9999, 11, status="partial",
                                     reason=reason)["outcome"], "PASS")
        cases = [
            (100, 110, 200, 0, "partial", reason),
            (100, 110, 100, 50, "partial", reason),
            (100, 110, 100, 10, "invalidated", "structural_prefix_changed"),
            (100, 110, 100, 10, "unverified", "structural_prefix_matches"),
            (100, 110, 100, None, "partial", reason),
            (100, 110, True, 10, "partial", reason),
            (100, 110, 100, 10, "reused", reason),
        ]
        for eligible, total, cached, new, status, why in cases:
            with self.subTest(counts=(eligible, total, cached, new), status=status):
                self.assertEqual(assess_reuse(eligible, total, cached, new, status=status,
                                             reason=why)["outcome"], "UNVERIFIED")
        # Naive cached/eligible = 100% would falsely pass; cached suffix input
        # cannot be counted as evidence of inherited reuse.
        bound = assess_reuse(100, 200, 100, 100, status="partial", reason=reason)
        self.assertEqual(bound["outcome"], "BELOW_TARGET")
        self.assertEqual(bound["eligible_cached_tokens_lower_bound"], 0)

    def test_metrics_retain_unknowns_and_do_not_infer_cache_from_speed(self):
        request = {"usage": {"prompt_tokens": 100}, "start": 1, "first": 2, "end": 3,
                   "timings": {"prompt_ms": 42}}
        measured = measurement(request)
        self.assertIsNone(measured["cached_input_tokens"])
        self.assertIsNone(measured["new_input_tokens"])
        self.assertEqual(measured["prompt_processing_ms"], 42)
        request["usage"]["prompt_tokens_details"] = {"cached_tokens": 90}
        self.assertEqual(measurement(request)["new_input_tokens"], 10)
        request["usage"]["prompt_tokens_details"]["cached_tokens"] = 200
        self.assertIsNone(measurement(request)["new_input_tokens"])
        request["usage"] = {"prompt_tokens": 1010, "prompt_tokens_details": {"cached_tokens": 1000},
                            "noncached_input_tokens": 1010}
        self.assertIsNone(measurement(request)["input_tokens"])
        self.assertIsNone(measurement(request)["new_input_tokens"])
        request["usage"] = {}
        request["native_count"] = {"status": "ok", "tokens": 1000,
                                   "authoritative": True, "equivalent": True}
        self.assertIsNone(measurement(request)["input_tokens"],
                          "An exact native count is not completed provider-reported input.")

    def test_statistics_parser_and_independent_test_ids(self):
        self.assertEqual(metric("Context:    16,384 / 262,144\n", "Context"), 16384)
        self.assertEqual(metric("TTFT:       0.04 s\n", "TTFT"), .04)
        self.assertIsNone(metric("PP:         N/A\n", "PP"))
        first = inputs("http://localhost/v1", "model", "prompt")
        second = inputs("http://localhost/v1", "model", "next", session=["1", 2])
        self.assertNotEqual(first["sessions"], second["sessions"])
        self.assertFalse(first["memory"])
        self.assertEqual(second["session"], ["1", 2])
