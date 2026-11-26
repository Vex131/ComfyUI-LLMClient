import unittest
from unittest.mock import patch

from providers.stats import RunStats


class RunStatsTests(unittest.TestCase):
    def test_exact_compact_normal_output(self):
        with patch("providers.stats.time.monotonic", side_effect=[0, 1, 2, 4, 7]):
            stats = RunStats(1000)
            request = stats.start({"messages": [{"role": "user", "content": "hello"}]})
            stats.chunk(request, {
                "choices": [{"delta": {"content": "answer"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                          "prompt_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 0},
                          "completion_tokens_details": {"reasoning_tokens": 5}},
                "timings": {"prompt_n": 70, "prompt_ms": 1000},
            })
            stats.finish(request)
            result = stats.render()
        self.assertEqual(result, "\n".join([
            "Context:    100 / 1,000",
            "Steps:      1",
            "Input:      70",
            "Output:     15",
            "Reasoning:  5",
            "Cache Read: 30",
            "Cache Rate: 30.0%",
            "Total:      120",
            "",
            "TPS:        10.0 tok/s",
            "PP:         70.0 tok/s",
            "TTFT:       1.00 s",
            "Run Time:   00:00:07",
        ]))

    def test_provenance_never_appears_in_normal_statistics(self):
        stats = RunStats(model_key="m")
        messages = [{"role": "user", "content": "first"}]
        first = stats.start({"messages": messages})
        stats.chunk(first, {"usage": {"prompt_tokens": 42}})
        stats.finish(first)
        stats.start({"messages": messages + [{"role": "user", "content": "next"}]})
        for forbidden in ("Context source:", "Last request plan:", "retrospective planning",
                          "not certified preflight", "provider-measured prefix + estimated suffix"):
            self.assertNotIn(forbidden, stats.render())

    def test_native_plan_does_not_fabricate_completed_usage(self):
        stats = RunStats()
        request = stats.start({"messages": [{"role": "user", "content": "hello"}]})
        request["native_count"] = {"status": "ok", "tokens": 65, "capacity": 204000,
                                   "equivalent": True, "authoritative": True}
        stats.finish(request)
        result = stats.render()
        self.assertIn("Context:    65 / 204,000", result)
        self.assertIn("Input:      65", result)
        for field in ("Total:      ", "Cache Rate: "):
            self.assertIn(field + "N/A", result)
        self.assertIsNone(stats.last_anchor())
        request["native_count"]["equivalent"] = False
        self.assertIn("Context:    ~65 / 204,000", stats.render())
        stats.chunk(request, {"usage": {"prompt_tokens": 70}})
        self.assertIn("Context:    70 / 204,000", stats.render())
        self.assertEqual(stats.last_anchor()["tokens"], 70)

    def test_explicit_capacity_wins_and_invalid_native_values_are_ignored(self):
        stats = RunStats(1024)
        request = stats.start({"messages": [{"role": "user", "content": "hello"}]})
        request["native_count"] = {"status": "ok", "tokens": 65, "capacity": 204000, "equivalent": True}
        stats.finish(request)
        self.assertIn("Context:    65 / 1,024", stats.render())
        for invalid in (True, -1, "65", None):
            request["native_count"]["tokens"] = invalid
            self.assertIn("Context:    ~", stats.render())
        stats.max_context = -1
        request["native_count"]["capacity"] = True
        self.assertIn(" / N/A", stats.render())

    def test_capacity_is_available_without_native_count(self):
        stats = RunStats(-1)
        request = stats.start({"messages": [{"role": "user", "content": "hello"}]})
        request["provider_capacity"] = 204000
        stats.chunk(request, {"usage": {"prompt_tokens": 10030}})
        stats.finish(request)
        self.assertIn("Context:    10,030 / 204,000", stats.render())
        self.assertEqual(stats.max_context, -1)
        self.assertIn("Input:      10,030", stats.render())

    def test_usage_normalizes_cache_and_reasoning_without_double_counting(self):
        stats = RunStats()
        request = stats.start({"messages": []})
        stats.chunk(request, {"usage": {"input_tokens": 40, "cache_read_input_tokens": 30,
                                       "cache_creation_input_tokens": 10, "output_tokens": 20,
                                       "reasoning_tokens": 5}})
        stats.finish(request)
        self.assertEqual(stats.last_anchor()["tokens"], 80)
        result = stats.render()
        for expected in ("Context:    80", "Input:      40", "Cache Read: 30",
                         "Cache Rate: 37.5%", "Output:     15", "Reasoning:  5", "Total:      100"):
            self.assertIn(expected, result)
        self.assertNotIn("Cache Write:", result)
        self.assertEqual(request["raw_usage"]["cache_creation_input_tokens"], 10)
        self.assertEqual(request["usage"]["prompt_tokens_details"]["cache_write_tokens"], 10)

    def test_openai_inclusive_breakdowns_are_disjoint_and_total_not_billing(self):
        stats = RunStats()
        request = stats.start({"messages": []})
        stats.chunk(request, {"usage": {"prompt_tokens": 100, "completion_tokens": 40,
                                       "total_tokens": 140,
                                       "prompt_tokens_details": {"cached_tokens": 50, "cache_write_tokens": 10},
                                       "completion_tokens_details": {"reasoning_tokens": 20}}})
        stats.finish(request)
        self.assertEqual(stats.last_anchor()["tokens"], 100)
        for expected in ("Input:      40", "Output:     20", "Reasoning:  20",
                         "Cache Read: 50", "Cache Rate: 50.0%", "Total:      140"):
            self.assertIn(expected, stats.render())
        self.assertNotIn("Cache Write:", stats.render())
        self.assertEqual(request["usage"]["prompt_tokens_details"]["cache_write_tokens"], 10)

    def test_disjoint_input_output_without_cache_details_remain_partial(self):
        stats = RunStats()
        request = stats.start({"messages": []})
        stats.chunk(request, {"usage": {"input_tokens": 40, "output_tokens": 20}})
        stats.finish(request)
        self.assertIsNone(stats.last_anchor())
        self.assertIn("Input:      40", stats.render())
        self.assertIn("Cache Read: N/A", stats.render())
        self.assertNotIn("Cache Write:", stats.render())
        self.assertIn("Total:      ~60", stats.render())

    def test_partial_disjoint_usage_does_not_invent_prompt_total(self):
        stats = RunStats()
        request = stats.start({"messages": []})
        stats.chunk(request, {"usage": {"input_tokens": 40, "cache_read_input_tokens": 30}})
        stats.finish(request)
        self.assertIsNone(stats.last_anchor())
        self.assertIn("Input:      40", stats.render())
        self.assertEqual(request["estimate"].provenance, "estimated")
        self.assertEqual(request["raw_usage"]["input_tokens"], 40)

    def test_usage_provenance_separates_completed_measurement_and_outbound_plan(self):
        stats = RunStats(model_key="m")
        first_messages = [{"role": "user", "content": "first"}]
        first = stats.start({"messages": first_messages})
        stats.chunk(first, {"usage": {"prompt_tokens": 100, "completion_tokens": 12,
                                      "prompt_tokens_details": {"cached_tokens": 30},
                                      "completion_tokens_details": {"reasoning_tokens": 4}}})
        stats.finish(first)
        second = stats.start({"messages": first_messages + [{"role": "assistant", "content": "answer"}]})
        stats.chunk(second, {"usage": {"prompt_tokens": 110, "completion_tokens": 10}})
        stats.finish(second)
        result = stats.render()
        self.assertIn("Context:    110", result)
        self.assertEqual(second["estimate"].provenance, "provider-measured prefix + estimated suffix")
        self.assertEqual(stats.last_anchor()["tokens"], 110)

    def test_unfinished_last_request_has_its_own_plan(self):
        stats = RunStats(model_key="m")
        first_messages = [{"role": "user", "content": "first"}]
        first = stats.start({"messages": first_messages})
        stats.chunk(first, {"usage": {"prompt_tokens": 100}})
        stats.finish(first)
        second = stats.start({"messages": first_messages + [{"role": "user", "content": "next"}]})
        result = stats.render()
        self.assertIn("Context:    100 / N/A", result)
        self.assertEqual(second["estimate"].provenance, "provider-measured prefix + estimated suffix")

    def test_non_ascii_fallback_counts_characters_not_utf8_bytes(self):
        stats = RunStats()
        request = stats.start({"messages": []})
        stats.chunk(request, {"choices": [{"delta": {"content": "文文文文",
                                                     "reasoning": "🙂🙂🙂🙂"}}]})
        stats.finish(request)
        self.assertIn("Output:     ~1", stats.render())
        self.assertIn("Reasoning:  ~1", stats.render())

    def test_streamed_text_estimates_missing_breakdown(self):
        stats = RunStats()
        request = stats.start({"messages": []})
        stats.chunk(request, {"choices": [{"delta": {"content": "Hello ", "reasoning": "Think"}}]})
        stats.chunk(request, {"choices": [{"delta": {"content": "world!", "reasoning_content": " again"}}]})
        stats.chunk(request, {"usage": {"prompt_tokens": 10, "completion_tokens": 20}})
        stats.finish(request)
        result = stats.render()
        self.assertIn("Output:     ~3", result)
        self.assertIn("Reasoning:  ~3", result)
        self.assertIn("Total:      30", result)

    def test_output_estimate_excludes_tool_call_tokens(self):
        stats = RunStats()
        request = stats.start({"messages": []})
        stats.chunk(request, {"choices": [{"delta": {"content": "text", "tool_calls": [{"index": 0}]}}]})
        stats.finish(request)
        self.assertIn("Output:     ~1", stats.render())

    def test_tool_only_turn_does_not_hide_later_output(self):
        stats = RunStats()
        first = stats.start({"messages": []})
        stats.chunk(first, {"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]})
        stats.finish(first)
        second = stats.start({"messages": []})
        stats.chunk(second, {"choices": [{"delta": {"content": "answer"}}]})
        stats.finish(second)
        self.assertIn("Output:     ~2", stats.render())

    def test_mixed_exact_and_estimated_counts_are_marked(self):
        stats = RunStats()
        first = stats.start({"messages": []})
        stats.chunk(first, {"usage": {"completion_tokens": 10,
                                     "completion_tokens_details": {"reasoning_tokens": 4}}})
        stats.finish(first)
        second = stats.start({"messages": []})
        stats.chunk(second, {"choices": [{"delta": {"content": "abcd", "reasoning": "abcdefgh"}}]})
        stats.finish(second)
        self.assertIn("Output:     ~7", stats.render())
        self.assertIn("Reasoning:  ~6", stats.render())

    def test_anchor_skips_requests_without_completed_usage(self):
        stats = RunStats(model_key="model")
        first = stats.start({"messages": [{"role": "user", "content": "first"}]})
        stats.chunk(first, {"usage": {"prompt_tokens": 42}})
        stats.finish(first)
        expected = stats.last_anchor()
        second = stats.start({"messages": [{"role": "user", "content": "second"}]})
        stats.finish(second)
        unfinished = stats.start({"messages": [{"role": "user", "content": "third"}]})
        stats.chunk(unfinished, {"usage": {"prompt_tokens": 100}})
        self.assertEqual(stats.last_anchor(), expected)

    def test_normalizes_cumulative_usage_and_separates_compaction(self):
        with patch("providers.stats.time.monotonic", side_effect=[0, 1, 2, 3, 4, 5, 6, 7]):
            stats = RunStats(1000)
            main = stats.start({"messages": [{"role": "user", "content": "hello"}]})
            stats.chunk(main, {"choices": [{"delta": {"content": "ok"}}]})
            stats.chunk(main, {"usage": {"prompt_tokens": 100, "completion_tokens": 20,
                                         "prompt_tokens_details": {"cached_tokens": 70, "cache_write_tokens": 10},
                                         "completion_tokens_details": {"reasoning_tokens": 8}},
                               "timings": {"prompt_n": 30, "prompt_ms": 1000}})
            stats.finish(main)
            compact = stats.start({"messages": []}, compaction=True)
            stats.chunk(compact, {"choices": [{"delta": {"content": "summary"}}]})
            stats.chunk(compact, {"usage": {"prompt_tokens": 50, "completion_tokens": 10,
                                            "prompt_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 5},
                                            "completion_tokens_details": {"reasoning_tokens": 2}},
                                  "timings": {"prompt_n": 10, "prompt_ms": 500}})
            stats.finish(compact)
            result = stats.render()
        self.assertIn("Context:    100 / 1,000", result)
        self.assertIn("Steps:      1", result)
        self.assertIn("Input:      25", result)
        self.assertIn("Output:     20", result)
        self.assertIn("Reasoning:  10", result)
        self.assertIn("Cache Read: 110", result)
        self.assertIn("Cache Rate: 73.3%", result)
        self.assertIn("Total:      180", result)
        self.assertIn("PP:         26.7 tok/s", result)
        self.assertNotIn("Cache Write:", result)
        self.assertEqual(sum(r["usage"]["prompt_tokens_details"]["cache_write_tokens"]
                             for r in stats.requests), 15)

    def test_unknown_breakdowns_do_not_become_zero(self):
        stats = RunStats(-1)
        request = stats.start({"messages": [{"role": "user", "content": "hi"}]})
        stats.chunk(request, {"usage": {"prompt_tokens": 100, "completion_tokens": 20}})
        stats.finish(request)
        result = stats.render()
        self.assertIn("Context:    100 / N/A", result)
        self.assertIn("Input:      100", result)
        self.assertIn("Cache Read: N/A", result)
        self.assertIn("Reasoning:  N/A", result)
        self.assertIn("Output:     N/A", result)
        self.assertIn("Total:      120", result)
        self.assertIn("PP:         N/A", result)

    def test_native_input_cache_reconciliation_and_actual_precedence(self):
        stats = RunStats()
        request = stats.start({"messages": []})
        request["native_count"] = {"status": "ok", "tokens": 100, "authoritative": True, "equivalent": True}
        stats.chunk(request, {"usage": {"completion_tokens": 20,
                                       "prompt_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 10}}})
        stats.finish(request)
        for value in ("Input:      60", "Total:      120", "Cache Rate: 30.0%"):
            self.assertIn(value, stats.render())
        stats.chunk(request, {"usage": {"prompt_tokens": 110}})
        for value in ("Input:      70", "Total:      130", "Cache Rate: 27.3%"):
            self.assertIn(value, stats.render())
        self.assertEqual(stats.last_anchor()["tokens"], 110)

    def test_unverified_native_uses_estimate_without_subtracting_cache(self):
        stats = RunStats()
        request = stats.start({"messages": [{"role": "user", "content": "a" * 1000}]})
        request["native_count"] = {"status": "ok", "tokens": 900, "equivalent": False, "authoritative": False}
        stats.chunk(request, {"usage": {"completion_tokens": 20, "cached_tokens": 30}})
        stats.finish(request)
        estimate = int(request["estimate"])
        self.assertIn(f"Input:      ~{estimate}", stats.render())
        self.assertIn(f"Total:      ~{estimate + 20}", stats.render())
        self.assertIn("Cache Rate: N/A", stats.render())
        self.assertIsNone(stats.last_anchor())

    def test_agent_mixed_measured_native_and_incremental_inputs(self):
        stats = RunStats(model_key="m")
        messages = [{"role": "user", "content": "first"}]
        first = stats.start({"messages": messages})
        stats.chunk(first, {"usage": {"prompt_tokens": 100, "completion_tokens": 10,
                                      "cached_tokens": 20}})
        stats.finish(first)
        messages = messages + [{"role": "assistant", "content": "answer"}]
        second = stats.start({"messages": messages})
        second["native_count"] = {"status": "ok", "tokens": 120, "equivalent": True, "authoritative": True}
        stats.chunk(second, {"usage": {"completion_tokens": 20, "cached_tokens": 30}})
        stats.finish(second)
        third = stats.start({"messages": messages + [{"role": "tool", "content": "result"}]})
        stats.chunk(third, {"usage": {"completion_tokens": 5}})
        stats.finish(third)
        estimate = int(third["estimate"])
        self.assertEqual(third["estimate"].provenance, "provider-measured prefix + estimated suffix")
        self.assertIn(f"Input:      ~{170 + estimate}", stats.render())
        self.assertIn(f"Total:      ~{255 + estimate}", stats.render())
        self.assertIn("Steps:      3", stats.render())
        self.assertEqual(stats.last_anchor()["tokens"], 100)

    def test_inconsistent_cache_does_not_subtract_from_input_or_produce_rate(self):
        stats = RunStats()
        request = stats.start({"messages": []})
        stats.chunk(request, {"usage": {"prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 30}})
        stats.finish(request)
        self.assertIn("Input:      ~30", stats.render())
        self.assertIn("Cache Rate: N/A", stats.render())
        self.assertIn("Total:      ~35", stats.render())

    def test_native_prompt_incompatible_with_measured_disjoint_input_is_not_reconciled(self):
        stats = RunStats()
        request = stats.start({"messages": []})
        request["native_count"] = {"status": "ok", "tokens": 50, "authoritative": True, "equivalent": True}
        stats.chunk(request, {"usage": {"input_tokens": 100, "cache_read_input_tokens": 10,
                                       "completion_tokens": 5}})
        stats.finish(request)
        for value in ("Input:      100", "Cache Read: 10", "Cache Rate: N/A", "Total:      ~115"):
            self.assertIn(value, stats.render())

    def test_provider_total_and_completion_recover_missing_inclusive_input(self):
        stats = RunStats()
        request = stats.start({"messages": []})
        request["native_count"] = {"status": "ok", "tokens": 80, "authoritative": True, "equivalent": True}
        stats.chunk(request, {"usage": {"total_tokens": 120, "completion_tokens": 20, "cached_tokens": 30}})
        stats.finish(request)
        for value in ("Input:      70", "Cache Rate: 30.0%", "Total:      120"):
            self.assertIn(value, stats.render())
