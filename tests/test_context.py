import unittest
from unittest.mock import AsyncMock, patch

from providers.context import Compactor, checkpoint_view, estimate_tokens, parse_buffer, usage_anchor, validate_budget
from providers import context


class ContextBudgetTests(unittest.TestCase):
    def test_file_reference_shows_coverage_outside_intact_page_data(self):
        class Documents(list):
            def coverage_notice(self):
                return "Some pages were skipped."
        reference = context.file_reference(Documents([
            ("report.pdf", [("page 1", "readable page")])]))
        body = reference["content"]
        self.assertIn("Some pages were skipped.", body.split("<files>", 1)[0])
        import json
        records = json.loads(body.split("<files>\n", 1)[1].split("\n</files>", 1)[0])
        self.assertEqual(records, [{"source": "report.pdf",
                                    "pages": [{"page": "page 1", "text": "readable page"}]}])

    def test_file_reference_is_transient_and_budgeted_without_default_output_reserve(self):
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "question"}]
        original = list(messages)
        ref = context.file_reference([("a.txt", [("page 1", "content")])])
        attached = context.attach_files(messages, ref)
        self.assertEqual(messages, original)
        self.assertEqual(attached[1]["role"], "user")
        self.assertIn("page 1", attached[1]["content"])
        self.assertEqual(context.input_budget({"max_context": 500, "max_output_tokens": -1}), 500)
        context.validate_request(attached, [], {"max_context": -1})
        context.validate_request(attached, [], {"max_context": 10})
        context.validate_request(attached, [], {"max_context": 100, "max_output_tokens": 20},
                                 {"enabled": True, "buffer": "15%"}, ref, True)

    def test_buffer_percent_and_tokens(self):
        self.assertEqual(parse_buffer("15", 1000), 150)
        self.assertEqual(parse_buffer("15%", 1000), 150)
        self.assertEqual(parse_buffer("0.1%", 1001), 2)
        self.assertEqual(parse_buffer("4096", 10000), 4096)

    def test_invalid_buffer(self):
        for value in ("0", "100", "100%", "-1", "101%", "101.5", "nan", "", "abc"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_buffer(value, 1000)

    def test_budget(self):
        self.assertEqual(validate_budget(1000, 200, "15%"), 650)
        self.assertEqual(validate_budget(1000, 900, "15%"), -50)
        with self.assertRaises(ValueError):
            validate_budget(-1, 200, "15%")

    def test_checkpoint_preserves_transcript_and_stable_prefix(self):
        history = [{"role": "user", "content": "old"},
                   {"role": "assistant", "content": "answer"},
                   {"role": "user", "content": "recent"}]
        checkpoint = {"end": 2, "summary": "Older exchange"}
        before = checkpoint_view(history, checkpoint)
        history.append({"role": "assistant", "content": "new"})
        after = checkpoint_view(history, checkpoint)
        self.assertEqual(after[:len(before)], before)
        self.assertEqual(len(history), 4)
        self.assertEqual(history[0]["content"], "old")

    def test_invalid_checkpoint_fails_closed(self):
        for checkpoint in ({"end": 2, "summary": "x"}, {"end": 1, "summary": ""},
                           {"end": True, "summary": "x"}):
            with self.subTest(checkpoint=checkpoint), self.assertRaises(ValueError):
                checkpoint_view([{"role": "user", "content": "x"}], checkpoint)


class CompactionTests(unittest.IsolatedAsyncioTestCase):
    async def test_force_keeps_entire_active_tool_turn_and_summarizes_only_history(self):
        old = [{"role": "user", "content": "old " * 100},
               {"role": "assistant", "content": "old answer"}]
        active = [{"role": "user", "content": "current"},
                  {"role": "assistant", "tool_calls": [{"id": "x"}], "content": None},
                  {"role": "tool", "tool_call_id": "x", "content": "complete result"},
                  {"role": "assistant", "content": '{"tool":"x","args":{}}'},
                  {"role": "user", "content": "TOOL_RESULT(x): complete"}]
        messages = [{"role": "system", "content": "rules"}] + old + active
        compactor = Compactor({"buffer": "15%", "keep_recent_tokens": 0},
                              {"max_context": 10000})
        summarize = AsyncMock(return_value="summary")
        view = await compactor.prepare(messages, summarize, force=True)
        self.assertEqual(view[-len(active):], active)
        self.assertEqual(compactor.checkpoint["end"], len(old))
        summarize.assert_awaited_once()

        compactor = Compactor({"buffer": "15%"}, {"max_context": 10000})
        summarize = AsyncMock()
        no_history = messages[:1] + active
        self.assertEqual(await compactor.prepare(no_history, summarize, force=True), no_history)
        summarize.assert_not_awaited()

    async def test_measured_prefix_estimates_only_suffix(self):
        prefix = [{"role": "system", "content": "rules"},
                  {"role": "user", "content": "large " * 10000}]
        suffix = [{"role": "assistant", "content": "answer"},
                  {"role": "user", "content": "next"}]
        anchor = usage_anchor(prefix, None, "m", 4634)
        original = context.estimate_tokens
        with patch.object(context, "estimate_tokens", wraps=original) as estimate:
            measured = context.estimate_request(prefix + suffix, None, anchor, "m")
        estimate.assert_called_once_with(suffix)
        self.assertEqual(measured, 4634 + original(suffix))
        self.assertIn("estimated suffix", measured.provenance)

    async def test_provider_usage_avoids_recompacting_stable_prefix(self):
        messages = [{"role": "system", "content": "Be concise."}]
        for i in range(3):
            messages.append({"role": "user", "content": str(i) + "purple bicycle garden apple. " * 64})
            if i < 2:
                messages.append({"role": "assistant", "content": "Noted."})
        anchor = usage_anchor(messages, None, ["server", "model"], 324)
        extended = messages + [{"role": "assistant", "content": "Noted."},
                               {"role": "user", "content": "3" + "purple bicycle garden apple. " * 64}]
        compactor = Compactor({"buffer": "40%", "keep_recent_tokens": 500},
                              {"max_context": 3200, "max_output_tokens": 128},
                              anchor=anchor, model_key=["server", "model"])
        called = []

        async def summarize(*args):
            called.append(True)
            return "summary"

        self.assertGreater(estimate_tokens(extended), compactor.budget)
        self.assertLess(compactor.estimate(extended), compactor.budget)
        self.assertEqual(await compactor.prepare(extended, summarize), extended)
        context.validate_request(extended, None, {"max_context": 3200, "max_output_tokens": 128},
                                 {"enabled": True, "buffer": "30%"}, estimator=compactor.estimate)
        context.validate_request(extended, None, {"max_context": 3200, "max_output_tokens": 128},
                                 {"enabled": True, "buffer": "30%"},
                                 reference={"role": "user", "content": "file"})
        self.assertEqual(called, [])

    async def test_calibrated_context_still_compacts_when_budget_is_reached(self):
        previous = [{"role": "system", "content": "rules"},
                    {"role": "user", "content": "x" * 2400}]
        messages = previous + [{"role": "assistant", "content": "y" * 4000},
                               {"role": "user", "content": "z" * 3600}]
        anchor = usage_anchor(previous, None, "model", 600)
        compactor = Compactor({"buffer": "30%", "keep_recent_tokens": 1200},
                              {"max_context": 3200, "max_output_tokens": 128},
                              anchor=anchor, model_key="model")
        calls = []

        async def summarize(view, allowance, tools):
            calls.append(allowance)
            return "Summary of the previous exchange."

        view = await compactor.prepare(messages, summarize)
        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0])
        self.assertIsNotNone(compactor.checkpoint)
        self.assertEqual(view[-1], messages[-1])

    def test_anchor_not_used_for_changed_prefix_model_or_tools(self):
        messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "x" * 500}]
        anchor = usage_anchor(messages, [], "model-a", 10)
        compactor = Compactor({"buffer": "15%"}, {"max_context": 3000, "max_output_tokens": 100},
                              anchor=anchor, model_key="model-a")
        self.assertLess(compactor.estimate(messages), estimate_tokens(messages))
        self.assertEqual(compactor.estimate([messages[0], {"role": "user", "content": "y" * 500}]),
                         estimate_tokens(messages))
        compactor.model_key = "model-b"
        self.assertEqual(compactor.estimate(messages), estimate_tokens(messages))
        compactor.model_key = "model-a"
        self.assertGreater(compactor.estimate(messages, [{"name": "tool"}]), estimate_tokens(messages))

    async def test_stable_view_and_full_history(self):
        messages = [{"role": "system", "content": "instructions"}]
        for i in range(4):
            messages += [{"role": "user", "content": "question " + str(i) + "x" * 1400},
                         {"role": "assistant", "content": "answer " + str(i) + "y" * 1400}]
        messages.append({"role": "user", "content": "current"})
        compactor = Compactor({"buffer": "15%", "keep_recent_tokens": 500},
                              {"max_context": 3500, "max_output_tokens": 500})
        calls = []

        async def summarize(view, allowance, tools):
            calls.append((view, allowance))
            return "Earlier conversation summary."

        original = list(messages)
        view = await compactor.prepare(messages, summarize)
        self.assertEqual(messages, original)
        self.assertEqual(len(calls), 1)
        self.assertTrue(compactor.checkpoint)
        messages.append({"role": "assistant", "content": "reply"})
        next_view = await compactor.prepare(messages, summarize)
        self.assertEqual(next_view[:len(view)], view)
        self.assertEqual(len(calls), 1)
        self.assertLess(estimate_tokens(next_view), compactor.budget)

    async def test_no_retry_when_current_input_alone_is_large(self):
        compactor = Compactor({"buffer": "15%", "keep_recent_tokens": 100},
                              {"max_context": 1000, "max_output_tokens": 200})
        called = []

        async def summarize(*args):
            called.append(True)
            return "summary"

        messages = [{"role": "system", "content": "rules"},
                    {"role": "user", "content": "x" * 4000}]
        self.assertEqual(await compactor.prepare(messages, summarize), messages)
        self.assertEqual(called, [])

    async def test_agent_keeps_user_request_and_complete_tool_exchange(self):
        messages = [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "find information"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "first", "type": "function", "function": {"name": "search", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "first", "content": "x" * 7000},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "second", "type": "function", "function": {"name": "search", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "second", "content": "important"},
        ]
        compactor = Compactor({"buffer": "20%", "keep_recent_tokens": 500},
                              {"max_context": 2500, "max_output_tokens": 300})

        async def summarize(*args):
            return "First search found relevant information."

        view = await compactor.prepare(messages, summarize)
        self.assertIn(messages[1], view)
        self.assertIn(messages[4], view)
        self.assertIn(messages[5], view)
        self.assertIn(messages[2], view)
        self.assertIn(messages[3], view)
        self.assertEqual(len(messages), 6)

    async def test_react_tool_exchange_can_be_compacted(self):
        messages = [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "find information"},
            {"role": "assistant", "content": '{"tool":"search","args":{"query":"first"}}'},
            {"role": "user", "content": "TOOL_RESULT(search): " + "x" * 6500},
            {"role": "assistant", "content": '{"tool":"search","args":{}}'},
            {"role": "user", "content": "TOOL_RESULT(search): important"},
        ]
        compactor = Compactor({"buffer": "20%", "keep_recent_tokens": 500},
                              {"max_context": 2500, "max_output_tokens": 300})

        async def summarize(*args):
            return "First search found relevant information."

        view = await compactor.prepare(messages, summarize)
        self.assertIn(messages[1], view)
        self.assertIn(messages[4], view)
        self.assertIn(messages[5], view)
        self.assertIn(messages[2], view)
        self.assertIn(messages[3], view)
