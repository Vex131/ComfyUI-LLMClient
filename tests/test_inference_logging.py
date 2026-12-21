"""Console logging uses the existing reporter, without payload disclosure."""
import asyncio
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from core import execution_events as events
from core.stats import RunStats


class InferenceLoggingTests(unittest.IsolatedAsyncioTestCase):
    def reporter(self, node="57"):
        return events.Reporter(None, None, "prompt", node)

    async def test_lifecycle_once_and_private_content_excluded(self):
        reporter = self.reporter()
        token = events._current.set(reporter)
        try:
            with self.assertLogs(events._log, logging.INFO) as captured:
                for _ in range(2):
                    reporter.generation_start("Direct", "model", "https://secret:password@host/v1?key=private",
                                              True, False)
                reporter.instructions("inherited")
                stats = RunStats()
                request = stats.start({"messages": []})
                reporter.request_start(estimate=100)
                reporter.request_sent()
                for _ in range(3):
                    stats.chunk(request, {"choices": [{"delta": {
                        "content": "private user response", "reasoning_content": "private reasoning"}}]})
                stats.chunk(request, {"usage": {"prompt_tokens": 100, "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 90},
                    "completion_tokens_details": {"reasoning_tokens": 5}}})
                stats.finish(request)
                stats.render()
                reporter.cache_status("partial", "provider_reported_current_request_cache_tokens")
                reporter.memory_committed()
                reporter.stage("completed")
                reporter.stage("completed")
            text = "\n".join(captured.output)
            for private in ("secret", "password", "private", "reasoning_content"):
                self.assertNotIn(private, text)
            for phrase in ("Generation started", "First token received", "Completed |",
                           "Persistent memory commit completed"):
                self.assertEqual(text.count(phrase), 1)
            self.assertNotIn("Input context processing", text)
            self.assertIn("Cached: 90 (90.0%) | New: 10", text)
            self.assertIn("Output: 15 | Reasoning: 5", text)
            self.assertIn("#57 " + reporter.data["execution_id"][:8], text)
            self.assertIsNone(reporter.pending)
        finally:
            events._current.reset(token)

    async def test_warnings_once_no_unknown_reason_payload(self):
        reporter = self.reporter()
        with self.assertLogs(events._log, logging.INFO) as captured:
            reporter.instructions("replaced")
            for _ in range(10):
                reporter.cache_status("invalidated", "private provider payload")
            reporter.cache_status("miss", "private provider payload")
            reporter.cache_status("miss", "private provider payload")
        text = "\n".join(captured.output)
        self.assertEqual(sum("System prompt changed" in line for line in captured.output), 1)
        self.assertEqual(sum("zero cached input" in line for line in captured.output), 1)
        self.assertNotIn("private", text)
        self.assertNotIn("eviction confirmed", text)

    async def test_debug_frequency_bounded_and_state_constant(self):
        clock = SimpleNamespace(now=100.0)
        with patch.object(events, "time", SimpleNamespace(monotonic=lambda: clock.now)):
            reporter = self.reporter()
            reporter.request_start(estimate=100)
            keys = set(reporter.__dict__)
            with self.assertLogs(events._log, logging.DEBUG) as captured:
                for _ in range(241):
                    reporter.chunk({"choices": []}, None)
                    clock.now += .125
            progress = [line for line in captured.output if "Progress |" in line]
            self.assertEqual(len(progress), 3)
            self.assertEqual(set(reporter.__dict__), keys)
            self.assertIsNone(reporter.pending)
        with patch.object(events._log, "isEnabledFor", return_value=False), \
                patch.object(events.time, "monotonic", side_effect=AssertionError("disabled DEBUG clock")):
            reporter._progress()

    async def test_headless_failure_cancellation_and_nested_tracking(self):
        seen = []
        @events.tracked
        async def inner(failure):
            seen.append(events.current())
            if failure:
                raise failure
        @events.tracked
        async def outer(failure=None):
            seen.append(events.current())
            return await inner(failure)
        with patch.object(events, "_owner", return_value=None):
            with self.assertLogs(events._log, logging.INFO) as captured:
                await outer()
                with self.assertRaises(ValueError):
                    await outer(ValueError("API_KEY/private prompt"))
                with self.assertRaises(asyncio.CancelledError):
                    await outer(asyncio.CancelledError())
        self.assertIs(seen[0], seen[1])
        self.assertNotEqual(seen[0].data["execution_id"], seen[2].data["execution_id"])
        text = "\n".join(captured.output)
        self.assertNotIn("private", text)
        self.assertNotIn("API_KEY", text)
        self.assertEqual(text.count("Generation failed"), 1)
        self.assertEqual(text.count("Generation cancelled"), 1)
        self.assertIsNone(events.current())

    async def test_compaction_and_tool_logs_only_safe_metadata(self):
        reporter = self.reporter()
        with self.assertLogs(events._log, logging.INFO) as captured:
            reporter.stage("compacting")
            reporter.stage("compacting")
            reporter.request_start()
            reporter.chunk({"choices": [{"delta": {"content": "private summary"}}]}, None)
            reporter.request_end()
            reporter.compaction_finished(True)
            reporter.tool_completed("search_documents", "ok", .025)
            reporter.tool_completed("search_documents", "private result", .025)
        text = "\n".join(captured.output)
        self.assertEqual(text.count("Context compaction started"), 1)
        self.assertEqual(text.count("Context compaction completed | checkpoint accepted"), 1)
        self.assertEqual(text.count("Tool search_documents completed"), 1)
        self.assertNotIn("First token received", text)
        self.assertNotIn("private", text)

    async def test_tool_dispatch_logs_duration_outcome_not_payload(self):
        from tools import ToolContext, ToolDefinition, ToolRegistry
        registry = ToolRegistry(ToolContext(), definitions=[
            ToolDefinition("safe_tool", "Fixture", {"query": {"type": "string"}},
                           handler=lambda registry, args, session: {"status": "ok", "private": args["query"]}),
            ToolDefinition("failed_tool", "Fixture", {},
                           handler=lambda *args: (_ for _ in ()).throw(ValueError("secret-key"))),
        ])
        reporter = self.reporter()
        token = events._current.set(reporter)
        try:
            with self.assertLogs(events._log, logging.INFO) as captured:
                result = await registry.dispatch("safe_tool", {"query": "private arguments"})
                await registry.dispatch("failed_tool", {})
            text = "\n".join(captured.output)
            self.assertIn("private arguments", result)
            self.assertNotIn("private", text)
            self.assertNotIn("secret", text)
            self.assertIn("Tool safe_tool completed | ok", text)
            self.assertIn("Tool failed_tool completed | execution_failure", text)
        finally:
            events._current.reset(token)


if __name__ == "__main__":
    unittest.main()
