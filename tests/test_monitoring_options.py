import asyncio
import json
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer
from core import execution_events as events
from tests.test_timeouts import load_nodes


class MonitoringOptionsTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_generate_repair_payloads_and_stats_match_options(self):
        from providers import client
        node = load_nodes()["generate"].LLMGenerate
        posts = []

        async def handler(request):
            posts.append(await request.json())
            text = "invalid" if len(posts) % 2 else '{"ok":true}'
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for chunk in ({"choices": [{"delta": {"content": text}}]},
                          {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 4}}):
                await response.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        async with TestServer(app) as http:
            model = {"base_url": str(http.make_url("/v1")).rstrip("/"), "model": "m"}
            outputs = []
            with patch.object(events, "_owner", return_value=None), \
                 patch.object(client, "resolve_key", return_value=""), \
                 patch.object(client, "ensure_vllm_awake", new_callable=AsyncMock), \
                 patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None):
                debug_node = load_nodes()["debug_config"].LLMDebugConfig
                for live, logs in ((True, True), (True, False), (False, True), (False, False)):
                    outputs.append(await node.execute(model, prompt="hi", output_format="json",
                                                      json_enforcement="local", live_stats=live,
                                                      debug=debug_node.execute(console_logs=logs)[0]))
        self.assertEqual(len(posts), 8)
        self.assertTrue(all(posts[index:index + 2] == posts[:2] for index in (2, 4, 6)))
        self.assertTrue(all(output[0] == '{"ok":true}' for output in outputs))
        for output in outputs:
            self.assertIn("Steps:      2", output[3])
            self.assertIn("Total:      28", output[3])
            self.assertEqual(output[3].split("\n\n")[0], outputs[0][3].split("\n\n")[0])

    async def test_generate_options_and_execution_local_isolation(self):
        nodes = load_nodes()
        node = nodes["generate"].LLMGenerate
        fields = {field.name: field for field in node.define_schema().inputs}
        self.assertTrue(fields["live_stats"].default)
        self.assertTrue(fields["live_stats"].socketless)
        self.assertTrue(fields["live_stats"].optional)
        self.assertNotIn("console_logs", fields)
        self.assertTrue(fields["debug"].optional)
        sent, seen = [], []
        barrier = asyncio.Event()

        async def send(event, data, sid):
            sent.append((data, sid))

        async def fake_run(*args, **kwargs):
            reporter = events.current()
            seen.append((args[2], reporter.live_stats, reporter.console_logs))
            if len(seen) == 4:
                barrier.set()
            await barrier.wait()
            self.assertIs(events.current(), reporter)
            events.call("request_start", estimate=10)
            events.call("chunk", {"choices": [{"delta": {"content": "answer"}}]}, None)
            args[8]["messages"].extend([{"role": "user", "content": args[2]},
                                        {"role": "assistant", "content": "answer"}])
            return ("answer", "", "", "stable stats")

        def output(*values, **kwargs):
            return SimpleNamespace(result=values, ui=kwargs["ui"])

        debug_configs = [nodes["debug_config"].LLMDebugConfig.execute(console_logs=value)[0]
                         for value in (True, False)]
        host = SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send)
        with patch.object(events, "_owner", return_value=(host, "sid", "p", "n")), \
             patch.object(nodes["chat"], "run", side_effect=fake_run), \
             patch.object(nodes["generate"].io, "NodeOutput", side_effect=output), \
             patch.object(events, "StreamingTokenEstimator", wraps=events.StreamingTokenEstimator) as estimator:
            outputs = await asyncio.gather(*(node.execute(
                {"base_url": "http://localhost", "model": "m"}, prompt=str(index),
                live_stats=live, debug=debug_configs[0 if logs else 1])
                for index, (live, logs) in enumerate(((True, True), (True, False),
                                                       (False, True), (False, False)))))
            for _ in range(5):
                await asyncio.sleep(0)
        self.assertEqual(set(seen), {("0", True, True), ("1", True, False),
                                     ("2", False, True), ("3", False, False)})
        self.assertEqual(estimator.call_count, 2)
        for index, result in enumerate(outputs):
            self.assertEqual((result.result[0], result.result[3]), ("answer", "stable stats"))
            if index >= 2:
                self.assertEqual(result.ui["llm_monitoring"], [{"version": 1, "live_stats": False,
                                                                 "console_logs": index == 2,
                                                                 "stage": "completed"}])
            else:
                self.assertNotIn("llm_monitoring", result.ui)
        self.assertEqual(len({item[0]["execution_id"] for item in sent}), 4)
        disabled = [data for data, _ in sent if data.get("live_stats") is False]
        self.assertEqual(len(disabled), 2)
        self.assertEqual({data["console_logs"] for data in disabled}, {True, False})
        self.assertTrue(all(data["stage"] == "completed" and "generated_tokens" not in data
                            for data in disabled))
        self.assertIsNone(events.current())

    async def test_headless_phase_transitions_across_requests(self):
        reporter = events.Reporter(None, None, "p", "n")
        with patch.object(reporter, "stage", wraps=reporter.stage) as stage:
            for _ in range(2):
                reporter.request_start()
                reporter.request_sent()
                for delta in ({"reasoning_content": "x"}, {"reasoning_content": "y"},
                              {"content": "z"}, {"tool_calls": [{"function": {"name": "t"}}]}):
                    reporter.chunk({"choices": [{"delta": delta}]}, None)
                reporter.request_end()
        phases = [call.args[0] for call in stage.call_args_list]
        self.assertEqual(phases, ["preparing", "waiting", "reasoning", "response", "tool_call"] * 2)

    async def test_logging_only_tracks_request_identity_without_stale_usage(self):
        reporter = events.Reporter(None, None, "p", "n", live_stats=False, console_logs=True)
        reporter.request_start()
        reporter.chunk({"choices": [{"delta": {"reasoning_content": "x"}}]},
                       {"prompt_tokens": 100, "completion_tokens": 2})
        reporter.request_end()
        reporter.stage("finalizing")
        reporter.request_start()
        self.assertEqual(reporter.data["request_index"], 2)
        self.assertEqual(reporter.data["request_kind"], "finalization")
        self.assertIsNone(reporter.data["generated_tokens"])
        self.assertIsNone(reporter.data["input_tokens"])
        reporter.chunk({"choices": [{"delta": {"content": "x"}}]}, None)
        self.assertEqual(reporter.data["stage"], "response")
        self.assertTrue(reporter.log_first)

    async def test_disabled_logs_skip_tool_duration_measurement(self):
        from tools import ToolContext, ToolDefinition, ToolRegistry
        from tools import registry as registry_module
        registry = ToolRegistry(ToolContext())
        registry.register(ToolDefinition("fixture", "Fixture", {}, handler=lambda r, a, s: "ok"))
        reporter = events.Reporter(None, None, "p", "n", live_stats=False, console_logs=False)
        token = events._current.set(reporter)
        try:
            with patch.object(registry_module, "time", SimpleNamespace(
                    monotonic=lambda: self.fail("logging-only tool timer used"))):
                self.assertEqual(await registry.dispatch("fixture", {}), "ok")
        finally:
            events._current.reset(token)

    async def test_disabled_logging_keeps_errors_and_cancellation_propagates(self):
        node = load_nodes()["generate"].LLMGenerate
        sent = []
        async def send(event, data, sid):
            sent.append(data)
        host = SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send)
        with patch.object(events, "_owner", return_value=(host, "sid", "p", "n")), \
             self.assertLogs(events._log, logging.ERROR) as captured:
            with self.assertRaises(ValueError):
                await node.execute({}, agent_config="invalid", live_stats=False)
            for _ in range(5):
                await asyncio.sleep(0)
        self.assertEqual(len(captured.output), 1)
        self.assertIn("Generation failed", captured.output[0])
        @events.tracked
        async def cancelled(live_stats=True, console_logs=True):
            raise asyncio.CancelledError()
        with patch.object(events, "_owner", return_value=(host, "sid", "p", "n")):
            with self.assertRaises(asyncio.CancelledError):
                await cancelled(live_stats=False, console_logs=False)
            for _ in range(5):
                await asyncio.sleep(0)
        self.assertEqual([item["stage"] for item in sent], ["failed", "cancelled"])
        self.assertTrue(all(item["live_stats"] is False for item in sent))
        self.assertTrue(all(type(item["elapsed_ms"]) is int and item["elapsed_ms"] >= 0 for item in sent))
        self.assertIsNone(events.current())
