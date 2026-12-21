import unittest
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from core import execution_events as events


class FakeLoop:
    def __init__(self):
        self.callbacks = []
        self.timers = []

    def call_soon_threadsafe(self, callback):
        self.callbacks.append(callback)

    def call_later(self, delay, callback):
        timer = SimpleNamespace(delay=delay, callback=callback, cancelled=False)
        timer.cancel = lambda: setattr(timer, "cancelled", True)
        self.timers.append(timer)
        return timer


class SchedulingTests(unittest.TestCase):
    def test_intervals_gate_calculation_and_flush_fresh_data(self):
        for interval in (.1, .5, 1., 2., 10.):
            with self.subTest(interval=interval):
                clock = SimpleNamespace(now=100.)
                loop = FakeLoop()
                with patch.object(events, "time", SimpleNamespace(monotonic=lambda: clock.now)):
                    reporter = events.Reporter(SimpleNamespace(loop=loop), "s", "p", "n", console_logs=False)
                    reporter.configure({"live_stats_interval": interval, "performance_profiling": False})
                    reporter.request_start(estimate=10)
                    fragment = {"choices": [{"delta": {"content": "abcdefgh"}}]}
                    reporter.chunk(fragment, None)
                    with patch.object(reporter, "_metrics", wraps=reporter._metrics) as metrics, \
                         patch.object(reporter, "_context", wraps=reporter._context) as context:
                        for _ in range(20):
                            reporter.chunk(fragment, None)
                        self.assertEqual((metrics.call_count, context.call_count), (0, 0))
                        reporter._defer_metric()
                        self.assertEqual(len(loop.timers), 1)
                        self.assertAlmostEqual(loop.timers[0].delay, interval)
                        clock.now += interval + .000001
                        reporter._flush_metric()
                        self.assertEqual((metrics.call_count, context.call_count), (1, 1))
                        self.assertEqual(reporter.pending["generated_characters"], 168)
                        self.assertEqual(reporter.pending["live_stats_interval"], interval)
                    reporter.chunk(fragment, None)
                    reporter.stage("cancelled")
                    self.assertEqual(reporter.pending["generated_characters"], 176)
                    self.assertFalse(reporter.metric_scheduled)
                    self.assertTrue(reporter.terminal)

    def test_reasoning_to_response_is_immediate(self):
        loop = FakeLoop()
        reporter = events.Reporter(SimpleNamespace(loop=loop), "s", "p", "n")
        reporter.request_start()
        reporter.chunk({"choices": [{"delta": {"reasoning_content": "x"}}]}, None)
        sequence = reporter.data["sequence"]
        reporter.chunk({"choices": [{"delta": {"content": "y"}}]}, None)
        self.assertGreater(reporter.data["sequence"], sequence)
        self.assertEqual(reporter.pending["stage"], "response")

    def test_long_display_interval_preserves_speed_but_content_gap_clears_it(self):
        clock = SimpleNamespace(now=100.)
        with patch.object(events, "time", SimpleNamespace(monotonic=lambda: clock.now)):
            reporter = events.Reporter(SimpleNamespace(loop=FakeLoop()), "s", "p", "n",
                                       console_logs=False)
            reporter.configure({"live_stats_interval": 2., "performance_profiling": False})
            reporter.request_start()
            fragment = {"choices": [{"delta": {"content": "abcdefgh"}}]}
            for index in range(9):
                clock.now = 100. + index * .3
                reporter.chunk(fragment, None, False)
            self.assertEqual(reporter.pending["speed_source"], "estimated")
            clock.now += 1.1
            reporter.chunk(fragment, None, False)
            reporter.emit(True)
            self.assertIsNone(reporter.pending["generation_speed"])

    def test_purpose_consumed_once(self):
        reporter = events.Reporter(None, None, "p", "n", live_stats=False, console_logs=False)
        token = events._current.set(reporter)
        try:
            reporter.stage("repairing")
            self.assertEqual(events.take_request_purpose(), "repair")
            self.assertEqual(events.take_request_purpose(), "generation")
        finally:
            events._current.reset(token)

    def test_off_path_has_no_timer_and_terminal_is_minimal(self):
        loop = FakeLoop()
        reporter = events.Reporter(SimpleNamespace(loop=loop), "s", "p", "n",
                                   live_stats=False, console_logs=False)
        reporter.stage("repairing")
        reporter.request_start(purpose="repair")
        reporter.chunk({"choices": [{"delta": {"content": "x"}}]}, None)
        reporter.request_end()
        reporter.stage("completed")
        self.assertFalse(loop.timers)
        self.assertFalse(reporter.metric_scheduled)
        self.assertFalse(reporter.pending["live_stats"])
        self.assertNotIn("live_stats_interval", reporter.pending)

    def test_boundary_forces_current_data_and_cancels_timer(self):
        loop = FakeLoop()
        clock = SimpleNamespace(now=100.)
        with patch.object(events, "time", SimpleNamespace(monotonic=lambda: clock.now)):
            reporter = events.Reporter(SimpleNamespace(loop=loop), "s", "p", "n")
            reporter.request_start(estimate=10)
            chunk = {"choices": [{"delta": {"content": "abcd"}}]}
            reporter.chunk(chunk, None)
            reporter.chunk(chunk, None)
            reporter._defer_metric()
            self.assertEqual(len(loop.timers), 1)
            reporter.request_end()
            reporter._cancel_metric()
            self.assertTrue(loop.timers[0].cancelled)
            self.assertEqual(reporter.pending["generated_characters"], 8)
            self.assertEqual(reporter.pending["generated_tokens"], 2)
            self.assertIsNone(reporter.pending["input_tokens"])
            self.assertIsNone(reporter.pending["context_tokens"])
            self.assertIsNone(reporter.pending["context_count_source"])
            self.assertIsNone(reporter.active)


class RetryHTTPTests(unittest.IsolatedAsyncioTestCase):
    async def test_disconnected_status_delivery_does_not_leak_timer(self):
        async def send(*args):
            raise ConnectionError("disconnected")
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "s", "p", "n")
        reporter.live_stats_interval = .1
        reporter.request_start()
        reporter.chunk({"choices": [{"delta": {"content": "x"}}]}, None)
        reporter.chunk({"choices": [{"delta": {"content": "y"}}]}, None)
        await asyncio.sleep(0)
        self.assertIsNotNone(reporter.metric_timer)
        reporter.request_end()
        reporter.stage("cancelled")
        for _ in range(5):
            await asyncio.sleep(0)
        self.assertIsNone(reporter.metric_timer)
        self.assertFalse(reporter.metric_scheduled)
        self.assertFalse(reporter.scheduled)
        self.assertIsNone(reporter.active)

    async def test_retry_matrix_purpose_payload_logs_and_next_request(self):
        from providers import client
        from core.stats import RunStats
        posts, states = [], []
        reporter = None
        async def handler(request):
            body = await request.json()
            posts.append(body)
            states.append((reporter.data["request_kind"], reporter.data["request_index"],
                           dict(reporter.request_candidate or {})))
            attempt = (len(posts) - 1) % 5
            if attempt < 3:
                option = ("stream_options", "reasoning_effort", "reasoning_content")[attempt]
                return web.json_response({"error": option + " unsupported"}, status=400)
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(('data: ' + json.dumps({"choices": [{"delta": {"content": "ok"}}]})
                                  + '\n\ndata: ' + json.dumps({"usage": {"completion_tokens": 2}})
                                  + '\n\ndata: [DONE]\n\n').encode())
            return response
        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        async with TestServer(app) as http, aiohttp.ClientSession() as session:
            base = str(http.make_url("/v1")).rstrip("/")
            with patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None):
                for live in (False, True):
                    for mode in ("none", "logs_off", "logs_on", "diagnostics"):
                        for purpose in ("generation", "compaction", "repair", "finalization"):
                            posts.clear()
                            states.clear()
                            async def send(*args):
                                pass
                            reporter = events.Reporter(
                                SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                "s", "p", "n", live_stats=live, console_logs=mode not in ("none", "logs_off"))
                            config = None if mode == "none" else {
                                "console_logs": mode != "logs_off", "log_level": "INFO",
                                "request_diagnostics": mode in ("logs_off", "diagnostics"),
                                "cache_diagnostics": False, "performance_profiling": False,
                                "effective_prompt_trace": False, "live_stats_interval": 1.0}
                            reporter.configure(config)
                            reporter.output_format = "json"
                            token = events._current.set(reporter)
                            try:
                                with patch.object(reporter, "log") as log:
                                    if purpose != "generation":
                                        reporter.stage({"compaction": "compacting", "repair": "repairing",
                                                        "finalization": "finalizing"}[purpose])
                                    payload = {"model": "m", "messages": [
                                        {"role": "assistant", "content": "x", "reasoning_content": "r"}],
                                        "reasoning_effort": "high"}
                                    stats = RunStats()
                                    result = await client.chat_stream(session, base, "", payload, lambda _: None,
                                                                      stats=stats, compaction=purpose == "compaction")
                                    self.assertEqual(result[0], "ok")
                                    self.assertEqual(len(posts), 4)
                                    self.assertIn("stream_options", posts[0])
                                    self.assertNotIn("stream_options", posts[1])
                                    self.assertNotIn("reasoning_effort", posts[2])
                                    self.assertNotIn("reasoning_content", posts[3]["messages"][0])
                                    if live or reporter.console_logs:
                                        self.assertEqual([s[0] for s in states], [purpose] * 4)
                                        self.assertEqual(reporter.data["request_index"], 4)
                                        first_logs = [c for c in log.call_args_list if "First token received" in str(c)]
                                        self.assertEqual(len(first_logs), int(reporter.console_logs and purpose != "compaction"))
                                    if mode == "diagnostics":
                                        request_logs = [str(c) for c in log.call_args_list if "metadata" in str(c)]
                                        self.assertEqual(len(request_logs), 4)
                                        self.assertTrue(all(purpose in c for c in request_logs))
                                        enforcement = "none" if purpose == "compaction" else "local_or_tool_protocol"
                                        self.assertTrue(all(enforcement in c for c in request_logs))
                                    await client.chat_stream(session, base, "", {"model": "m", "messages": []},
                                                             lambda _: None, stats=RunStats())
                                    if live or reporter.console_logs:
                                        self.assertEqual(states[-1][0], "generation")
                                    self.assertIsNone(reporter.active)
                                    self.assertIsNone(reporter.next_kind)
                            finally:
                                events._current.reset(token)

    async def test_exhaustion_and_cancellation_release_request(self):
        from providers import client
        from core.stats import RunStats
        entered, release = asyncio.Event(), asyncio.Event()
        posts = []
        mode = "exhaust"
        async def handler(request):
            body = await request.json()
            posts.append(body)
            if mode == "exhaust":
                option = ("stream_options", "reasoning_effort", "reasoning_content", "other")[len(posts) - 1]
                return web.json_response({"error": option + " unsupported"}, status=400)
            if len(posts) == 1:
                return web.json_response({"error": "stream_options unsupported"}, status=400)
            entered.set()
            await release.wait()
            return web.Response(text="data: [DONE]\n\n", content_type="text/event-stream")
        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        async with TestServer(app) as http, aiohttp.ClientSession() as session:
            base = str(http.make_url("/v1")).rstrip("/")
            async def send(*args):
                pass
            payload = {"model": "m", "messages": [{"role": "assistant", "content": "x",
                       "reasoning_content": "r"}], "reasoning_effort": "high"}
            try:
                with patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None):
                    for live in (False, True):
                        for diagnostic in ("none", "off", "on"):
                            for purpose in ("generation", "compaction", "repair", "finalization"):
                                reporter = events.Reporter(
                                    SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send), "s", "p", "n",
                                    live_stats=live, console_logs=diagnostic == "on")
                                config = None if diagnostic == "none" else {
                                    "console_logs": diagnostic == "on", "log_level": "INFO",
                                    "request_diagnostics": True, "cache_diagnostics": False,
                                    "performance_profiling": False, "effective_prompt_trace": False,
                                    "live_stats_interval": 1.0}
                                reporter.configure(config)
                                token = events._current.set(reporter)
                                try:
                                    with patch.object(reporter, "log"):
                                        for operation in ("exhaust", "cancel"):
                                            posts.clear()
                                            entered.clear()
                                            mode = operation
                                            if purpose != "generation":
                                                reporter.stage({"compaction": "compacting", "repair": "repairing",
                                                                "finalization": "finalizing"}[purpose])
                                            if operation == "exhaust":
                                                with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                                                    await client.chat_stream(session, base, "", payload,
                                                                             lambda _: None, stats=RunStats())
                                                self.assertEqual(len(posts), 4)
                                            else:
                                                task = asyncio.create_task(client.chat_stream(
                                                    session, base, "", payload, lambda _: None, stats=RunStats()))
                                                await asyncio.wait_for(entered.wait(), 2)
                                                if live or reporter.console_logs:
                                                    self.assertEqual(reporter.data["request_kind"], purpose)
                                                task.cancel()
                                                with self.assertRaises(asyncio.CancelledError):
                                                    await task
                                                self.assertEqual(len(posts), 2)
                                            self.assertIsNone(reporter.active)
                                            self.assertIsNone(reporter.next_kind)
                                finally:
                                    events._current.reset(token)
            finally:
                release.set()


if __name__ == "__main__":
    unittest.main()
