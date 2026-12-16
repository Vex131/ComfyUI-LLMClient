"""Display-only PP measurement regressions through the real stats/reporter bridge."""
import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from core import execution_events as events
from core import stats as stats_module
from providers import client


class LivePromptTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.clock = SimpleNamespace(now=100.0)
        clock = SimpleNamespace(monotonic=lambda: self.clock.now)
        self.patches = [patch.object(events, "time", clock), patch.object(stats_module, "time", clock)]
        for item in self.patches:
            item.start()
        async def send(*args):
            pass
        self.reporter = events.Reporter(
            SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send), "sid", "prompt", "node",
            console_logs=False)
        self.token = events._current.set(self.reporter)
        self.stats = stats_module.RunStats()

    async def asyncTearDown(self):
        self.reporter.stage("completed")
        events._current.reset(self.token)
        for item in reversed(self.patches):
            item.stop()

    def start(self, native=None):
        request = self.stats.start({"messages": []})
        # Local preparation/counting is excluded from the reporter boundary.
        self.clock.now += 20
        self.reporter.request_start(native_count=native, estimate=10000)
        self.reporter.request_sent()
        return request

    def feed(self, request, usage=None, timings=None, delta=None):
        chunk = {}
        if usage is not None:
            chunk["usage"] = usage
        if timings is not None:
            chunk["timings"] = timings
        if delta is not None:
            chunk["choices"] = [{"delta": delta}]
        self.stats.chunk(request, chunk)

    def assertSpeed(self, speed, source):
        self.assertEqual(self.reporter.data["prefill_speed"], speed)
        self.assertEqual(self.reporter.data["prefill_speed_source"], source)

    async def test_first_reasoning_and_response_ttft_excludes_local_work(self):
        for delta in ({"reasoning_content": "think"}, {"content": "answer"},
                      {"tool_calls": [{"function": {"name": "lookup"}}]}):
            request = self.start()
            self.clock.now += 4
            self.feed(request, {"prompt_tokens": 12000,
                                "prompt_tokens_details": {"cached_tokens": 2000}}, delta=delta)
            self.assertSpeed(2500, "estimated")
            self.assertEqual(self.reporter.data["prefill_request_index"], self.reporter.data["request_index"])
            self.reporter.request_end()

    async def test_unknown_cache_never_means_all_input_is_new(self):
        request = self.start()
        self.clock.now += 4
        self.feed(request, {"prompt_tokens": 10000}, delta={"content": "answer"})
        self.assertSpeed(None, None)
        self.feed(request, {"prompt_tokens_details": {"cached_tokens": 0}})
        self.assertSpeed(2500, "estimated")

    async def test_usage_after_first_token_and_higher_quality_replacement(self):
        request = self.start()
        self.clock.now += 4
        self.feed(request, delta={"reasoning": "think"})
        self.assertSpeed(None, None)
        self.clock.now += 10
        self.feed(request, {"prompt_tokens": 12000, "prompt_tokens_details": {"cached_tokens": 2000}})
        self.assertSpeed(2500, "estimated")
        self.feed(request, timings={"prompt_n": 10000, "prompt_ms": 2000})
        self.assertSpeed(5000, "reported")
        self.feed(request, timings={"prompt_per_second": 6000})
        self.assertSpeed(6000, "reported")
        self.feed(request, {"completion_tokens": 200})
        self.assertSpeed(6000, "reported")

    async def test_provider_timings_do_not_require_cache_and_allow_measured_zero(self):
        request = self.start()
        self.feed(request, timings={"prompt_n": 20, "prompt_ms": 40})
        self.assertSpeed(500, "reported")
        self.feed(request, timings={"prompt_per_second": 0})
        self.assertSpeed(0, "reported")

    async def test_invalid_ttft_and_contradictory_accounting(self):
        request = self.start()
        self.feed(request, {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 20}},
                  delta={"content": "answer"})
        self.assertSpeed(None, None)  # zero TTFT
        self.reporter.request_end()
        request = self.start()
        self.clock.now += 2
        self.feed(request, {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 20}},
                  delta={"content": "answer"})
        self.assertSpeed(40, "estimated")
        self.feed(request, {"prompt_tokens_details": {"cached_tokens": 101}})
        self.assertSpeed(None, None)
        self.assertEqual(self.reporter.data["prefill_invalidated_request_index"], self.reporter.data["request_index"])
        self.assertEqual(self.reporter.data["cache_invalidated_request_index"], self.reporter.data["request_index"])
        self.feed(request, {"prompt_tokens_details": {"cached_tokens": 50}})
        self.assertSpeed(25, "estimated")
        self.assertIsNone(self.reporter.data["prefill_invalidated_request_index"])

    async def test_invalid_provider_timing_is_never_a_measurement(self):
        request = self.start()
        self.clock.now += 1
        self.feed(request, delta={"content": "answer"})
        for invalid in (True, -1, float("inf"), float("nan"), "100"):
            self.feed(request, timings={"prompt_per_second": invalid, "prompt_ms": 0, "prompt_n": 20})
            self.assertSpeed(None, None)

    async def test_normalized_disjoint_usage_includes_new_cache_writes(self):
        request = self.start()
        self.clock.now += 2
        self.feed(request, {"input_tokens": 40, "cache_read_input_tokens": 30,
                            "cache_creation_input_tokens": 10}, delta={"content": "answer"})
        self.assertSpeed(25, "estimated")  # new input = 40 + 10, not inclusive 80

    async def test_native_equivalent_count_with_cache_and_missing_total(self):
        request = self.start()
        request["native_count"] = {"status": "ok", "authoritative": True, "equivalent": True, "tokens": 100}
        self.clock.now += 2
        self.feed(request, {"prompt_tokens_details": {"cached_tokens": 20}}, delta={"content": "answer"})
        self.assertSpeed(40, "estimated")

    async def test_next_request_resets_timing_and_pp_does_not_overwrite_decode(self):
        request = self.start()
        self.clock.now += 4
        self.feed(request, {"prompt_tokens": 100, "completion_tokens": 1,
                            "prompt_tokens_details": {"cached_tokens": 20}}, delta={"content": "first"})
        self.clock.now += .5
        self.feed(request, {"completion_tokens": 11}, delta={"content": "more"})
        self.reporter.emit(True)
        decode = self.reporter.data["generation_speed"]
        self.assertEqual(decode, 20)
        self.feed(request, timings={"prompt_per_second": 900})
        self.assertSpeed(900, "reported")
        # A usage-only chunk stops the incremental sample, never substitutes PP.
        self.assertNotEqual(self.reporter.data["generation_speed"], 900)
        self.reporter.request_end()
        request = self.start()
        self.assertSpeed(None, None)
        self.clock.now += 2
        self.feed(request, {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 20}},
                  delta={"content": "next"})
        self.assertSpeed(40, "estimated")

    async def test_new_live_estimate_does_not_change_final_stats(self):
        outputs = []
        for live in (True, False):
            self.reporter.live_stats = live
            self.clock.now = 100
            stats = stats_module.RunStats(1000)
            request = stats.start({"messages": []})
            self.reporter.request_start(estimate=100)
            self.reporter.request_sent()
            self.clock.now = 102
            stats.chunk(request, {"choices": [{"delta": {"content": "answer"}}],
                                  "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                                            "prompt_tokens_details": {"cached_tokens": 20},
                                            "completion_tokens_details": {"reasoning_tokens": 0}}})
            self.clock.now = 104
            stats.finish(request)
            self.reporter.request_end()
            outputs.append(stats.render())
        self.assertEqual(outputs[0], outputs[1])
        self.assertIn("PP:         N/A", outputs[0])
        self.assertIn("TTFT:       2.00 s", outputs[0])

    async def test_public_transport_excludes_continuation_hashing_from_live_ttft(self):
        import json
        async def provider(request):
            self.clock.now += 4
            chunk = {"choices": [{"delta": {"reasoning_content": "thinking"}}],
                     "usage": {"prompt_tokens": 100, "completion_tokens": 10,
                               "prompt_tokens_details": {"cached_tokens": 20}}}
            return web.Response(text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n",
                                content_type="text/event-stream")
        def observe(*args):
            self.clock.now += 80  # local media/request hashing, not provider TTFT
            return None
        app = web.Application()
        app.router.add_post("/v1/chat/completions", provider)
        async with TestServer(app) as server, aiohttp.ClientSession() as session:
            with patch.object(client, "count_chat", AsyncMock(return_value=None)), \
                    patch.object(client.continuation, "observe", side_effect=observe):
                await client.chat_stream(session, str(server.make_url("/v1")), "",
                                         {"model": "fixture", "messages": [{"role": "user", "content": "hello"}]},
                                         lambda _: None, stats=self.stats)
        self.assertSpeed(20, "estimated")
        # Final-statistics timing remains its established independent contract.
        self.assertIn("TTFT:       84.00 s", self.stats.render())
