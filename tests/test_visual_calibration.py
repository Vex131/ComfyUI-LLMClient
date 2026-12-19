import concurrent.futures
import base64
import time
import unittest
from unittest.mock import patch
from unittest.mock import Mock
from types import SimpleNamespace

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from core import stats
from core.agent import engine
from providers import accounting, client
from providers.accounting import VisualCalibration


class VisualCalibrationTests(unittest.TestCase):
    def test_learning_is_scoped_and_requires_complete_evidence(self):
        profile = VisualCalibration()
        key = ("http://example.test/v1", "model", "revision", "png", 768, 326)
        def observe(**extra):
            return profile.observe(*key, prompt_tokens=2700, text_tokens=100,
                                   image_count=10, **extra)
        self.assertFalse(observe())
        for _ in range(2):
            self.assertTrue(observe(complete_occupancy=True))
            self.assertEqual(profile.estimate(*key, 768), 768)
        self.assertTrue(observe(complete_occupancy=True))
        self.assertEqual(profile.estimate(*key, 768), 312)
        for index, value in ((0, "http://other.test/v1"), (1, "other"),
                             (2, "other"), (3, "jpeg"), (4, 767)):
            changed = list(key)
            changed[index] = value
            self.assertEqual(profile.estimate(*changed, 768), 768)
        self.assertEqual(profile.estimate(*key[:2], "", *key[3:], 768), 768)

    def test_outlier_staleness_and_parallel_updates(self):
        profile = VisualCalibration(ttl=10)
        key = ("http://example.test", "m", "r", "png", 10, 10)
        with patch("providers.accounting.time.monotonic", return_value=100):
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(lambda _: profile.observe(
                    *key, prompt_tokens=1100, text_tokens=100, image_count=10,
                    complete_occupancy=True), range(20)))
            self.assertTrue(all(results))
            self.assertEqual(profile.estimate(*key, 768), 120)
            self.assertTrue(profile.observe(*key, prompt_tokens=10100, text_tokens=100,
                                            image_count=10, complete_occupancy=True))
            self.assertEqual(profile.estimate(*key, 768), 1200)
        with patch("providers.accounting.time.monotonic", return_value=111):
            self.assertEqual(profile.estimate(*key, 768), 768)

    def test_request_diagnostics_distinguishes_actual_and_estimated_sources(self):
        reporter = SimpleNamespace(console_logs=True, debug_config={"request_diagnostics": True,
                                   "cache_diagnostics": False}, profiler=None, live_stats=False,
                                   request_finished=Mock(), log=Mock())
        cases = [
            ({"visual_status": [{"source": "generic", "confidence": "heuristic",
                                 "observations": 0, "reason": "no_fresh_observations"}]}, "generic"),
            ({"visual_status": [{"source": "calibrated", "confidence": "empirical",
                                 "observations": 3, "reason": None}]}, "calibrated"),
            ({"native_count": {"status": "ok", "equivalent": True, "authoritative": True,
                               "tokens": 100}}, "provider_native"),
            ({"usage": {"prompt_tokens": 100}}, "reported_usage"),
        ]
        with patch("core.stats.execution_events.current", return_value=reporter):
            for fields, expected in cases:
                run = stats.RunStats()
                request = run.start({"messages": []})
                request.update(fields)
                run.finish(request)
                self.assertEqual(reporter.log.call_args.args[2], expected)


class VisualStreamTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bodies = []
        self.done = True
        self.failure = False
        self.bad_cache = False
        app = web.Application()

        async def count(request):
            body = await request.json()
            self.bodies.append(body)
            return web.json_response({"input_tokens": 100})

        async def tokenize(request):
            body = await request.json()
            self.bodies.append(body)
            return web.json_response({"count": 100, "max_model_len": 4096})

        async def generate(request):
            if self.failure:
                return web.Response(status=500, text="failure")
            body = await request.json()
            prompt = 1000 if "image_url" in str(body) else 100
            data = ('data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                    f'data: {{"usage":{{"prompt_tokens":{prompt},"completion_tokens":1,'
                    f'"total_tokens":{prompt + 1},"prompt_tokens_details":'
                    + ('{"cached_tokens":-1},"prompt_cache_hit_tokens":0' if self.bad_cache
                       else '{"cached_tokens":0}') + '}}\n\n')
            if self.done:
                data += "data: [DONE]\n\n"
            return web.Response(text=data, content_type="text/event-stream")

        app.router.add_post("/v1/messages/count_tokens", count)
        app.router.add_post("/tokenize", tokenize)
        app.router.add_post("/v1/chat/completions", generate)
        async def models(request):
            return web.json_response({"data": [{"id": "m", "created": 123}]})
        async def health(request):
            return web.json_response({"service": "strata", "model": "m", "max_context": 4096})
        app.router.add_get("/v1/models", models)
        app.router.add_get("/health", health)
        self.server = TestServer(app)
        await self.server.start_server()
        self.base = str(self.server.make_url("")).rstrip("/")
        self.session = aiohttp.ClientSession()
        self.key = client._instance_key(self.base, "")
        client._native_instances[self.key] = {
            "profile": "strata", "generation": 1, "expires": time.monotonic() + 300,
            "models": ("m",), "model_revisions": {"m": "1"}, "context_model": "m",
            "complete_usage": "inclusive-prompt-cache-v1",
            "text_projection": "equivalent-lower-bound-v1",
        }
        self.assertTrue(accounting.qualify_visual_usage(self.base, "", "m", generation=1))
        self.calibration = VisualCalibration()
        self.patch = patch.object(accounting, "visual_calibration", self.calibration)
        self.patch.start()
        png_header = b"\x89PNG\r\n\x1a\n" + b"\0" * 8 + (768).to_bytes(4, "big") + (326).to_bytes(4, "big")
        image = "data:image/png;base64," + base64.b64encode(png_header).decode()
        self.payload = {"model": "m", "reasoning_effort": "medium",
                        "messages": [{"role": "user", "content": [
                            {"type": "text", "text": "inspect image"},
                            {"type": "image_url", "image_url": {"url": image}}]}]}

    async def asyncTearDown(self):
        self.patch.stop()
        client._native_instances.pop(self.key, None)
        client._native_results.clear()
        await self.session.close()
        await self.server.close()

    async def test_direct_and_agent_success_and_truncated_stream(self):
        estimator = accounting.visual_estimator(self.base, "", "m")
        await self.controls()
        for index in range(3):
            run = stats.RunStats()
            if index == 1:
                await engine.chat_turn(self.session, self.base, "", self.payload, stats=run)
            else:
                await client.chat_stream(self.session, self.base, "", self.payload, lambda _: None, stats=run)
        self.assertEqual(estimator(768, 326, 2048), 1200)
        self.assertTrue(self.bodies)
        self.assertNotIn("image_url", str(self.bodies))
        self.done = False
        before = list(self.calibration._entries.values())[0][:]
        await engine.chat_turn(self.session, self.base, "", self.payload, stats=stats.RunStats())
        self.assertEqual(list(self.calibration._entries.values())[0], before)

    async def test_usage_requires_inclusive_consistent_totals_and_live_scope(self):
        await self.controls()
        observation = await accounting.visual_observation(
            self.session, self.base, "", self.payload, client.count_chat)
        usage = {"prompt_tokens": 1000, "completion_tokens": 1, "total_tokens": 1001,
                 "prompt_tokens_details": {"cached_tokens": 0}}
        self.assertTrue(accounting.observe_completed(observation, usage))
        self.assertFalse(accounting.observe_completed(observation, dict(usage, total_tokens=901)))
        self.assertFalse(accounting.observe_completed(
            observation, dict(usage, prompt_tokens_details={"cached_tokens": 1001})))
        self.assertFalse(accounting.observe_completed(
            observation, dict(usage, prompt_tokens_details={"cached_tokens": 0, "cache_write_tokens": 1001})))
        self.assertFalse(accounting.observe_completed(
            observation, dict(usage, noncached_input_tokens=999)))
        self.assertFalse(accounting.observe_completed(
            observation, dict(usage, prompt_cache_hit_tokens=1)))
        self.assertFalse(accounting.observe_completed(
            observation, dict(usage, prompt_tokens_details={"cached_tokens": 900})))
        client._native_instances[self.key]["generation"] = 2
        self.assertFalse(accounting.observe_completed(observation, usage))

    async def test_explicit_capabilities_and_auth_independent_identity(self):
        instance = client._native_instances[self.key]
        instance["profile"] = "vllm"
        scope = accounting.visual_scope(self.base, "", "m")
        self.assertIsNotNone(scope)
        other_key = client._instance_key(self.base, "other")
        try:
            self.assertIsNone(accounting.visual_scope(self.base, "other", "m"))
            client._native_instances[other_key] = dict(instance, generation=2)
            self.assertNotEqual(accounting.visual_scope(self.base, "other", "m"), scope)
        finally:
            client._native_instances.pop(other_key, None)

    async def test_qualified_non_strata_streams_learn(self):
        client._native_instances[self.key]["profile"] = "vllm"
        await self.controls()
        payload = dict(self.payload)
        payload.pop("reasoning_effort")
        for index in range(3):
            if index == 1:
                await engine.chat_turn(self.session, self.base, "", payload, stats=stats.RunStats())
            else:
                await client.chat_stream(self.session, self.base, "", payload, lambda _: None,
                                         stats=stats.RunStats())
        self.assertEqual(accounting.visual_estimator(self.base, "", "m")(768, 326, 2048), 1200)
        self.assertNotIn("image_url", str(self.bodies))

    async def controls(self):
        payload = {"model": "m", "messages": [{"role": "user", "content": "ordinary text"}]}
        if client._native_instances[self.key]["profile"] == "strata":
            payload["reasoning_effort"] = "medium"
        for _ in range(3):
            await client.chat_stream(self.session, self.base, "", payload, lambda _: None,
                                     stats=stats.RunStats())

    async def test_unqualified_multi_image_and_visual_nondominant_never_learn(self):
        observation = await accounting.visual_observation(
            self.session, self.base, "", self.payload, client.count_chat)
        usage = {"prompt_tokens": 1000, "completion_tokens": 1, "total_tokens": 1001,
                 "prompt_tokens_details": {"cached_tokens": 0}}
        self.assertFalse(accounting.observe_completed(observation, usage))
        await self.controls()
        self.assertFalse(accounting.observe_completed(
            observation, dict(usage, prompt_tokens=150, total_tokens=151)))
        parts = self.payload["messages"][0]["content"]
        payload = dict(self.payload, messages=[{"role": "user", "content": parts + [parts[-1]]}])
        self.assertIsNone(await accounting.visual_observation(
            self.session, self.base, "", payload, client.count_chat))

    async def test_control_contradiction_and_reprobe_invalidate_learning(self):
        await self.controls()
        for _ in range(3):
            await client.chat_stream(self.session, self.base, "", self.payload, lambda _: None,
                                     stats=stats.RunStats())
        estimator = accounting.visual_estimator(self.base, "", "m")
        self.assertEqual(estimator(768, 326, 2048), 1200)
        instance = client._native_instances[self.key]
        control = {"scope": accounting.visual_scope(self.base, "", "m"),
                   "instance": self.key, "generation": instance["generation"], "control": 99}
        self.assertFalse(accounting.observe_completed(control, {
            "prompt_tokens": 100, "completion_tokens": 1, "total_tokens": 101,
            "prompt_tokens_details": {"cached_tokens": 0}}))
        self.assertEqual(estimator(768, 326, 2048), 2048)
        await self.controls()
        self.assertEqual(estimator(768, 326, 2048), 2048)
        instance["generation"] = 2
        instance.pop("visual_text_controls")
        self.assertEqual(estimator(768, 326, 2048), 2048)
        self.assertFalse(accounting.observe_completed(control, {
            "prompt_tokens": 99, "completion_tokens": 1, "total_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 0}}))

    async def test_discovery_does_not_qualify_usage_or_created_revision(self):
        result = await client.probe(self.session, self.base, "")
        self.assertEqual(result["profile"], "strata")
        instance = client._native_instances[self.key]
        self.assertNotIn("complete_usage", instance)
        self.assertNotIn("model_revisions", instance)
        self.assertNotIn("visual_text_controls", instance)
        self.assertNotIn("verified_visual_usage", instance)
        self.assertEqual(accounting.visual_estimator(self.base, "", "m")(768, 326, 2048), 2048)
        first = accounting.visual_scope(self.base, "", "m")
        await client.probe(self.session, self.base, "")
        self.assertNotEqual(accounting.visual_scope(self.base, "", "m"), first)

    async def test_overrides_disable_learning_and_request_estimates(self):
        await self.controls()
        for _ in range(3):
            await client.chat_stream(self.session, self.base, "", self.payload, lambda _: None,
                                     stats=stats.RunStats())
        for override in ({"chat_template": "different"}, {"mm_processor_kwargs": {"size": 42}},
                         {"image_processor_kwargs": {}}, {"custom_transform": True}):
            payload = dict(self.payload, **override)
            self.assertIsNone(await accounting.visual_observation(
                self.session, self.base, "", payload, client.count_chat))
            estimator = accounting.visual_estimator(self.base, "", "m", payload)
            self.assertEqual(estimator(768, 326, 2048), 2048)
            self.assertEqual(estimator.status(768, 326, 2048)["reason"], "preprocessing_override")
            run = stats.RunStats()
            run.visual_estimator = accounting.visual_estimator(self.base, "", "m")
            request = run.start(payload)
            self.assertEqual(request["visual_status"][0]["reason"], "preprocessing_override")
        self.assertEqual(accounting.visual_estimator(self.base, "", "m").status(768, 326, 2048),
                         {"estimate": 1200, "source": "calibrated", "confidence": "empirical",
                          "observations": 3, "reason": None})

    async def test_actual_direct_and_agent_hooks_reject_failed_or_incomplete(self):
        await self.controls()
        with patch.object(accounting, "observe_completed", wraps=accounting.observe_completed) as observe:
            await client.chat_stream(self.session, self.base, "", self.payload, lambda _: None,
                                     stats=stats.RunStats())
            await engine.chat_turn(self.session, self.base, "", self.payload, stats=stats.RunStats())
            self.assertEqual(observe.call_count, 2)
            self.done = False
            await client.chat_stream(self.session, self.base, "", self.payload, lambda _: None,
                                     stats=stats.RunStats())
            await engine.chat_turn(self.session, self.base, "", self.payload, stats=stats.RunStats())
            self.assertEqual(observe.call_count, 2)
            self.failure = True
            with self.assertRaises(RuntimeError):
                await client.chat_stream(self.session, self.base, "", self.payload, lambda _: None,
                                         stats=stats.RunStats())
            with self.assertRaises(RuntimeError):
                await engine.chat_turn(self.session, self.base, "", self.payload, stats=stats.RunStats())
            self.assertEqual(observe.call_count, 2)

    async def test_unverified_visual_usage_never_learns_even_with_matching_text(self):
        instance = client._native_instances[self.key]
        instance.pop("verified_visual_usage")
        self.assertFalse(accounting.qualify_visual_usage(self.base, "", "m", generation=2))
        await self.controls()
        for _ in range(3):
            await client.chat_stream(self.session, self.base, "", self.payload, lambda _: None,
                                     stats=stats.RunStats())
        self.assertFalse(self.calibration._entries)
        status = accounting.visual_estimator(self.base, "", "m").status(768, 326, 2048)
        self.assertEqual(status["reason"], "unverified_visual_usage")
        self.assertEqual(status["estimate"], 2048)

    async def test_raw_invalid_cached_value_is_not_masked_by_normalization(self):
        await self.controls()
        self.bad_cache = True
        for _ in range(3):
            await client.chat_stream(self.session, self.base, "", self.payload, lambda _: None,
                                     stats=stats.RunStats())
        self.assertFalse(self.calibration._entries)


if __name__ == "__main__":
    unittest.main()
