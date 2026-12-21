"""Production calibration's bounded probe and persistent numeric evidence."""
import tempfile
import unittest
import asyncio
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from providers import accounting, discovery
from services.video_config import DEFAULT_SETTINGS
from tests import test_video_generation as fixture
from tests.test_video_preparation import tensor_video


class Response:
    status = 200

    def __init__(self, body):
        self.body = body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def json(self, **kwargs):
        prompt = 20 + 480 * (len(self.body["messages"][0]["content"]) - 1)
        return {"usage": {"prompt_tokens": prompt, "completion_tokens": 1,
                          "total_tokens": prompt + 1,
                          "prompt_tokens_details": {"cached_tokens": 0}}}


class Session:
    def __init__(self):
        self.bodies = []

    def post(self, url, **kwargs):
        self.bodies.append(kwargs["json"])
        return Response(kwargs["json"])


class ProductionCalibrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_normal_discovery_without_vision_field_allows_official_probe(self):
        class ModelsResponse:
            status = 200
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                pass
            async def json(self, **kwargs):
                return {"data": [{"id": "m", "object": "model", "owned_by": "openai"}]}
        class DiscoverySession:
            def get(self, *args, **kwargs):
                return ModelsResponse()
        async def no_metadata(*args):
            return None
        base = "https://api.openai.com/v1"
        discovered = await discovery.probe(DiscoverySession(), base, "", _get_json=no_metadata)
        self.assertIsNone(discovered["models"][0]["vision"])
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                "sys.modules", config=SimpleNamespace(CACHE_PATH=folder + "/providers.json",
                                                       cached_models=lambda _: discovered["models"])):
            self.assertTrue(accounting._official_visual_contract(base, "m"))
            session = Session()
            result = await accounting.calibrate_frame(
                session, base, "", "m",
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}, 1, 1)
            self.assertEqual(result["probe_requests"], 6)

    async def test_probe_persists_and_reuses_without_user_data(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.dict("sys.modules", config=SimpleNamespace(
                    CACHE_PATH=folder + "/providers.json",
                    cached_models=lambda _: [{"id": "m", "vision": True}])):
            session = Session()
            image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
            args = (session, "https://api.openai.com/v1", "", "m", image, 100, 50)
            result = await accounting.calibrate_frame(*args)
            self.assertEqual(result["probe_requests"], 6)
            self.assertEqual(accounting.production_saved(args[1], "m", 100, 50), 600)
            self.assertEqual((await accounting.calibrate_frame(*args))["probe_requests"], 0)
            self.assertEqual(len(session.bodies), 6)
            self.assertTrue(all(body["messages"][0]["content"][0]["text"] == "Reply OK."
                                for body in session.bodies))
            self.assertTrue(all(set(body) == {"model", "messages", "max_tokens", "stream"}
                                for body in session.bodies))
            self.assertEqual(accounting.production_saved(args[1], "m", 101, 50), None)
            result = await accounting.calibrate_frame(
                session, "https://proxy.example/v1", "", "m", image, 100, 50)
            self.assertEqual(result, {"reason": "unverified_visual_usage", "probe_requests": 0})

    async def test_contradictory_cache_usage_does_not_save(self):
        class BadResponse(Response):
            async def json(self, **kwargs):
                data = await super().json(**kwargs)
                data["usage"]["prompt_cache_hit_tokens"] = 1
                return data

        class BadSession(Session):
            def post(self, url, **kwargs):
                self.bodies.append(kwargs["json"])
                return BadResponse(kwargs["json"])

        with tempfile.TemporaryDirectory() as folder, \
                patch.dict("sys.modules", config=SimpleNamespace(
                    CACHE_PATH=folder + "/providers.json",
                    cached_models=lambda _: [{"id": "m", "vision": True}])):
            session = BadSession()
            result = await accounting.calibrate_frame(
                session, "https://api.openai.com/v1", "", "m",
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}, 1, 1)
            self.assertEqual(result, {"reason": "incomplete_or_cached_usage", "probe_requests": 1})
            self.assertIsNone(accounting.production_saved("https://api.openai.com/v1", "m", 1, 1))

    async def test_cached_inclusive_usage_and_contradictory_aliases(self):
        usage = {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102,
                 "prompt_tokens_details": {"cached_tokens": 40}, "prompt_cache_hit_tokens": 40}
        self.assertEqual(accounting._complete_prompt_usage(usage), 100)
        self.assertIsNone(accounting._complete_prompt_usage(dict(usage, prompt_cache_hit_tokens=41)))
        self.assertIsNone(accounting._complete_prompt_usage(dict(usage, total_tokens=103)))
        self.assertIsNone(accounting._complete_prompt_usage(
            dict(usage, prompt_tokens_details={"cached_tokens": 101})))
        self.assertIsNone(accounting._complete_prompt_usage(
            dict(usage, cache_write_tokens=61)))
        self.assertIsNone(accounting._complete_prompt_usage(
            dict(usage, cache_write_tokens=20, noncached_input_tokens=60)))
        self.assertEqual(accounting._complete_prompt_usage(
            dict(usage, cache_write_tokens=20, noncached_input_tokens=40)), 100)

    async def test_probe_rejects_missing_usage_and_propagates_http_failure(self):
        class Missing(Response):
            async def json(self, **kwargs):
                return {}
        class Failure(Response):
            status = 401
            async def text(self):
                return "unauthorized"
        class FailureSession:
            def __init__(self, response):
                self.response = response
            def post(self, url, **kwargs):
                return self.response(kwargs["json"])
        with patch.object(accounting, "_official_visual_contract", return_value=True), \
                patch.object(accounting, "_production_revision", return_value="unknown"), \
                patch.object(accounting, "production_saved", return_value=None):
            args = ("https://api.openai.com/v1", "", "m", {"type": "image_url"}, 1, 1)
            result = await accounting.calibrate_frame(FailureSession(Missing), *args)
            self.assertEqual(result, {"reason": "missing_usage", "probe_requests": 1})
            with self.assertRaises(RuntimeError):
                await accounting.calibrate_frame(FailureSession(Failure), *args)

    async def test_saved_revision_and_shared_image_estimator(self):
        metadata = [{"id": "m", "vision": None, "revision": "r1",
                     "vision_processor_revision": "p1"}]
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                "sys.modules", config=SimpleNamespace(CACHE_PATH=folder + "/providers.json",
                                                       cached_models=lambda _: metadata)):
            base = "https://api.openai.com/v1"
            revision = accounting._production_revision(base, "", "m")
            accounting._production_store(base, "m", 20, 10, 456, revision)
            estimator = accounting.visual_estimator(base, "", "m")
            self.assertEqual(estimator(20, 10, 1000), 456)
            metadata[0]["vision_processor_revision"] = "p2"
            self.assertEqual(estimator(20, 10, 1000), 1000)
            metadata[0]["vision_processor_revision"] = "p1"
            self.assertEqual(accounting.visual_estimator(base, "", "m")(20, 10, 1000), 456)

    async def test_partial_revisions_isolate_processor_and_use_short_expiry(self):
        metadata = [{"id": "m", "vision": None, "vision_processor_revision": "p1"}]
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                "sys.modules", config=SimpleNamespace(CACHE_PATH=folder + "/providers.json",
                                                       cached_models=lambda _: metadata)):
            base = "https://api.openai.com/v1"
            first = accounting._production_revision(base, "", "m")
            accounting._production_store(base, "m", 20, 10, 456, first)
            metadata[0]["vision_processor_revision"] = "p2"
            second = accounting._production_revision(base, "", "m")
            self.assertNotEqual(first, second)
            self.assertIsNone(accounting.production_saved(base, "m", 20, 10, second))
            self.assertEqual(accounting._revision_ttl(first), accounting._PRODUCTION_TTL)
            metadata[0]["revision"] = "r1"
            complete = accounting._production_revision(base, "", "m")
            self.assertGreater(accounting._revision_ttl(complete), accounting._PRODUCTION_TTL)
            del metadata[0]["vision_processor_revision"]
            partial = accounting._production_revision(base, "", "m")
            self.assertEqual(accounting._revision_ttl(partial), accounting._PRODUCTION_TTL)
            accounting._production_store(base, "m", 20, 10, 456, partial)
            with patch.object(accounting.time, "time", return_value=accounting.time.time() + 4 * 86400):
                self.assertIsNone(accounting.production_saved(base, "m", 20, 10, partial))

    async def test_scaling_contradiction_does_not_save(self):
        class FlatResponse(Response):
            async def json(self, **kwargs):
                data = await super().json(**kwargs)
                if len(self.body["messages"][0]["content"]) == 3:
                    data["usage"]["prompt_tokens"] = 500
                    data["usage"]["total_tokens"] = 501
                return data
        class FlatSession(Session):
            def post(self, url, **kwargs):
                self.bodies.append(kwargs["json"])
                return FlatResponse(kwargs["json"])
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                "sys.modules", config=SimpleNamespace(CACHE_PATH=folder + "/providers.json",
                    cached_models=lambda _: [{"id": "m", "vision": None}])):
            result = await accounting.calibrate_frame(FlatSession(), "https://api.openai.com/v1", "", "m",
                                                      {"type": "image_url"}, 1, 1)
            self.assertEqual(result, {"reason": "contradictory_scaling", "probe_requests": 6})
            self.assertIsNone(accounting.production_saved("https://api.openai.com/v1", "m", 1, 1))

    async def test_store_failure_is_not_reported_as_calibrated(self):
        with patch.object(accounting, "_official_visual_contract", return_value=True), \
                patch.object(accounting, "_production_revision", return_value="unknown"), \
                patch.object(accounting, "production_saved", return_value=None), \
                patch.object(accounting, "_production_store", return_value=False):
            session = Session()
            result = await accounting.calibrate_frame(
                session, "https://api.openai.com/v1", "", "m", {"type": "image_url"}, 1, 1)
            self.assertEqual(result, {"reason": "cache_unavailable", "probe_requests": 6})
            self.assertEqual(len(session.bodies), 6)

    async def test_oversized_scaling_probe_stops_before_dispatch(self):
        from providers import capabilities
        def validate(body, **kwargs):
            if len(body["messages"][0]["content"]) > 2:
                raise ValueError("probe exceeds resource bound")
        with patch.object(accounting, "_official_visual_contract", return_value=True), \
                patch.object(accounting, "_production_revision", return_value="unknown"), \
                patch.object(accounting, "production_saved", return_value=None), \
                patch.object(capabilities, "validate_request_size", side_effect=validate), \
                patch.object(capabilities, "validate_image_limit", return_value=True), \
                patch.object(capabilities, "model_request_limit", return_value=None):
            session = Session()
            result = await accounting.calibrate_frame(
                session, "https://api.openai.com/v1", "", "m", {"type": "image_url"}, 1, 1)
            self.assertEqual(result, {"reason": "probe_payload_limit", "probe_requests": 5})
            self.assertEqual(len(session.bodies), 5)

    async def test_inflight_interrupt_and_configured_timeout(self):
        class HangingSession:
            def post(self, url, **kwargs):
                self.timeout = kwargs["timeout"].total
                return HangingResponse()
        class HangingResponse:
            async def __aenter__(self):
                await asyncio.Event().wait()
            async def __aexit__(self, *args):
                pass
        session = HangingSession()
        calls = 0
        def interrupt():
            nonlocal calls
            calls += 1
            if calls > 1:
                raise RuntimeError("interrupted")
        with patch.object(accounting, "_official_visual_contract", return_value=True), \
                patch.object(accounting, "_production_revision", return_value="unknown"), \
                patch.object(accounting, "production_saved", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                await accounting.calibrate_frame(session, "https://api.openai.com/v1", "", "m",
                                                 {"type": "image_url"}, 1, 1, interrupt,
                                                 timeout_seconds=4)
        self.assertEqual(session.timeout, 4)

    async def test_persistence_restart_corruption_and_concurrent_bound(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.dict("sys.modules", config=SimpleNamespace(
                    CACHE_PATH=folder + "/providers.json",
                    cached_models=lambda _: [{"id": "m", "vision": None}])):
            base = "https://api.openai.com/v1"
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(lambda n: accounting._production_store(base, "m", n + 1, 1, 100, "unknown"),
                              range(160)))
            path = folder + "/providers.json.visual.sqlite3"
            with closing(sqlite3.connect(path)) as db:
                self.assertLessEqual(db.execute("SELECT COUNT(*) FROM observations").fetchone()[0], 128)
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            accounting._production_store(base, "m", 999, 1, 345, "unknown")
            code = ("import sys,types; sys.modules['config']=types.SimpleNamespace(CACHE_PATH=sys.argv[1]);"
                    "from providers.accounting import production_saved;"
                    "print(production_saved('https://api.openai.com/v1','m',999,1))")
            result = subprocess.run([sys.executable, "-c", code, folder + "/providers.json"],
                                    capture_output=True, text=True, check=True)
            self.assertEqual(result.stdout.strip(), "345")
            with open(path, "wb") as handle:
                handle.write(b"corrupt")
            self.assertIsNone(accounting.production_saved(base, "m", 999, 1))
            self.assertFalse(accounting._production_store(base, "m", 999, 1, 345, "unknown"))
            result = await accounting.calibrate_frame(
                Session(), base, "", "m", {"type": "image_url"}, 999, 1)
            self.assertEqual(result, {"reason": "cache_unavailable", "probe_requests": 6})


class GenerateCalibrationTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixture.GenerateVideoTests.asyncSetUp
    asyncTearDown = fixture.GenerateVideoTests.asyncTearDown
    frames = fixture.GenerateVideoTests.frames

    async def test_uncalibrated_overflow_never_blocks_or_reduces_frames(self):
        from providers import client
        for policy in ("error", "reduce_frames", "reduce_resolution", "balanced"):
            with self.subTest(policy=policy), \
                    patch.object(client, "reliable_context", return_value=247000), \
                    patch.object(client, "count_chat", new=AsyncMock(return_value=None)), \
                    patch.object(accounting, "may_count_multimodal", return_value=False), \
                    patch.object(accounting, "production_saved", return_value=None), \
                    patch.object(self.nodes["preparation"].context, "visual_tokens", return_value=768):
                await self.nodes["generate"].LLMGenerate.execute(
                    self.model, prompt="video", video=tensor_video(266, 2),
                    model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(),
                                                       sampling="all_frames",
                                                       context_overflow=policy)})
                self.assertEqual(len(self.frames(self.requests[-1])), 266)

    async def test_failed_calibration_cannot_enforce_generic_budget(self):
        from providers import client
        with patch.object(client, "reliable_context", return_value=2000), \
                patch.object(accounting, "_official_visual_contract", return_value=True), \
                patch.object(accounting, "production_saved", return_value=None), \
                patch.object(accounting, "may_count_multimodal", return_value=False), \
                patch.object(accounting, "calibrate_frame", new=AsyncMock(
                    return_value={"reason": "cache_unavailable", "probe_requests": 6})):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="video", video=tensor_video(8, 2),
                model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                                   context_overflow="error",
                                                   calibrate_frame_tokens=True)})
        self.assertEqual(len(self.frames(self.requests[-1])), 8)

    async def test_passive_visual_observations_do_not_authorize_token_gate(self):
        from providers import client
        def estimate(width, height, fallback):
            return 100000
        estimate.status = lambda *args: {"source": "calibrated", "reason": None,
                                         "estimate": 100000}
        with patch.object(client, "reliable_context", return_value=2000), \
                patch.object(accounting, "may_count_multimodal", return_value=False), \
                patch.object(accounting, "visual_estimator", return_value=estimate):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="video", video=tensor_video(8, 2),
                model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                                   context_overflow="error")})
        self.assertEqual(len(self.frames(self.requests[-1])), 8)

    async def test_unrelated_one_pixel_calibration_cannot_reject_actual_frames(self):
        from providers import client
        with patch.object(client, "reliable_context", return_value=2000), \
                patch.object(accounting, "_official_visual_contract", return_value=True), \
                patch.object(accounting, "may_count_multimodal", return_value=False), \
                patch.object(accounting, "production_saved", side_effect=lambda base, model, w, h, *args:
                             100000 if (w, h) == (1, 1) else None):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="video", video=tensor_video(8, 2),
                model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                                   context_overflow="error")})
        self.assertEqual(len(self.frames(self.requests[-1])), 8)

    async def test_saved_calibration_still_enforces_overflow(self):
        from providers import client
        for policy in ("error", "reduce_frames"):
            with self.subTest(policy=policy), \
                    patch.object(client, "reliable_context", return_value=4096), \
                    patch.object(accounting, "_official_visual_contract", return_value=True), \
                    patch.object(accounting, "production_saved", return_value=1000), \
                    patch.object(accounting, "may_count_multimodal", return_value=False):
                run = self.nodes["generate"].LLMGenerate.execute(
                    self.model, prompt="video", video=tensor_video(8, 2),
                    model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(),
                                                       sampling="all_frames",
                                                       context_overflow=policy)})
                if policy == "error":
                    with self.assertRaisesRegex(ValueError, "estimated"):
                        await run
                else:
                    await run
                    self.assertLess(len(self.frames(self.requests[-1])), 8)

    async def test_generate_probes_only_when_enabled_and_passes_sampled_frames(self):
        probe = AsyncMock(return_value={"reason": "calibrated_unknown_revision", "probe_requests": 6})
        with patch.object(accounting, "_official_visual_contract", return_value=True), \
                patch.object(accounting, "may_count_multimodal", return_value=False), \
                patch.object(accounting, "calibrate_frame", probe):
            for enabled in (False, True):
                await self.nodes["generate"].LLMGenerate.execute(
                    self.model, prompt="private prompt", video=tensor_video(4, 2),
                    model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(),
                                                       sampling="all_frames",
                                                       calibrate_frame_tokens=enabled)})
                self.assertEqual(probe.await_count, int(enabled))
            images = probe.await_args.args[4]
            self.assertTrue(images)
            self.assertLessEqual(len(images), 3)
            self.assertTrue(all(part["image_url"]["url"].startswith("data:image/png;base64,")
                                for part in images))
            self.assertEqual(len(self.frames(self.requests[-1])), 4)

    async def test_saved_tensor_profile_skips_sample_preparation(self):
        probe = AsyncMock()
        service = self.nodes["preparation"].video_content
        with patch.object(accounting, "_official_visual_contract", return_value=True), \
                patch.object(accounting, "production_saved", return_value=700), \
                patch.object(accounting, "may_count_multimodal", return_value=False), \
                patch.object(accounting, "calibrate_frame", probe), \
                patch.object(service, "prepare", wraps=service.prepare) as prepare:
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="video", video=tensor_video(4, 2),
                model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                                   calibrate_frame_tokens=True)})
            self.assertEqual(probe.await_count, 0)
            self.assertEqual(prepare.call_count, 1)
            self.assertFalse(prepare.call_args.kwargs.get("calibration_sample"))

    async def test_failed_native_candidate_falls_back_to_probe(self):
        from providers import client
        probe = AsyncMock(return_value={"reason": "calibrated_unknown_revision", "probe_requests": 6})
        with patch.object(accounting, "_official_visual_contract", return_value=True), \
                patch.object(accounting, "production_saved", return_value=None), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(accounting, "calibrate_frame", probe), \
                patch.object(client, "count_chat", new=AsyncMock(return_value=None)):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="video", video=tensor_video(4, 2),
                model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                                   calibrate_frame_tokens=True)})
            self.assertEqual(probe.await_count, 1)

    async def test_failed_native_candidate_rechecks_calibrated_frame_cost(self):
        from providers import client
        saved = [None]

        async def calibrate(*args, **kwargs):
            saved[0] = 100000
            return {"reason": "calibrated_unknown_revision", "probe_requests": 6}

        with patch.object(accounting, "_official_visual_contract", return_value=True), \
                patch.object(accounting, "production_saved", side_effect=lambda *args: saved[0]), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(accounting, "calibrate_frame", side_effect=calibrate), \
                patch.object(client, "count_chat", new=AsyncMock(return_value=None)):
            with self.assertRaisesRegex(self.nodes["preparation"].context.ContextBudgetError, "estimated"):
                await self.nodes["generate"].LLMGenerate.execute(
                    self.model, prompt="video", video=tensor_video(4, 2),
                    context_management={"max_context": 4096},
                    model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(),
                                                       sampling="all_frames",
                                                       context_overflow="error",
                                                       calibrate_frame_tokens=True)})
