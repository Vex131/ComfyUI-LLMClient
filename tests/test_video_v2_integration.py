"""V2 public Generate and context contracts using real media + loopback provider."""
import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import torch

from core import context
from core.agent import engine
from providers import accounting, capabilities, client
from services import video
from services.video_config import DEFAULT_SETTINGS
from tests import test_video_generation as fixture
from tests.test_video_preparation import tensor_video
from comfy_api.latest._input_impl.video_types import VideoFromComponents, VideoFromList
from comfy_api.latest._util import VideoComponents


class VideoV2Integration(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixture.GenerateVideoTests.asyncSetUp
    asyncTearDown = fixture.GenerateVideoTests.asyncTearDown
    frames = fixture.GenerateVideoTests.frames
    media_urls = fixture.GenerateVideoTests.media_urls

    async def test_every_method_and_policy_reaches_provider(self):
        source = tensor_video(20, 4)
        for method in ("all_frames", "fixed_fps", "uniform_count"):
            for overflow in ("error", "reduce_frames", "reduce_resolution", "balanced"):
                with self.subTest(method=method, overflow=overflow):
                    options = dict(DEFAULT_SETTINGS.as_dict(), sampling=method,
                                   context_overflow=overflow, target_frames=12,
                                   sample_fps=1, interval_seconds=2)
                    self.requests.clear()
                    await self.nodes["generate"].LLMGenerate.execute(
                        self.model, prompt="synthetic video", video=source,
                        model_config={"video_config": options})
                    self.assertEqual(len(self.requests), 1)
                    self.assertGreater(len(self.frames(self.requests[0])), 0)
                    if method == "all_frames":
                        self.assertEqual(len(self.frames(self.requests[0])), 20)

    async def test_300_frames_and_40_references_prefix_reuse_without_preparation(self):
        source = tensor_video(300, 60)
        references = np.full((40, 8, 12, 3), .25, np.float32)
        with patch.object(client, "reliable_context", return_value=1_000_000), \
                patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
            first = await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="all originals", video=source, image=references,
                model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                                    max_megapixels=0)})
            self.assertEqual(len(self.frames(self.requests[-1])), 340)
            first_messages = self.requests[-1]["messages"]
            self.assertEqual(prepare.call_count, 1)
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="continue", session=first[2])
            self.assertEqual(prepare.call_count, 1)
            self.assertEqual(self.requests[-1]["messages"][:len(first_messages)], first_messages)
            self.assertEqual(len(self.frames(self.requests[-1])), 340)

    async def test_unknown_capacity_rejects_before_media_decode(self):
        with patch.object(client, "reliable_context", return_value=None), \
                patch.object(video, "_inspect", side_effect=AssertionError("decoded")):
            with self.assertRaisesRegex(ValueError, "capacity is unknown"):
                await self.nodes["generate"].LLMGenerate.execute(self.model, video=object())
        self.assertEqual(self.requests, [])

    async def test_mixed_dimensions_do_not_extrapolate_calibrated_frame_costs(self):
        other = VideoFromComponents(VideoComponents(
            images=torch.zeros((4, 16, 24, 3)), frame_rate=Fraction(2)))
        source = VideoFromList([tensor_video(4, 2), other])
        for policy in ("error", "reduce_frames", "reduce_resolution", "balanced"):
            with self.subTest(policy=policy), \
                    patch.object(client, "reliable_context", return_value=7000), \
                    patch.object(accounting, "_official_visual_contract", return_value=True), \
                    patch.object(accounting, "production_saved", side_effect=lambda base, model, w, h, *args:
                                 1000 if (w, h) == (12, 8) else None), \
                    patch.object(accounting, "may_count_multimodal", return_value=False):
                await self.nodes["generate"].LLMGenerate.execute(
                    self.model, video=source, model_config={"video_config": dict(
                        DEFAULT_SETTINGS.as_dict(), sampling="all_frames", context_overflow=policy)})
                frames = self.frames(self.requests[-1])
                self.assertEqual([(frame.width, frame.height) for frame in frames],
                                 [(12, 8)] * 4 + [(24, 16)] * 4)

    async def test_calibrated_video_cannot_authorize_generic_reference_rejection(self):
        def estimate(width, height, fallback):
            return 1000 if (width, height) == (12, 8) else 100000
        estimate.status = lambda w, h, fallback: {
            "estimate": estimate(w, h, fallback),
            "source": "calibrated" if (w, h) == (12, 8) else "generic",
            "reason": "saved_revision" if (w, h) == (12, 8) else None}
        with patch.object(client, "reliable_context", return_value=20000), \
                patch.object(accounting, "visual_estimator", return_value=estimate), \
                patch.object(accounting, "may_count_multimodal", return_value=False):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, video=tensor_video(4, 2), image=np.zeros((1, 16, 24, 3), np.float32),
                model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                                   context_overflow="error")})
        self.assertEqual(len(self.frames(self.requests[-1])), 5)

    async def test_authoritative_complete_multimodal_count_beats_generic_estimate(self):
        async def count(_session, _base, _key, payload):
            return {"status": "ok", "authoritative": True, "equivalent": True,
                    "tokens": 200 if len(self.frames(payload)) else 100}

        with patch.object(client, "reliable_context", return_value=2000), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(client, "count_chat", side_effect=count):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, video=tensor_video(8, 4), model_config={"video_config": dict(
                    DEFAULT_SETTINGS.as_dict(), sampling="all_frames", context_overflow="error")})
        self.assertEqual(len(self.frames(self.requests[-1])), 8)

    async def test_complete_count_can_fit_when_pre_video_template_count_does_not(self):
        async def count(_session, _base, _key, payload):
            return {"status": "ok", "authoritative": True, "equivalent": True,
                    "tokens": 200 if self.frames(payload) else 2100}

        with patch.object(client, "reliable_context", return_value=2000), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(client, "count_chat", side_effect=count):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, video=tensor_video(4, 2), model_config={"video_config": dict(
                    DEFAULT_SETTINGS.as_dict(), sampling="all_frames", context_overflow="error")})
        self.assertEqual(len(self.frames(self.requests[-1])), 4)

    async def test_unrepresentable_multimodal_count_leaves_generic_estimates_advisory(self):
        async def count(_session, _base, _key, payload):
            if self.frames(payload):
                return None
            return {"status": "ok", "authoritative": True, "equivalent": True, "tokens": 100}

        with patch.object(client, "reliable_context", return_value=2000), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(client, "count_chat", side_effect=count):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, video=tensor_video(8, 4), model_config={"video_config": dict(
                    DEFAULT_SETTINGS.as_dict(), sampling="all_frames", context_overflow="error")})
        self.assertEqual(len(self.frames(self.requests[-1])), 8)

    async def test_agent_native_tools_count_matches_actual_request_with_inherited_media(self):
        first = await self.nodes["generate"].LLMGenerate.execute(
            self.model, prompt="reference", image=np.zeros((1, 8, 12, 3), np.float32))
        counts = []

        async def count(_session, _base, _key, payload):
            counts.append(payload)
            return {"status": "ok", "authoritative": True, "equivalent": True, "tokens": 200}

        self.requests.clear()
        with patch.object(client, "reliable_context", return_value=2000), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(client, "count_chat", side_effect=count):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="inspect", session=first[2], video=tensor_video(4, 2),
                model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                                   context_overflow="error")},
                agent_config={"assets_tool": False, "web_tool": False,
                              "inspect_workflow_tool": True, "tool_mode": "native",
                              "tool_registration": "dynamic"})
        sent = {key: value for key, value in self.requests[0].items()
                if key not in ("stream", "stream_options")}
        self.assertTrue(sent.get("tools"))
        self.assertEqual(sent["tool_choice"], "auto")
        self.assertEqual(len(self.frames(sent)), 5)
        self.assertTrue(any(item == sent for item in counts))

    async def test_agent_native_schema_complete_count_matches_request(self):
        counts = []

        async def count(_session, _base, _key, payload):
            counts.append(payload)
            return {"status": "ok", "authoritative": True, "equivalent": True, "tokens": 200}

        self.mode = "repair"
        with patch.object(client, "reliable_context", return_value=2000), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(client, "count_chat", side_effect=count), \
                patch.object(client, "use_native_json", return_value=True), \
                patch.object(engine, "use_native_json", return_value=True):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="json", video=tensor_video(4, 2),
                output_format="json", json_enforcement="auto", json_retries=1,
                model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                                   context_overflow="error")},
                agent_config={"assets_tool": False, "web_tool": False,
                              "inspect_workflow_tool": False, "tool_mode": "native"})
        sent = {key: value for key, value in self.requests[0].items()
                if key not in ("stream", "stream_options")}
        self.assertIn("response_format", sent)
        self.assertTrue(any(item == sent for item in counts))

    async def test_authoritative_overflow_obeys_all_four_policies(self):
        source = VideoFromComponents(VideoComponents(
            images=torch.zeros((4, 600, 600, 3)), frame_rate=Fraction(2)))

        async def count(_session, _base, _key, payload):
            frames = self.frames(payload)
            tokens = 2500 if len(frames) == 4 and frames[0].width == 600 else 200
            return {"status": "ok", "authoritative": True, "equivalent": True, "tokens": tokens}

        for policy in ("error", "reduce_frames", "reduce_resolution", "balanced"):
            with self.subTest(policy=policy), \
                    patch.object(client, "reliable_context", return_value=2000), \
                    patch.object(accounting, "may_count_multimodal", return_value=True), \
                    patch.object(client, "count_chat", side_effect=count):
                self.requests.clear()
                config = {"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                                context_overflow=policy)}
                if policy == "error":
                    with self.assertRaises(context.ContextBudgetError):
                        await self.nodes["generate"].LLMGenerate.execute(
                            self.model, video=source, model_config=config)
                    self.assertEqual(self.requests, [])
                else:
                    await self.nodes["generate"].LLMGenerate.execute(
                        self.model, video=source, model_config=config)
                    frames = self.frames(self.requests[-1])
                    if policy == "reduce_frames":
                        self.assertLess(len(frames), 4)
                        self.assertEqual(frames[0].width, 600)
                    elif policy == "reduce_resolution":
                        self.assertEqual(len(frames), 4)
                        self.assertLess(frames[0].width, 600)
                    else:
                        self.assertTrue(len(frames) < 4 or frames[0].width < 600)

    async def test_unrepresentable_count_never_compromises_media_from_generic_estimates(self):
        source = VideoFromComponents(VideoComponents(
            images=torch.zeros((4, 600, 600, 3)), frame_rate=Fraction(2)))

        async def count(_session, _base, _key, payload):
            if self.frames(payload):
                return {"status": "ok", "authoritative": False, "equivalent": False, "tokens": 1}
            return {"status": "ok", "authoritative": True, "equivalent": True, "tokens": 200}

        for policy in ("error", "reduce_frames", "reduce_resolution", "balanced"):
            with self.subTest(policy=policy), \
                    patch.object(client, "reliable_context", return_value=2800), \
                    patch.object(accounting, "may_count_multimodal", return_value=True), \
                    patch.object(client, "count_chat", side_effect=count):
                self.requests.clear()
                config = {"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                                context_overflow=policy)}
                await self.nodes["generate"].LLMGenerate.execute(
                    self.model, video=source, model_config=config)
                frames = self.frames(self.requests[-1])
                self.assertEqual(len(frames), 4)
                self.assertEqual([(frame.width, frame.height) for frame in frames], [(600, 600)] * 4)

    async def test_authoritative_overflow_recounts_multiple_policy_adjustments(self):
        async def count(_session, _base, _key, payload):
            size = len(self.frames(payload))
            return {"status": "ok", "authoritative": True, "equivalent": True,
                    "tokens": 2500 if size > 3 else 200}

        with patch.object(client, "reliable_context", return_value=2000), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(client, "count_chat", side_effect=count):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, video=tensor_video(8, 4), model_config={"video_config": dict(
                    DEFAULT_SETTINGS.as_dict(), sampling="all_frames", context_overflow="reduce_frames")})
        self.assertLessEqual(len(self.frames(self.requests[-1])), 3)

    async def test_exact_fit_refines_halving_and_counts_complete_request(self):
        sizes = []

        async def count(_session, _base, _key, payload):
            size = len(self.frames(payload))
            sizes.append(size)
            return {"status": "ok", "authoritative": True, "equivalent": True,
                    "tokens": 100 + size * 100}

        with patch.object(client, "reliable_context", return_value=800), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(client, "count_chat", side_effect=count):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, video=tensor_video(12, 4), model_config={"max_output_tokens": 100,
                    "video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                         context_overflow="reduce_frames")})
        self.assertEqual(len(self.frames(self.requests[-1])), 6)
        self.assertIn(6, sizes)
        self.assertLessEqual(len(sizes), 9)

    async def test_refinement_count_unavailable_retains_counted_fitting_candidate(self):
        sizes = []

        async def count(_session, _base, _key, payload):
            size = len(self.frames(payload))
            sizes.append(size)
            if size == 9:
                return None
            return {"status": "ok", "authoritative": True, "equivalent": True,
                    "tokens": 100 + size * 100}

        with patch.object(client, "reliable_context", return_value=800), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(client, "count_chat", side_effect=count):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, video=tensor_video(12, 4), model_config={"max_output_tokens": 100,
                    "video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                         context_overflow="reduce_frames")})
        self.assertIn(9, sizes)
        self.assertEqual(len(self.frames(self.requests[-1])), 6)

    async def test_agent_exact_suffix_growth_preserves_unknown_output_headroom(self):
        self.mode = "agent"
        counted_tool_results = []

        async def count(_session, _base, _key, payload):
            has_result = any(message.get("role") == "tool"
                             for message in payload.get("messages", []))
            if has_result:
                counted_tool_results.append(payload)
            return {"status": "ok", "authoritative": True, "equivalent": True,
                    "tokens": 1701 if has_result else 200}

        with patch.object(client, "reliable_context", return_value=2000), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(client, "count_chat", side_effect=count):
            with self.assertRaisesRegex(context.ContextBudgetError, "planning headroom"):
                await self.nodes["generate"].LLMGenerate.execute(
                    self.model, prompt="inspect", video=tensor_video(4, 2),
                    model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(),
                                                       sampling="all_frames")},
                    agent_config={"assets_tool": False, "web_tool": False,
                                  "inspect_workflow_tool": True, "tool_mode": "native",
                                  "tool_registration": "dynamic"})
        self.assertTrue(counted_tool_results)
        self.assertEqual(len(self.requests), 1)

    def test_exact_video_validation_honors_larger_management_headroom(self):
        count = {"status": "ok", "authoritative": True, "equivalent": True, "tokens": 1500}
        with self.assertRaisesRegex(context.ContextBudgetError, "600 planning headroom"):
            context.validate_request([], None, {"_video_budget_active": True},
                                     management={"enabled": True, "buffer": "30%"},
                                     native_count=count, provider_capacity=2000)

    async def test_unknown_output_retains_headroom_with_exact_counts(self):
        async def count(_session, _base, _key, payload):
            return {"status": "ok", "authoritative": True, "equivalent": True,
                    "tokens": 100 + len(self.frames(payload)) * 100}

        with patch.object(client, "reliable_context", return_value=1000), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(client, "count_chat", side_effect=count):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, video=tensor_video(9, 3), model_config={"video_config": dict(
                    DEFAULT_SETTINGS.as_dict(), sampling="all_frames", context_overflow="reduce_frames")})
        self.assertEqual(len(self.frames(self.requests[-1])), 7)

    async def test_complete_count_does_not_require_an_authoritative_baseline(self):
        async def count(_session, _base, _key, payload):
            if not self.frames(payload):
                return None
            return {"status": "ok", "authoritative": True, "equivalent": True, "tokens": 200}

        with patch.object(client, "reliable_context", return_value=2000), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(client, "count_chat", side_effect=count):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, video=tensor_video(8, 4), model_config={"video_config": dict(
                    DEFAULT_SETTINGS.as_dict(), sampling="all_frames", context_overflow="error")})
        self.assertEqual(len(self.frames(self.requests[-1])), 8)

    async def test_exact_fitting_reaches_one_frame_below_generic_floor(self):
        sizes = []

        async def count(_session, _base, _key, payload):
            size = len(self.frames(payload))
            sizes.append(size)
            return {"status": "ok", "authoritative": True, "equivalent": True,
                    "tokens": 300 if size == 1 else 500 if size else 100}

        with patch.object(client, "reliable_context", return_value=400), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(client, "count_chat", side_effect=count):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, video=tensor_video(64, 32), model_config={"max_output_tokens": 50,
                    "video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                         context_overflow="reduce_frames")})
        self.assertGreater(len([size for size in sizes if size > 1]), 3)
        self.assertEqual(len(self.frames(self.requests[-1])), 1)

    async def test_exact_fitting_refuses_impossible_policy_minimum(self):
        async def count(_session, _base, _key, payload):
            return {"status": "ok", "authoritative": True, "equivalent": True,
                    "tokens": 2500 if self.frames(payload) else 100}

        for policy in ("reduce_frames", "reduce_resolution", "balanced"):
            with self.subTest(policy=policy), \
                    patch.object(client, "reliable_context", return_value=2000), \
                    patch.object(accounting, "may_count_multimodal", return_value=True), \
                    patch.object(client, "count_chat", side_effect=count):
                self.requests.clear()
                with self.assertRaises(context.ContextBudgetError):
                    await self.nodes["generate"].LLMGenerate.execute(
                        self.model, video=tensor_video(8, 4), model_config={"video_config": dict(
                            DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                            context_overflow=policy)})
                self.assertEqual(self.requests, [])

    async def test_exact_balanced_fitting_ignores_unselected_larger_dimensions(self):
        def clip(count, edge):
            return VideoFromComponents(VideoComponents(
                images=torch.zeros((count, edge, edge, 3)), frame_rate=Fraction(2)))

        source = VideoFromList([clip(1, 100), clip(1, 600), clip(5, 100)])
        seen = []

        async def count(_session, _base, _key, payload):
            frames = self.frames(payload)
            seen.append([(frame.width, frame.height) for frame in frames])
            return {"status": "ok", "authoritative": True, "equivalent": True,
                    "tokens": 100 if len(frames) <= 1 else 2500}

        with patch.object(client, "reliable_context", return_value=2000), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(client, "count_chat", side_effect=count):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, video=source, model_config={"video_config": dict(
                    DEFAULT_SETTINGS.as_dict(), sampling="fixed_fps", sample_fps=1,
                    max_megapixels=0, min_megapixels=.065536, context_overflow="balanced")})
        self.assertTrue(any(len(frames) > 1 and all(width == 100 for width, _ in frames)
                            for frames in seen))
        self.assertEqual([(frame.width, frame.height) for frame in self.frames(self.requests[-1])],
                         [(100, 100)])

    async def test_count_lost_during_search_does_not_enforce_generic_fallback(self):
        calls = 0

        async def count(_session, _base, _key, payload):
            nonlocal calls
            if not self.frames(payload):
                return {"status": "ok", "authoritative": True, "equivalent": True, "tokens": 100}
            calls += 1
            if calls > 1:
                return None
            return {"status": "ok", "authoritative": True, "equivalent": True, "tokens": 2500}

        with patch.object(client, "reliable_context", return_value=500), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(client, "count_chat", side_effect=count):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, video=tensor_video(8, 4), model_config={"video_config": dict(
                    DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                    context_overflow="reduce_frames")})
        self.assertGreater(calls, 1)
        # The first reduction was justified by a real complete-request count;
        # losing that counter must not trigger further heuristic reductions.
        self.assertEqual(len(self.frames(self.requests[-1])), 4)

    async def test_fallback_fitting_candidate_reuses_encoded_frames(self):
        async def count(_session, _base, _key, payload):
            if self.frames(payload):
                return None
            return {"status": "ok", "authoritative": True, "equivalent": True, "tokens": 100}

        with patch.object(client, "reliable_context", return_value=10000), \
                patch.object(accounting, "may_count_multimodal", return_value=True), \
                patch.object(client, "count_chat", side_effect=count), \
                patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, video=tensor_video(4, 2), model_config={"video_config": dict(
                    DEFAULT_SETTINGS.as_dict(), sampling="all_frames", context_overflow="error")})
            self.assertEqual(prepare.call_count, 1)

    async def test_provider_attachment_restriction_and_policy_are_separate(self):
        source = tensor_video(80, 40)
        with patch.object(capabilities, "model_image_limit", return_value=40):
            with self.assertRaisesRegex(ValueError, "provider allowance"):
                await self.nodes["generate"].LLMGenerate.execute(
                    self.model, video=source, model_config={"video_config": dict(
                        DEFAULT_SETTINGS.as_dict(), sampling="all_frames", context_overflow="error")})
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, video=source, model_config={"video_config": dict(
                    DEFAULT_SETTINGS.as_dict(), sampling="all_frames", context_overflow="reduce_frames")})
        self.assertEqual(len(self.frames(self.requests[-1])), 40)

    async def test_agent_300_frames_and_structured_output(self):
        with patch.object(client, "reliable_context", return_value=1_000_000):
            self.mode = "repair"
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="JSON", video=tensor_video(300, 60),
                output_format="json", json_enforcement="local", json_retries=1,
                model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames")},
                agent_config={"assets_tool": False, "web_tool": False,
                              "inspect_workflow_tool": False, "tool_mode": "native"})
        self.assertTrue(all(len(self.frames(body)) == 300 for body in self.requests))


class VideoBudgetTests(unittest.TestCase):
    def test_complete_baseline_reservation_uncertainty_and_cache_occupancy(self):
        payload = {"messages": [{"role": "system", "content": "instructions"},
                                {"role": "user", "content": "prompt and references"}],
                   "tools": [{"name": "tool", "description": "schema"}],
                   "_schema_reserve": '{"type":"object"}'}
        plan = context.video_budget(payload, {"max_context": 10000, "max_output_tokens": 1000},
                                    native_count={"status": "ok", "authoritative": True,
                                                  "equivalent": True, "tokens": 2000,
                                                  "cached_tokens": 1800})
        self.assertEqual(plan["reserved_output"], 1000)
        self.assertEqual(plan["safety_margin"], 1500)
        self.assertEqual(plan["available_tokens"],
                         5500 - context.estimate_tokens(payload["_schema_reserve"]))
        # Cache reuse does not release occupied context.
        self.assertGreaterEqual(plan["existing_tokens"], 2000)

    def test_uncertain_count_and_final_estimated_growth_remain_advisory(self):
        payload = {"messages": [{"role": "user", "content": "x" * 100}]}
        plan = context.video_budget(payload, {"max_context": 10000},
                                    native_count={"status": "ok", "tokens": 1})
        self.assertGreater(plan["existing_tokens"], 1)
        # Neither a large advisory video estimate nor an exhausted advisory
        # baseline may reject before calibrated/native evidence is available.
        context.validate_request([{"role": "user", "content": "x" * 10000}], None,
                                 {"max_context": 100, "_video_budget_active": True})
        self.assertEqual(context.video_budget(payload, {"max_context": 1})["available_tokens"], 0)
        # Ordinary non-video estimation semantics are unchanged.
        context.validate_request(payload["messages"], None, {"max_context": 1})

    def test_final_exact_count_precedes_generic_video_estimate(self):
        messages = [{"role": "user", "content": "x" * 10000}]
        sampling = {"max_context": 100, "_video_budget_active": True, "max_output_tokens": 10}
        exact = {"status": "ok", "authoritative": True, "equivalent": True, "tokens": 50}
        context.validate_request(messages, None, sampling, native_count=exact)
        with self.assertRaises(context.ContextBudgetError):
            context.validate_request(messages, None, sampling, native_count=dict(exact, tokens=91))

    def test_generic_response_format_estimate_cannot_reject_video_request(self):
        messages = [{"role": "user", "content": "short"}]
        sampling = {"max_context": 1000, "_video_budget_active": True}
        context.validate_request(messages, None, sampling)
        context.validate_request(messages, None, sampling,
                                 response_format={"schema": "x" * 4000})

    def test_original_resolution_estimate_has_no_2048_resize_assumption(self):
        self.assertGreater(context.visual_tokens(8000, 4000), context.visual_tokens(2048, 1024))

    def test_provider_request_byte_gate_origin(self):
        with self.assertRaisesRegex(ValueError, "Provider restriction"):
            capabilities.validate_request_size({"messages": ["x" * 100]}, maximum=50)
