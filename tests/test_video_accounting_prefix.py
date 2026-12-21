"""Measured-prefix accounting for sampled-video requests."""
import unittest
from unittest.mock import patch

from core import context, stats
from providers import accounting, client
from services.video_config import DEFAULT_SETTINGS
from tests import test_video_generation as fixture
from tests.test_video_preparation import tensor_video


class VideoAccountingPrefixTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixture.GenerateVideoTests.asyncSetUp
    asyncTearDown = fixture.GenerateVideoTests.asyncTearDown
    frames = fixture.GenerateVideoTests.frames

    async def test_generate_uses_exact_prior_prefix_without_changing_it(self):
        first = await self.nodes["generate"].LLMGenerate.execute(
            self.model, prompt="first", video=tensor_video(4, 2),
            model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames")})
        original = self.requests[-1]["messages"]
        anchor = context.usage_anchor(original, None, context.model_scope(self.model, "default"), 100)
        with patch.object(stats.RunStats, "last_anchor", return_value=anchor), \
                patch.object(client, "reliable_context", return_value=3500), \
                patch.object(client, "count_chat", return_value=None), \
                patch.object(accounting, "may_count_multimodal", return_value=False):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="second", session=first[2], video=tensor_video(4, 2),
                model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                                   context_overflow="error")})
        self.assertEqual(self.requests[-1]["messages"][:len(original)], original)
        self.assertEqual(len(self.frames(self.requests[-1])), 8)

    def test_native_count_precedes_compatible_anchor_and_mismatch_falls_back(self):
        prior = [{"role": "user", "content": "old"}]
        messages = prior + [{"role": "assistant", "content": "answer"},
                            {"role": "user", "content": "new"}]
        anchor = context.usage_anchor(prior, None, ["model"], 900)
        payload = {"messages": messages}
        sampling = {"max_context": 5000, "max_output_tokens": 100}
        anchored = context.video_budget(payload, sampling, anchor=anchor, model_key=["model"])
        unmatched = context.video_budget(payload, sampling, anchor=anchor, model_key=["other"])
        native = context.video_budget(payload, sampling, anchor=anchor, model_key=["model"],
                                     native_count={"status": "ok", "authoritative": True,
                                                   "equivalent": True, "tokens": 50})
        self.assertGreater(anchored["existing_tokens"], unmatched["existing_tokens"])
        self.assertEqual(native["existing_tokens"], 50)

    def test_measured_prefix_does_not_authorize_estimated_request_rejection(self):
        prior = [{"role": "user", "content": "cached history"}]
        messages = prior + [{"role": "assistant", "content": "answer"},
                            {"role": "user", "content": "new video"}]
        anchor = context.usage_anchor(prior, None, ["model"], 900)
        estimate = lambda view, tools: context.estimate_request(view, tools, anchor, ["model"])
        sampling = {"max_context": 1000, "_video_budget_active": True}
        self.assertGreater(estimate(messages, None), 850)
        context.validate_request(messages, None, sampling, estimator=estimate)
        context.validate_request(messages, None, sampling, estimator=estimate,
                                 native_count={"status": "ok", "authoritative": True,
                                               "equivalent": True, "tokens": 50})

    async def test_generate_passes_shared_visual_estimator_into_video_fitting(self):
        observed = []
        def estimator(width, height, fallback):
            observed.append((width, height, fallback))
            return 300
        with patch.object(accounting, "visual_estimator", return_value=estimator):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="video", video=tensor_video(4, 2),
                model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames")})
        self.assertTrue(observed)
        self.assertEqual(len(self.frames(self.requests[-1])), 4)
