"""Sampled-video continuity at the real Generate/local HTTP boundary."""
import copy
import unittest
from unittest.mock import patch

from core import context, continuation, session_transport
from providers import client, capabilities
from services import video
from tests import test_automatic_session_continuity as fixture
from tests import test_video_generation as video_fixture
from tests.test_video_preparation import video_settings, tensor_video


class VideoContinuityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await fixture.AutomaticSessionContinuityTests.asyncSetUp(self)
        capacity = patch.object(client, "reliable_context", return_value=50000)
        capacity.start()
        self.addCleanup(capacity.stop)

    entry = fixture.AutomaticSessionContinuityTests.entry

    async def test_config_fields_monitoring_and_instruction_inheritance(self):
        first = await self.node.execute(self.model, prompt="video", system_prompt="role A",
                                        video=tensor_video(), model_config={"video_config": video_settings()})
        original = copy.deepcopy(self.entry(first))
        fields = {"mode": "sampled_frames", "sampling": "fixed_fps", "sample_fps": 1.0,
                  "target_frames": 2, "max_megapixels": .004096, "start_time": 0.5,
                  "end_time": 1.5, "frame_timestamps": False}
        expected = None
        with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
            for i, (key, value) in enumerate(fields.items()):
                cfg = video_settings(**{key: value})
                output = await self.node.execute(
                    self.model, session=first[2], prompt="follow", model_config={"video_config": cfg},
                    live_stats=bool(i % 2),
                    debug=video_fixture.load_nodes()["debug_config"].LLMDebugConfig.execute(
                        console_logs=bool(i % 3))[0])
                entry = self.entry(output)
                self.assertEqual(entry["messages"][:2], original["messages"])
                self.assertEqual(entry["generate_signature"], original["generate_signature"])
                self.assertEqual(entry["instructions"]["custom"], "role A")
                if expected is None:
                    expected = copy.deepcopy(self.calls[-1])
                self.assertEqual(self.calls[-1], expected)
            self.assertEqual(prepare.call_count, 0)
        self.assertEqual(self.entry(first), original)
        result = await self.node.execute(self.model, session=first[2], prompt="follow",
                                         system_prompt="discarded", system_prompt_input="role B")
        self.assertEqual(self.calls[-1]["messages"][0]["content"], "role B")
        self.assertEqual(self.entry(result)["instructions"]["custom"], "role B")

    async def test_historical_media_capability_and_cache_miss(self):
        first = await self.node.execute(self.model, prompt="video", video=tensor_video(),
                                        model_config={"video_config": video_settings()})
        cached = self.node.execute.__wrapped__.__globals__["preparation"].config
        self.cached = 0
        with patch.object(cached, "cached_models", return_value=[{"id": "fixture", "vision": None}]):
            await self.node.execute(self.model, prompt="follow", session=first[2])
        self.assertEqual(self.statuses[-1], ("miss", "provider_reported_current_request_cache_tokens"))
        count = len(self.calls)
        with patch.object(cached, "cached_models", return_value=[{"id": "fixture", "vision": False}]):
            with self.assertRaisesRegex(ValueError, "image"):
                await self.node.execute(self.model, prompt="follow", session=first[2])
        self.assertEqual(len(self.calls), count)

    async def test_lifecycle_change_with_real_video(self):
        first = await self.node.execute(self.model, prompt="video", video=tensor_video(),
                                        model_config={"video_config": video_settings()})
        key = client._instance_key(self.model["base_url"], "fixture-secret")
        client._native_instances[key]["generation"] = 2
        await self.node.execute(self.model, session=first[2], prompt="follow")
        self.assertEqual(self.statuses[-1], ("invalidated", "provider_lifecycle_changed"))

    async def test_checkpoint_pinned_video_counts_in_actual_projection(self):
        management = {"max_context": 50000, "auto_compaction": True, "buffer": "10%",
                      "keep_recent_tokens": 1000}
        first = await self.node.execute(self.model, prompt="old", video=tensor_video(),
                                        context_management=management,
                                        model_config={"video_config": video_settings()})
        entry, provenance = session_transport.unpack(first[2])
        entry["context_checkpoint"] = {"end": 2, "summary": "old", "pinned": [entry["messages"][0]]}
        pinned = session_transport.pack(entry, provenance)
        with patch.object(capabilities, "model_image_limit", return_value=5), \
             patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
            await self.node.execute(self.model, prompt="new", video=tensor_video(), session=pinned,
                                    context_management=management, model_config={"video_config": video_settings()})
            self.assertEqual(prepare.call_args.kwargs["available_frames"], 1)
        parts = [part for m in self.calls[-1]["messages"] if isinstance(m.get("content"), list)
                 for part in m["content"] if part.get("type") == "image_url"]
        self.assertEqual(len(parts), 5)
        requests = len(self.calls)
        with patch.object(capabilities, "model_image_limit", return_value=4), \
             patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
            with self.assertRaisesRegex(ValueError, "No video frame allowance remains"):
                await self.node.execute(self.model, prompt="blocked", video=tensor_video(), session=pinned,
                                        context_management=management,
                                        model_config={"video_config": video_settings()})
            self.assertEqual(prepare.call_count, 0)
        self.assertEqual(len(self.calls), requests)

    async def test_real_debug_config_does_not_change_video_continuation(self):
        make = fixture.load_nodes()["debug_config"].LLMDebugConfig.execute
        first = await self.node.execute(self.model, prompt="video", video=tensor_video(),
                                        model_config={"video_config": video_settings()})
        options = [(False, None), (True, None),
                   (True, make(console_logs=True, cache_diagnostics=True, live_stats_interval=0.1)[0]),
                   (False, make(console_logs=False, cache_diagnostics=True, live_stats_interval=10)[0])]
        expected = None
        for live, debug in options:
            result = await self.node.execute(self.model, session=first[2], prompt="follow",
                                             live_stats=live, debug=debug)
            observed = (self.calls[-1], self.entry(result)["messages"],
                        self.entry(result)["live_continuation"])
            if expected is None:
                expected = copy.deepcopy(observed)
            self.assertEqual(observed, expected)

    async def test_checkpoint_and_measured_anchor_survive_unused_video_config(self):
        management = {"max_context": 50000, "auto_compaction": True, "buffer": "10%",
                      "keep_recent_tokens": 1000}
        first = await self.node.execute(self.model, prompt="video", system_prompt="role",
                                        video=tensor_video(), context_management=management,
                                        model_config={"video_config": video_settings()})
        entry, provenance = session_transport.unpack(first[2])
        checkpoint = {"end": 2, "summary": "video summary", "pinned": []}
        entry["context_checkpoint"] = checkpoint
        prefix = [{"role": "system", "content": "role"}] + context.checkpoint_view(entry["messages"], checkpoint)
        anchor = context.usage_anchor(prefix, None, context.model_scope(self.model, "default"), 123)
        entry["context_usage_anchor"] = anchor
        source = session_transport.pack(entry, provenance)
        observed = []
        original_estimate = context.estimate_request

        def capture(*args, **kwargs):
            result = original_estimate(*args, **kwargs)
            observed.append((args, kwargs, getattr(result, "provenance", None)))
            return result

        cfg = video_settings(sampling="uniform_count", target_frames=1, frame_timestamps=False)
        with patch.object(context, "estimate_request", side_effect=capture):
            output = await self.node.execute(self.model, session=source, prompt="follow",
                                             context_management=management,
                                             model_config={"video_config": cfg})
        self.assertEqual(self.entry(output)["context_checkpoint"], checkpoint)
        self.assertEqual(self.calls[-1]["messages"][:len(prefix)], prefix)
        self.assertTrue(any(provenance == "provider-measured prefix + estimated suffix"
                            for _, _, provenance in observed))

    async def test_projected_history_vision_policy_direct_and_agent(self):
        management = {"max_context": 50000, "auto_compaction": True, "buffer": "10%",
                      "keep_recent_tokens": 1000}
        agent = {"assets_tool": False, "web_tool": False, "inspect_workflow_tool": False,
                 "tool_mode": "native", "max_iterations": 2}
        cached = self.node.execute.__wrapped__.__globals__["preparation"].config
        for cfg in (None, agent):
            first = await self.node.execute(self.model, prompt="video", video=tensor_video(),
                                            context_management=management, agent_config=cfg,
                                            model_config={"video_config": video_settings()})
            original, provenance = session_transport.unpack(first[2])
            metadata = [{"id": "fixture", "vision": False}]
            with self.subTest(agent=cfg is not None):
                with patch.object(cached, "cached_models", return_value=metadata):
                    before = len(self.calls)
                    count_before = client.count_chat.call_count
                    with self.assertRaisesRegex(ValueError, "(?i)vision|image"):
                        await self.node.execute(self.model, session=first[2], prompt="follow",
                                                context_management=management, agent_config=cfg)
                    self.assertEqual(len(self.calls), before)
                    self.assertEqual(client.count_chat.call_count, count_before)
            with self.subTest(agent=cfg is not None, projected="empty"):
                with patch.object(cached, "cached_models", return_value=metadata):
                    # Match the new configuration's compatibility signature; otherwise
                    # Generate correctly invalidates the checkpoint before projection.
                    signature_source = await self.node.execute(
                        self.model, prompt="text", context_management=management, agent_config=cfg)
                    compatible = self.entry(signature_source)
                    projected = copy.deepcopy(original)
                    for key in ("generate_signature", "agent_representation_signature",
                                "agent_authorization_signature"):
                        if key in compatible:
                            projected[key] = compatible[key]
                    projected["context_checkpoint"] = {
                        "end": len(original["messages"]), "summary": "video was discussed", "pinned": []}
                    checkpointed = session_transport.pack(projected, provenance)
                    count_before = client.count_chat.call_count
                    await self.node.execute(self.model, session=checkpointed, prompt="follow",
                                            context_management=management, agent_config=cfg)
                    parts = [p for m in self.calls[-1]["messages"]
                             if isinstance(m.get("content"), list) for p in m["content"]
                             if p.get("type") == "image_url"]
                    self.assertEqual(parts, [])
                    for call in client.count_chat.call_args_list[count_before:]:
                        payload = call.args[3]
                        counted = [p for m in payload.get("messages", [])
                                   if isinstance(m.get("content"), list) for p in m["content"]
                                   if p.get("type") == "image_url"]
                        self.assertEqual(len(counted), 0, "count preflight exposed checkpointed media")
            with patch.object(cached, "cached_models", return_value=[{"id": "fixture", "vision": None}]):
                await self.node.execute(self.model, session=first[2], prompt="unknown",
                                        context_management=management, agent_config=cfg)
                self.assertTrue(any(p.get("type") == "image_url" for m in self.calls[-1]["messages"]
                                    if isinstance(m.get("content"), list) for p in m["content"]))
            with patch.object(cached, "cached_models", return_value=metadata):
                before = len(self.calls)
                with self.assertRaisesRegex(ValueError, "unsupported settings"):
                    await self.node.execute(self.model, session=first[2], prompt="legacy override",
                                            context_management=management, agent_config=cfg,
                                            model_config={"vision": "enabled"})
                self.assertEqual(len(self.calls), before)


class AgentRecoveryTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = video_fixture.GenerateVideoTests.asyncSetUp
    asyncTearDown = video_fixture.GenerateVideoTests.asyncTearDown
    frames = video_fixture.GenerateVideoTests.frames
    media_urls = video_fixture.GenerateVideoTests.media_urls

    async def test_overflow_then_tool_iteration_preserves_current_video(self):
        node = self.nodes["generate"].LLMGenerate
        cfg = {"assets_tool": False, "web_tool": False, "inspect_workflow_tool": True,
               "tool_mode": "native", "tool_registration": "dynamic"}
        management = {"max_context": 50000, "auto_compaction": True, "buffer": "10%",
                      "keep_recent_tokens": 10}
        first = await node.execute(self.model, prompt="older " * 300, context_management=management,
                                   agent_config=cfg)
        self.requests.clear()

        class Mode:
            def __eq__(mode, name):
                return (name == "overflow" and len(self.requests) == 1) or (
                    name == "agent" and len(self.requests) >= 3)

        self.mode = Mode()
        with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
            result = await node.execute(self.model, prompt="new", video=tensor_video(),
                                        context_management=management, session=first[2], agent_config=cfg,
                                        model_config={"video_config": video_settings()})
            self.assertEqual(prepare.call_count, 1)
        self.assertEqual(len(self.requests), 4)
        self.assertEqual(len(self.frames(self.requests[1])), 0)
        self.assertEqual(self.media_urls(self.requests[0]), self.media_urls(self.requests[2]))
        self.assertEqual(self.media_urls(self.requests[2]), self.media_urls(self.requests[3]))
        self.assertEqual(len(self.frames(self.requests[3])), 4)
        entry, _ = session_transport.unpack(result[2])
        self.assertNotIn("live_continuation", entry)
        self.assertTrue(any(m.get("role") == "tool" for m in self.requests[3]["messages"]))


class StructuralContinuityTests(unittest.TestCase):
    def test_media_and_timestamp_are_structural_and_boundaries_conservative(self):
        message = {"role": "user", "content": [
            {"type": "text", "text": "Video frame at 0 seconds"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}
        assistant = {"role": "assistant", "content": "ok"}
        body = {"model": "fixture", "messages": [message]}
        initial = continuation.Scope(None)
        initial.observe("local", "", body, 1)
        boundary = initial.finish(assistant, direct=True)
        for index in (0, 1):
            altered = copy.deepcopy(message)
            if index == 0:
                altered["content"][0]["text"] = "Video frame at 1 seconds"
            else:
                altered["content"][1]["image_url"]["url"] = "data:image/png;base64,AQ=="
            scope = continuation.Scope(boundary)
            scope.observe("local", "", {"model": "fixture", "messages": [altered, assistant]}, 1)
            self.assertEqual((scope.status, scope.reason), ("invalidated", "structural_prefix_changed"))
        agent = continuation.Scope(boundary, mode="agent")
        agent.observe("local", "", {"model": "fixture", "messages": [message, assistant]}, 1)
        self.assertEqual(agent.reason, "agent_boundary_unverified")
        self.assertIsNone(agent.finish(assistant, direct=False))
        initial.observe("local", "", body, 1)
        self.assertIsNone(initial.finish(assistant, direct=True))
        self.assertEqual(initial.reason, "multiple_request_boundary")

    def test_anchor_uses_exact_media_and_checkpoint_pins(self):
        image = {"role": "user", "content": [{"type": "image_url", "image_url":
                 {"url": "data:image/png;base64,AA=="}}]}
        history = [image, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "new"}]
        view = context.checkpoint_view(history, {"end": 2, "summary": "summary", "pinned": [image]})
        self.assertEqual(view[0], image)
        anchor = context.usage_anchor(view, None, "model", 123)
        self.assertGreaterEqual(context.estimate_request(view, anchor=anchor, model_key="model"), 123)
        changed = copy.deepcopy(view)
        changed[0]["content"][0]["image_url"]["url"] = "data:image/png;base64,AQ=="
        self.assertNotEqual(anchor["digest"], context.usage_anchor(changed, None, "model", 123)["digest"])


if __name__ == "__main__":
    unittest.main()
