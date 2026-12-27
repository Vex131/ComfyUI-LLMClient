"""Focused tests for sampled-frame request construction primitives."""

import base64
import json
import unittest
import os
import sys
import io
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
import numpy as np
from PIL import Image
from aiohttp import web
from aiohttp.test_utils import TestServer

from providers import client, capabilities, accounting
from core import session_transport, context, memory
from comfy_api.latest._input_impl.video_types import VideoFromFile
from services import documents, images, video_content
from services.video_config import DEFAULT_SETTINGS
from tests.test_timeouts import load_nodes
from tests.test_video_preparation import tensor_video
from tests.video_fixtures import video_bytes


class VideoContentTests(unittest.TestCase):
    def test_allowances_include_references_history_and_serialized_request(self):
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
        history = [{"role": "user", "content": [image, image]}]
        request = {"messages": history, "text": 'é"\\'}
        settings = {"video_config": DEFAULT_SETTINGS.as_dict()}
        _, frames, remaining = video_content.allowances(settings, 1, history, request, 6)
        self.assertEqual(frames, 3)
        self.assertGreater(remaining, 0)
        with self.assertRaisesRegex(ValueError, "provider per-request image limit"):
            video_content.allowances(settings, 1, history, request, 3)
        self.assertIsNone(video_content.allowances({}, 300, [], {})[1])
        with patch.object(video_content, "available_memory", return_value=600):
            with self.assertRaisesRegex(ValueError, "byte allowance"):
                video_content.allowances(settings, 1, history, request)

    def test_content_preserves_order_labels_and_base64_stats(self):
        frame = SimpleNamespace(timestamp=1.25, png_bytes=b"png",
                                original_dimensions=(8, 6), transmitted_dimensions=(4, 3),
                                base64_bytes=4)
        prepared = SimpleNamespace(segment_start=1, segment_end=2, frame_count=1,
                                   sampling="fixed_fps", requested_fps=2, effective_fps=1,
                                   budget_reduced=True, frame_timestamps=True, frames=(frame,))
        reference = {"type": "image_url", "image_url": {"url": "reference"}}
        parts, metadata = video_content.content("describe", [reference], prepared)
        self.assertEqual(parts[0]["text"], "describe")
        self.assertEqual(parts[1]["text"], "Reference images:")
        self.assertIs(parts[2], reference)
        self.assertIn("budget reduced: yes", parts[3]["text"])
        self.assertEqual(parts[4]["text"], "Video frame at 1.25 seconds")
        self.assertIn("not continuous observation", parts[3]["text"])
        self.assertEqual(base64.b64decode(parts[5]["image_url"]["url"].split(",")[1]), b"png")
        self.assertEqual(metadata, [{"original": [8, 6], "transmitted": [4, 3], "encoded_bytes": 4,
                                     "media_kind": "video_frame",
                                      "video_summary": {"sampling": "fixed_fps", "effective_fps": 1,
                                                        "budget_reduced": True, "frame_count": 1,
                                                        "requested_fps": 2, "coverage_start": 1.25,
                                                        "coverage_end": 1.25}}])
        prepared.frame_timestamps = False
        self.assertEqual(len(video_content.content("", [], prepared)[0]), 3)

    def test_nearby_frame_timestamps_remain_distinct(self):
        frames = tuple(SimpleNamespace(timestamp=t, png_bytes=b"x", original_dimensions=(1, 1),
                                       transmitted_dimensions=(1, 1), base64_bytes=4)
                       for t in (0.0000001, 0.0000002))
        prepared = SimpleNamespace(segment_start=0, segment_end=1, frame_count=2,
                                   sampling="fixed_fps", requested_fps=2, effective_fps=2,
                                   budget_reduced=False, frame_timestamps=True, frames=frames)
        parts, _ = video_content.content("", [], prepared)
        labels = [part["text"] for part in parts if part.get("text", "").startswith("Video frame")]
        self.assertEqual(len(set(labels)), 2)

    def test_native_mode_rejected_before_source_inspection(self):
        settings = {"video_config": dict(DEFAULT_SETTINGS.as_dict(), mode="native")}
        with self.assertRaisesRegex(ValueError, "sampled_frames"):
            video_content.allowances(settings, 0, [], {})

    def test_actual_preparation_reports_selection_metadata(self):
        settings = {"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="fixed_fps",
                                         sample_fps=4, remove_duplicates=False)}
        parts, metadata = video_content.prepare(tensor_video(count=2, rate=1), settings,
                                                 "describe", [], [], {})
        self.assertEqual(len(metadata), 2)
        summary = metadata[0]["video_summary"]
        self.assertEqual(summary["sampling"], "fixed_fps")
        self.assertEqual(summary["effective_fps"], 1)
        encoded = [part["image_url"]["url"].split(",")[1] for part in parts
                   if part.get("type") == "image_url"]
        self.assertEqual([item["encoded_bytes"] for item in metadata], list(map(len, encoded)))

    def test_attach_video_replaces_previous_frame_statistics(self):
        preparation = load_nodes()["preparation"]
        reference = {"original": [4, 4], "transmitted": [4, 4], "encoded_bytes": 4}
        prepared = SimpleNamespace(content="prompt", sampling={},
                                   stats=SimpleNamespace(images=[reference]))
        frame = {"original": [8, 8], "transmitted": [8, 8], "encoded_bytes": 12,
                 "media_kind": "video_frame"}
        with patch.object(video_content, "prepare", return_value=("prompt", [frame])), \
             patch.object(capabilities, "model_image_limit", return_value=None):
            for _ in range(2):
                preparation.attach_video(prepared, object(), "prompt", [], {},
                                         {"base_url": "http://localhost", "model": "test"})
        self.assertEqual(prepared.stats.images, [reference, frame])


class GenerateVideoTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from tests.file_fixture import document_path
        self.document_path = document_path(self)
        self.requests = []
        self.mode = "normal"
        async def generate(request):
            body = await request.json()
            self.requests.append(body)
            summary = "Summarize the earlier" in json.dumps(body)
            if self.mode == "overflow" and len(self.requests) == 1:
                return web.Response(status=400, text="context length exceeded")
            if self.mode == "compat" and len(self.requests) == 1:
                return web.Response(status=400, text="unsupported stream_options")
            seen = any(m.get("role") == "tool" or str(m.get("content", "")).startswith("TOOL_RESULT(")
                       for m in body["messages"])
            if self.mode in ("agent", "agent_repair", "agent_finalization") and not seen:
                name = "execute_tool"
                args = {"name": "inspect_workflow", "arguments": {}}
                if body.get("tools"):
                    delta = {"tool_calls": [{"index": 0, "id": "call", "type": "function",
                                             "function": {"name": name, "arguments": json.dumps(args)}}]}
                else:
                    delta = {"content": json.dumps({"tool": name, "args": args})}
            elif ((self.mode == "repair" and len(self.requests) == 1) or
                  (self.mode == "agent_repair" and len(self.requests) == 2)):
                delta = {"content": "invalid"}
            elif self.mode == "agent_finalization" and len(self.requests) == 2:
                delta = {"content": '{"ok":true}' if body.get("tools") else '{"final":{"ok":true}}'}
            elif self.mode in ("agent_repair", "agent_finalization"):
                delta = {"content": '{"ok":true}'}
            else:
                delta = {"content": "summary" if summary else '{"ok":true}' if self.mode == "repair" else
                         ('{"final":"done"}' if self.mode == "agent" and not body.get("tools") else "done")}
            return web.Response(text="data: " + json.dumps({"choices": [{"delta": delta}]}) +
                                '\n\ndata: [DONE]\n\n', content_type="text/event-stream")
        app = web.Application()
        app.router.add_post("/v1/chat/completions", generate)
        self.server = TestServer(app)
        await self.server.start_server()
        self.model = {"base_url": str(self.server.make_url("/v1")), "model": "fixture"}
        self.nodes = load_nodes()
        self.key_patch = patch.object(client, "resolve_key", return_value="")
        self.key_patch.start()
        self.capacity_patch = patch.object(client, "reliable_context", return_value=50000)
        self.capacity_patch.start()

    async def asyncTearDown(self):
        self.key_patch.stop()
        self.capacity_patch.stop()
        await self.server.close()

    def frames(self, body):
        parts = [part for message in body["messages"]
                 if isinstance(message.get("content"), list) for part in message["content"]
                 if part.get("type") == "image_url"]
        return [Image.open(io.BytesIO(base64.b64decode(part["image_url"]["url"].split(",")[1])))
                for part in parts]

    def media_urls(self, body):
        return [part["image_url"]["url"] for message in body["messages"]
                if isinstance(message.get("content"), list) for part in message["content"]
                 if part.get("type") == "image_url"]

    async def test_config_node_megapixels_reaches_direct_and_agent_http(self):
        import torch
        from fractions import Fraction
        from comfy_api.latest._input_impl.video_types import VideoFromComponents
        from comfy_api.latest._util import VideoComponents
        source = VideoFromComponents(VideoComponents(
            images=torch.zeros((1, 600, 1440, 3)), frame_rate=Fraction(1)))
        config = self.nodes["video_config"].LLMVideoConfig.execute(
            sampling="all_frames", max_megapixels=.5)[0]
        model_config = self.nodes["config"].LLMModelConfig.execute(video_config=config)[0]
        for agent in (None, {"assets_tool": False, "web_tool": False}):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="video", video=source, model_config=model_config,
                agent_config=agent, live_stats=False)
            self.assertEqual([image.size for image in self.frames(self.requests[-1])], [(1095, 456)])

    async def test_calibration_probe_and_saved_gate_use_transmitted_shape(self):
        import torch
        from fractions import Fraction
        from comfy_api.latest._input_impl.video_types import VideoFromComponents
        from comfy_api.latest._util import VideoComponents
        source = VideoFromComponents(VideoComponents(
            images=torch.zeros((1, 600, 1440, 3)), frame_rate=Fraction(1)))
        config = {"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                       max_megapixels=.5, calibrate_frame_tokens=True)}
        probe = AsyncMock(return_value={"reason": "calibrated_unknown_revision", "probe_requests": 6})
        with patch.object(accounting, "_official_visual_contract", return_value=True), \
                patch.object(accounting, "may_count_multimodal", return_value=False), \
                patch.object(accounting, "production_saved", return_value=None), \
                patch.object(accounting, "calibrate_frame", probe):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="video", video=source, model_config=config)
        self.assertEqual(probe.await_args.args[5:7], (1095, 456))
        url = probe.await_args.args[4][0]["image_url"]["url"]
        self.assertEqual(Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).size, (1095, 456))
        self.assertEqual(self.frames(self.requests[-1])[0].size, (1095, 456))
        probe.reset_mock()
        with patch.object(accounting, "_official_visual_contract", return_value=True), \
                patch.object(accounting, "may_count_multimodal", return_value=False), \
                patch.object(accounting, "production_saved",
                             side_effect=lambda base, model, w, h, *args: 700 if (w, h) == (1095, 456) else None), \
                patch.object(accounting, "calibrate_frame", probe):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="video", video=source, model_config=config)
        probe.assert_not_awaited()
        self.assertEqual(self.frames(self.requests[-1])[0].size, (1095, 456))

    async def test_final_video_stats_remove_estimates_and_duplicate_frame_details(self):
        with patch.object(accounting, "may_count_multimodal", return_value=False):
            result = await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="video", video=tensor_video(362, 24),
                model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(), sampling="all_frames",
                                                   calibrate_frame_tokens=True)})
        video_stats = result[3].split("Video Frames:", 1)[1]
        self.assertEqual(len(self.frames(self.requests[-1])), 362)
        self.assertIn("Sampling:      All Frames, 24 frames/s", video_stats)
        self.assertIn("Calibration:   unverified", video_stats)
        self.assertEqual(video_stats.count("362"), 1)
        for removed in ("Visual tokens:", "Video budget:", "Source density:", "0 probe",
                        "unverified visual", "analyzed", "selected", "submitted", "(estimated)"):
            self.assertNotIn(removed, video_stats)

    async def test_direct_real_frames_references_and_inherited_session(self):
        from services import video
        source = tensor_video()
        reference = np.full((1, 8, 12, 3), 0.5, dtype=np.float32)
        with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare, \
             patch.object(images, "encode_batch", wraps=images.encode_batch) as encode:
            result = await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="describe", image=reference, video=source)
            self.assertEqual(prepare.call_count, 1)
            self.assertEqual(encode.call_count, 1)
            self.assertIsNone(prepare.call_args.kwargs["available_frames"])
            self.assertGreater(prepare.call_args.kwargs["available_tokens"], 0)
        frames = self.frames(self.requests[0])
        self.assertEqual(len(frames), 5)
        self.assertEqual([frame.getpixel((0, 0))[0] for frame in frames], [127, 0, 85, 170, 255])
        self.assertIn("Reference images:", json.dumps(self.requests[0]))
        self.assertIn("Images:        1", result[3])
        self.assertIn("Video Frames:  4", result[3])
        content = self.requests[0]["messages"][-1]["content"]
        for part in content:
            if part.get("type") == "image_url":
                self.assertLess(context.estimate_tokens(part), 2000)
        followup = await self.nodes["generate"].LLMGenerate.execute(self.model, prompt="follow up", session=result[2])
        self.assertNotIn("Video Frames:", followup[3])
        self.assertNotIn("Images:", followup[3])
        self.assertEqual([frame.getpixel((0, 0))[0] for frame in self.frames(self.requests[-1])],
                          [127, 0, 85, 170, 255])

    async def test_structured_repair_reuses_frames(self):
        from services import video
        self.mode = "repair"
        with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="json", video=tensor_video(), output_format="json",
                json_enforcement="local", json_retries=1)
            self.assertEqual(prepare.call_count, 1)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual([f.getpixel((0, 0)) for f in self.frames(self.requests[0])],
                         [f.getpixel((0, 0)) for f in self.frames(self.requests[1])])

    async def test_native_and_json_agent_reuse_frames(self):
        from services import video
        self.mode = "agent"
        for mode in ("native", "json"):
            self.requests.clear()
            with self.subTest(mode=mode), patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
                await self.nodes["generate"].LLMGenerate.execute(
                    self.model, prompt="inspect", video=tensor_video(),
                    agent_config={"assets_tool": False, "web_tool": False,
                                  "inspect_workflow_tool": True, "tool_mode": mode,
                                  "tool_registration": "dynamic"})
                self.assertEqual(prepare.call_count, 1)
                self.assertEqual(len(self.requests), 2)
                self.assertEqual([f.getpixel((0, 0)) for f in self.frames(self.requests[0])],
                                 [f.getpixel((0, 0)) for f in self.frames(self.requests[1])])

    async def test_file_frame_pixels_and_predecode_rejections(self):
        from services import video
        node = self.nodes["generate"].LLMGenerate
        await node.execute(self.model, prompt="file", video=VideoFromFile(io.BytesIO(video_bytes())))
        self.assertEqual([p.getpixel((0, 0))[0] for p in self.frames(self.requests[-1])], [0, 50, 100, 150])
        source = object()
        with patch.object(video, "_inspect", side_effect=AssertionError("inspected")), \
             patch.object(capabilities, "model_image_limit", return_value=1):
            with self.assertRaisesRegex(ValueError, "frame allowance"):
                await node.execute(self.model, prompt="x", video=source,
                                   image=np.zeros((1, 8, 12, 3), np.float32))
            with self.assertRaisesRegex(ValueError, "Native video"):
                await node.execute(self.model, video=source,
                                   model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(), mode="native")})
            with self.assertRaisesRegex(ValueError, "unsupported settings"):
                await node.execute(self.model, video=source, model_config={"vision": "disable"})
        cached = self.nodes["preparation"].config
        with patch.object(cached, "cached_models", return_value=[{"id": "fixture", "vision": False}]), \
             patch.object(video, "_inspect", side_effect=AssertionError("inspected")):
            with self.assertRaisesRegex(ValueError, "does not support image"):
                await node.execute(self.model, video=source)
        with patch.object(video_content, "available_memory", return_value=396000), \
             patch.object(video, "_inspect", side_effect=AssertionError("inspected")):
            with self.assertRaisesRegex(ValueError, "byte allowance"):
                await node.execute(self.model, prompt="x" * 2000, video=source)
        # Unused native configuration must not inspect a source or fail.
        await node.execute(self.model, prompt="text",
                           model_config={"video_config": dict(DEFAULT_SETTINGS.as_dict(), mode="native")})

    async def test_history_budget_and_checkpoint_projection(self):
        from services import video
        node = self.nodes["generate"].LLMGenerate
        management = {"max_context": 50000, "auto_compaction": True, "buffer": "10%",
                      "keep_recent_tokens": 1000}
        first = await node.execute(self.model, prompt="first", video=tensor_video(),
                                   context_management=management)
        with patch.object(capabilities, "model_image_limit", return_value=5), \
             patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
            await node.execute(self.model, prompt="second", video=tensor_video(),
                               context_management=management, session=first[2])
            self.assertEqual(prepare.call_args.kwargs["available_frames"], 1)
            self.assertEqual(len(self.frames(self.requests[-1])), 5)
        entry, provenance = session_transport.unpack(first[2])
        entry["context_checkpoint"] = {"end": 2, "summary": "earlier conversation", "pinned": []}
        checkpointed = session_transport.pack(entry, provenance)
        with patch.object(capabilities, "model_image_limit", return_value=4), \
             patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
            await node.execute(self.model, prompt="second", video=tensor_video(),
                               context_management=management, session=checkpointed)
            self.assertEqual(prepare.call_args.kwargs["available_frames"], 4)
            self.assertEqual(len(self.frames(self.requests[-1])), 4)

    async def test_cancellation_during_preparation(self):
        node = self.nodes["generate"].LLMGenerate
        callback = self.nodes["preparation"].comfy.model_management
        with patch.object(callback, "throw_exception_if_processing_interrupted",
                          side_effect=RuntimeError("cancelled")):
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                await node.execute(self.model, video=tensor_video())
        self.assertEqual(self.requests, [])

    async def test_compatibility_retry_reuses_actual_preparation(self):
        from services import video
        self.mode = "compat"
        with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="retry", video=tensor_video())
            self.assertEqual(prepare.call_count, 1)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual([f.getpixel((0, 0)) for f in self.frames(self.requests[0])],
                         [f.getpixel((0, 0)) for f in self.frames(self.requests[1])])

    async def test_overflow_compaction_reuses_current_frames(self):
        from services import video
        node = self.nodes["generate"].LLMGenerate
        management = {"max_context": 50000, "auto_compaction": True, "buffer": "10%",
                      "keep_recent_tokens": 10}
        first = await node.execute(self.model, prompt="older " * 300, context_management=management)
        self.requests.clear()
        self.mode = "overflow"
        with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
            await node.execute(self.model, prompt="new", video=tensor_video(),
                               context_management=management, session=first[2])
            self.assertEqual(prepare.call_count, 1)
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(len(self.frames(self.requests[1])), 0)
        self.assertEqual([f.getpixel((0, 0)) for f in self.frames(self.requests[0])],
                         [f.getpixel((0, 0)) for f in self.frames(self.requests[-1])])

    async def test_fixed_fps_limit_and_known_content_byte_budget(self):
        from services import video
        node = self.nodes["generate"].LLMGenerate
        settings = {"video_config": dict(
            DEFAULT_SETTINGS.as_dict(), sampling="fixed_fps", context_overflow="error")}
        with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare, \
                patch.object(capabilities, "model_image_limit", return_value=2):
            with self.assertRaisesRegex(ValueError, "restriction|allowance"):
                await node.execute(self.model, prompt="x", video=tensor_video(), model_config=settings,
                                   image=np.zeros((1, 8, 12, 3), np.float32))
            self.assertEqual(prepare.call_args.kwargs["available_frames"], 1)
        with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
            await node.execute(self.model, prompt='é"\\' * 1000, video=tensor_video())
            self.assertGreater(prepare.call_args.kwargs["available_bytes"], 0)

    async def test_persistent_session_keeps_actual_frames(self):
        node = self.nodes["generate"].LLMGenerate
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(memory, "session_directory", return_value=Path(directory)):
            first = await node.execute(self.model, prompt="save", video=tensor_video(), memory=True)
            await node.execute(self.model, prompt="later", memory=True, session=first[2])
            self.assertEqual([frame.getpixel((0, 0))[0] for frame in self.frames(self.requests[-1])],
                              [0, 85, 170, 255])

    async def test_agent_structured_repair_and_native_finalization_keep_media(self):
        from services import video
        node = self.nodes["generate"].LLMGenerate
        for mode, enforcement in (("agent_repair", "local"), ("agent_finalization", "native")):
            for protocol in ("native", "json"):
                self.requests.clear()
                self.mode = mode
                with self.subTest(mode=mode, protocol=protocol), \
                     patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
                    result = await node.execute(
                        self.model, prompt="structured", video=tensor_video(),
                        output_format="json", json_enforcement=enforcement, json_retries=1,
                        agent_config={"assets_tool": False, "web_tool": False,
                                      "inspect_workflow_tool": True, "tool_mode": protocol,
                                      "tool_registration": "dynamic"})
                    self.assertEqual(json.loads(result[0]), {"ok": True})
                    self.assertEqual(prepare.call_count, 1)
                    self.assertEqual(len(self.requests), 3)
                    media = [self.frames(body) for body in self.requests]
                    self.assertTrue(all([f.getpixel((0, 0))[0] for f in frames] == [0, 85, 170, 255]
                                        for frames in media))
                    self.assertEqual(self.media_urls(self.requests[0]), self.media_urls(self.requests[1]))
                    self.assertEqual(self.media_urls(self.requests[0]), self.media_urls(self.requests[2]))
                    self.assertTrue(all(body["messages"] for body in self.requests))

    async def test_agent_overflow_retains_media_after_recovery(self):
        from services import video
        node = self.nodes["generate"].LLMGenerate
        management = {"max_context": 50000, "auto_compaction": True, "buffer": "10%",
                      "keep_recent_tokens": 10}
        cfg = {"assets_tool": False, "web_tool": False, "inspect_workflow_tool": True,
               "tool_mode": "native", "tool_registration": "dynamic"}
        first = await node.execute(self.model, prompt="older " * 300, context_management=management,
                                   agent_config=cfg)
        self.requests.clear()
        self.mode = "overflow"
        with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
            await node.execute(self.model, prompt="new", video=tensor_video(),
                               context_management=management, session=first[2], agent_config=cfg)
            self.assertEqual(prepare.call_count, 1)
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(len(self.frames(self.requests[1])), 0)
        for body in (self.requests[0], self.requests[2]):
            self.assertEqual([f.getpixel((0, 0))[0] for f in self.frames(body)], [0, 85, 170, 255])
        self.assertEqual(self.media_urls(self.requests[0]), self.media_urls(self.requests[2]))

    async def test_multiple_references_document_and_system(self):
        node = self.nodes["generate"].LLMGenerate
        refs = np.stack([np.full((8, 12, 3), value, np.float32) for value in (0.2, 0.8)])
        with patch.object(documents, "extract_documents",
                          return_value=[("evidence.txt", [("", "DOCUMENT EVIDENCE")])]):
            await node.execute(self.model, prompt="compare", system_prompt="CUSTOM SYSTEM",
                               image=refs, video=tensor_video(), files={"file_path": self.document_path})
        body = self.requests[-1]
        self.assertEqual(body["messages"][0]["content"], "CUSTOM SYSTEM")
        self.assertIn("DOCUMENT EVIDENCE", json.dumps(body))
        parts = body["messages"][-1]["content"]
        labels = [part["text"] for part in parts if part["type"] == "text" and
                  " metadata (" not in part["text"]]
        self.assertEqual(labels[:4], ["compare", "Reference images:", "Image 1", "Image 2"])
        self.assertEqual([f.getpixel((0, 0))[0] for f in self.frames(body)], [51, 204, 0, 85, 170, 255])

    async def test_timestamp_disabled_content_is_deterministic(self):
        node = self.nodes["generate"].LLMGenerate
        settings = {"video_config": dict(DEFAULT_SETTINGS.as_dict(), frame_timestamps=False)}
        for _ in range(2):
            await node.execute(self.model, prompt="describe", video=tensor_video(), model_config=settings)
        left, right = (body["messages"][-1]["content"] for body in self.requests)
        self.assertEqual(left, right)
        self.assertFalse(any(part.get("text", "").startswith("Video frame at") for part in left))

    async def test_oversized_video_session_does_not_change_persistent_file(self):
        node = self.nodes["generate"].LLMGenerate
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(memory, "session_directory", return_value=Path(directory)):
            identifier = memory.new_session()
            await node.execute(self.model, prompt="existing", memory=True, sessions=identifier)
            path = memory._session_path("generate", identifier)
            before = path.read_bytes()
            with patch("core.session_media.media_resources.available_memory", return_value=1):
                with self.assertRaisesRegex(ValueError, "resource exhaustion"):
                    await node.execute(self.model, prompt="video", video=tensor_video(),
                                       memory=True, sessions=identifier)
            self.assertEqual(path.read_bytes(), before)

    async def test_count_original_and_transformed_byte_gates_before_post(self):
        session = MagicMock()
        base = "http://localhost/v1"
        key = client._instance_key(base, "")
        instance = {"profile": "strata", "expires": time.monotonic() + 60,
                    "generation": "video-count-test"}
        payload = {"model": "fixture", "messages": [{"role": "user", "content": "small"}]}
        with patch.dict(client._native_instances, {key: instance}), \
             patch.object(client, "MAX_REQUEST_BYTES", 200):
            with self.assertRaisesRegex(ValueError, "serialized request size"):
                await client.count_chat(session, base, "", dict(payload, extra="x" * 300))
            session.post.assert_not_called()
            with patch.object(accounting, "_strata_count_body",
                              return_value={"messages": [{"role": "user", "content": "x" * 300}]}):
                with self.assertRaisesRegex(ValueError, "serialized request size"):
                    await client.count_chat(session, base, "", payload)
            session.post.assert_not_called()
        # Exercise the actual vLLM adapter expansion too: its generated
        # template fields make the transformed request larger than its input.
        expanded = dict(payload, reasoning_effort="medium")
        with patch.dict(client._native_instances, {key: dict(instance, profile="vllm")}), \
             patch.object(client, "MAX_REQUEST_BYTES", len(json.dumps(expanded).encode("utf-8"))):
            with self.assertRaisesRegex(ValueError, "serialized request size"):
                await client.count_chat(session, base, "", expanded)
            session.post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
