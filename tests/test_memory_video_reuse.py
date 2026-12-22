"""Implicit persistent Generate video reuse through the local Chat endpoint."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from aiohttp import web
from aiohttp.test_utils import TestServer
from core import context, memory, session_transport
from services import video
from tests.test_video_preparation import tensor_video, video_settings
from tests import test_video_sessions
from tests.video_session_helpers import image_parts


class MemoryVideoReuseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await test_video_sessions.VideoSessionQualification.asyncSetUp(self)
        self.directory = tempfile.TemporaryDirectory()
        self.directory_patch = patch.object(memory, "session_directory", return_value=Path(self.directory.name))
        self.directory_patch.start()
        self.identifier = memory.new_session()
        self.node_module = self.nodes["generate"]
        self.node.hidden = SimpleNamespace(unique_id="generate",
                                          session_owner="f" * 32,
                                          extra_pnginfo={"workflow": {"id": "video-reuse-test-workflow"}})

    async def asyncTearDown(self):
        self.directory_patch.stop()
        self.directory.cleanup()
        await test_video_sessions.VideoSessionQualification.asyncTearDown(self)

    async def generate(self, source, *, agent=False, identifier=None, session=None,
                       settings=None, management=None):
        return await self.node.execute(
            self.model, prompt="follow", video=source, memory=True,
            sessions=identifier or self.identifier, session=session,
            model_config={"video_config": settings or video_settings()},
            context_management=management,
            agent_config={"assets_tool": False, "web_tool": False,
                          "inspect_workflow_tool": False, "tool_mode": "native"} if agent else None)

    async def test_reuse_source_settings_mutation_sessions_and_explicit_pipeline(self):
        for agent in (False, True):
            with self.subTest(agent=agent):
                self.identifier = memory.new_session()
                source = tensor_video()
                with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
                    first = await self.generate(source, agent=agent)
                    await self.generate(source, agent=agent)
                    self.assertEqual(prepare.call_count, 1)
                    self.assertEqual(len(image_parts(self.requests[-1]["messages"])), 4)
                    self.assertFalse(image_parts([self.requests[-1]["messages"][-1]]))
                    async with memory.conversation("generate", self.identifier) as stored:
                        self.assertEqual(len(image_parts(stored["messages"])), 4)
                    await self.generate(tensor_video(), agent=agent)
                    self.assertEqual(prepare.call_count, 1)
                    last = await self.generate(source, agent=agent, settings=video_settings(sample_fps=1.0))
                    self.assertEqual(prepare.call_count, 2)
                    components = source._VideoFromComponents__components
                    components.images.mul_(0.9)
                    await self.generate(source, agent=agent, settings=video_settings(sample_fps=1.0))
                    self.assertEqual(prepare.call_count, 3)
                    await self.generate(source, agent=agent, identifier=memory.new_session())
                    self.assertEqual(prepare.call_count, 4)
                    self.assertEqual(len(image_parts(self.requests[-1]["messages"])), 4)
                    last = await self.generate(source, agent=agent, settings=video_settings(sample_fps=1.0))
                    self.assertEqual(prepare.call_count, 4)
                    await self.generate(source, agent=agent, session=last[2],
                                        settings=video_settings(sample_fps=1.0))
                    self.assertEqual(prepare.call_count, 4)
                    self.assertFalse(image_parts([self.requests[-1]["messages"][-1]]))
                    await self.node.execute(self.model, prompt="ephemeral", video=source, memory=False,
                                            model_config={"video_config": video_settings()})
                    self.assertEqual(prepare.call_count, 5)
                    self.assertEqual(len(image_parts(self.requests[-1]["messages"])), 4)

    async def test_untracked_storage_mutation_is_not_reused(self):
        source = tensor_video()
        with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
            await self.generate(source)
            source._VideoFromComponents__components.images.data.mul_(0.9)
            await self.generate(source)
            self.assertEqual(prepare.call_count, 2)

    async def test_inference_tensor_without_version_counter(self):
        with torch.inference_mode():
            source = tensor_video()
        with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
            await self.generate(source)
            await self.generate(source)
            self.assertEqual(prepare.call_count, 1)
            with torch.inference_mode():
                source._VideoFromComponents__components.images.mul_(0.9)
            await self.generate(source)
            self.assertEqual(prepare.call_count, 2)

    async def test_compaction_reuses_canonical_video_in_current_turn(self):
        for agent in (False, True):
            with self.subTest(agent=agent):
                self.identifier = memory.new_session()
                source = tensor_video()
                management = {"auto_compaction": True, "max_context": 4000, "keep_recent_tokens": 0}
                with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
                    await self.generate(source, agent=agent, management=management)

                    async def count(compactor, messages, tools=None):
                        return context.TokenCount(5000 if image_parts(messages) else 100, "provider-native")

                    with patch.object(context.Compactor, "count", new=count):
                        result = await self.generate(source, agent=agent, management=management)
                    self.assertEqual(prepare.call_count, 1)
                    self.assertEqual(len(image_parts(self.requests[-1]["messages"])), 4)
                    self.assertEqual(len(image_parts([self.requests[-1]["messages"][-1]])), 4)
                    canonical = session_transport.unpack(result[2])[0]["messages"]
                    self.assertEqual(len(image_parts(canonical)), 8)

    async def test_http_failure_and_forced_compaction_retry(self):
        replies = []
        received = []

        async def complete(request):
            received.append(await request.json())
            mode = replies.pop(0) if replies else "ok"
            if mode == "overflow":
                return web.json_response({"error": {"code": "context_length_exceeded"}}, status=400)
            if mode == "failure":
                return web.json_response({"error": {"message": "fixture failure"}}, status=500)
            return web.Response(text='data: {"choices":[{"delta":{"content":"done"}}]}\n\n'
                                     'data: [DONE]\n\n', content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", complete)
        server = TestServer(app)
        await server.start_server()
        self.model = {"base_url": str(server.make_url("/v1")), "model": "fixture"}
        try:
            for agent in (False, True):
                self.identifier = memory.new_session()
                source = tensor_video()
                management = {"auto_compaction": True}
                with self.subTest(agent=agent), patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
                    replies.append("failure")
                    with self.assertRaises(RuntimeError):
                        await self.generate(source, agent=agent, management=management)
                    await self.generate(source, agent=agent, management=management)
                    self.assertEqual(prepare.call_count, 2)

                    before = len(received)
                    replies.append("overflow")
                    result = await self.generate(source, agent=agent, management=management)
                    self.assertEqual(prepare.call_count, 2)
                    self.assertEqual(len(received), before + 3)
                    self.assertEqual(len(image_parts(received[before]["messages"])), 4)
                    self.assertFalse(image_parts([received[before]["messages"][-1]]))
                    self.assertEqual(len(image_parts(received[-1]["messages"])), 4)
                    self.assertEqual(len(image_parts([received[-1]["messages"][-1]])), 4)
                    self.assertEqual(len(image_parts(session_transport.unpack(result[2])[0]["messages"])), 8)
        finally:
            await server.close()


if __name__ == "__main__":
    unittest.main()
