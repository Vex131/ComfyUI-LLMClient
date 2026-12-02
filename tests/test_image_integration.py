"""Captured HTTP multimodal requests, independent of a live inference model."""

import asyncio
import base64
import copy
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
import numpy as np
from PIL import Image

from core import memory
from providers import client
from services import documents, images
from tests.test_timeouts import load_nodes


class ImageIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []
        self.tools = False
        self.overflow = False
        self.overflowed = False
        self.reject_images = False
        async def generate(request):
            body = await request.json()
            self.requests.append(body)
            if self.reject_images:
                return web.Response(status=400, text="multiple images are not supported")
            summary = "Summarize the earlier" in json.dumps(body)
            if self.overflow and not self.overflowed and not summary:
                self.overflowed = True
                return web.Response(status=400, text="context length exceeded")
            result_seen = any(m.get("role") == "tool" or str(m.get("content", "")).startswith("TOOL_RESULT(")
                              for m in body["messages"])
            if self.tools and not result_seen and not summary:
                name = "execute_tool" if any(t["function"]["name"] == "execute_tool"
                                             for t in body.get("tools", [])) else "inspect_workflow"
                arguments = {"name": "inspect_workflow", "arguments": {}} if name == "execute_tool" else {}
                if body.get("tools"):
                    delta = {"tool_calls": [{"index": 0, "id": "image-tool", "type": "function",
                                             "function": {"name": name, "arguments": json.dumps(arguments)}}]}
                else:
                    delta = {"content": json.dumps({"tool": name, "args": arguments})}
            else:
                delta = {"content": "summary" if summary else "done" if body.get("tools") or not self.tools
                         else '{"final":"done"}'}
            return web.Response(text="data: " + json.dumps({"choices": [{"delta": delta}]}) +
                                '\n\ndata: {"usage":{"prompt_tokens":2000,"completion_tokens":10}}\n\ndata: [DONE]\n\n',
                                content_type="text/event-stream")
        app = web.Application()
        app.router.add_post("/v1/chat/completions", generate)
        self.server = TestServer(app)
        await self.server.start_server()
        self.model = {"base_url": str(self.server.make_url("/v1")), "model": "vision-fixture"}
        self.batch = np.stack([np.full((20, 40, 3), x, np.float32) for x in (0, 0.5, 1)])
        self.nodes = load_nodes()
        self.keys = patch.object(client, "resolve_key", return_value="")
        self.keys.start()

    async def asyncTearDown(self):
        self.keys.stop()
        await self.server.close()

    def verify(self, body, batches=1):
        content = [part for m in body["messages"] if isinstance(m.get("content"), list)
                   for part in m["content"]]
        attached = [part for part in content if part["type"] == "image_url"]
        self.assertEqual(len(attached), 3 * batches)
        self.assertEqual([part["text"] for part in content if part["type"] == "text"],
                         ["COMPARE", "Image 1", "Image 2", "Image 3"] * batches)
        for i, part in enumerate(attached):
            picture = Image.open(io.BytesIO(base64.b64decode(part["image_url"]["url"].split(",")[1])))
            self.assertEqual(picture.size, (10, 5))
            self.assertEqual(picture.getpixel((0, 0))[0], (0, 127, 255)[i % 3])
        self.assertNotIn("base64", str(body["messages"][0]) if body["messages"][0]["role"] == "system" else "")

    async def test_generate_default_reasoning_and_original_dimensions_for_large_batch(self):
        batch = np.zeros((9, 20, 40, 3), np.float32)
        node = self.nodes["generate"].LLMGenerate
        await node.execute(self.model, prompt="compare", image=batch, image_labels=False)
        body = self.requests[-1]
        self.assertNotIn("reasoning_effort", body)
        parts = body["messages"][-1]["content"]
        self.assertEqual([p["text"] for p in parts if p["type"] == "text"], ["compare"])
        attached = [p for p in parts if p["type"] == "image_url"]
        self.assertEqual(len(attached), 9)
        for item in attached:
            picture = Image.open(io.BytesIO(base64.b64decode(item["image_url"]["url"].split(",")[1])))
            self.assertEqual(picture.size, (40, 20))
        await node.execute(self.model, prompt="compare", image=self.batch, reasoning_effort="high")
        self.assertEqual(self.requests[-1]["reasoning_effort"], "high")
        self.assertIn("Image 1", json.dumps(self.requests[-1]))

    async def test_chat_three_images_files_memory_reopen(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(memory, "session_directory", return_value=Path(directory)), \
                patch.object(documents, "extract_documents", return_value=[("synthetic.txt", [("", "FILE_EVIDENCE")])]):
            identifier = memory.new_session()
            for _ in range(2):
                await self.nodes["chat"].LLMChat.execute(
                    self.model, "system", "COMPARE", image=self.batch, vision="enabled",
                    model_config={"image_max_size": 10}, memory=True, sessions=identifier,
                    files={"file_path": "synthetic.txt"})
            self.verify(self.requests[0])
            self.verify(self.requests[1], 2)
            self.assertIn("FILE_EVIDENCE", json.dumps(self.requests[1]))
            saved = json.loads(memory._session_path("chat", identifier).read_text())
            self.assertNotIn("FILE_EVIDENCE", json.dumps(saved))
            self.assertEqual(sum(len([p for p in m["content"] if p["type"] == "image_url"])
                                 for m in saved["messages"] if isinstance(m.get("content"), list)), 6)

    async def test_agent_images_survive_tool_all_nine_protocol_registration_pairs(self):
        self.tools = True
        for strategy in ("dynamic", "static", "discovery"):
            for mode in ("native", "json", "auto"):
                with self.subTest(strategy=strategy, mode=mode):
                    self.requests.clear()
                    await self.nodes["agent"].LLMAgent.execute(
                        self.model, "COMPARE", image=self.batch, vision="enabled",
                        model_config={"image_max_size": 10},
                        agent_config={"assets_tool": False, "web_tool": False, "inspect_workflow_tool": True,
                                      "tool_registration": strategy, "tool_mode": mode})
                    self.assertEqual(len(self.requests), 2)
                    for body in self.requests:
                        self.verify(body)
                    self.assertIn("tool", json.dumps(self.requests[1]))

    async def test_provider_image_rejection_never_retries_with_fewer_images(self):
        self.reject_images = True
        with self.assertRaisesRegex(RuntimeError, "images"):
            await self.nodes["chat"].LLMChat.execute(
                self.model, "", "COMPARE", image=self.batch, vision="enabled",
                model_config={"image_max_size": 10})
        self.assertEqual(len(self.requests), 1)
        self.verify(self.requests[0])

    async def test_forced_compaction_preserves_current_three_images_and_documents(self):
        self.overflow = True
        entry = {"messages": [{"role": "user", "content": "historical " * 100},
                              {"role": "assistant", "content": "historical answer " * 100}]}
        with patch.object(documents, "extract_documents", return_value=[("x", [("", "FILE_EVIDENCE")])]):
            await self.nodes["chat"].LLMChat._execute(
                self.model, "system", "COMPARE", self.batch, {"image_max_size": 10},
                "enabled", "medium", -1, entry,
                {"enabled": True, "keep_recent_tokens": 10}, files={"file_path": "x"})
        self.assertEqual(len(self.requests), 3)
        for body in (self.requests[0], self.requests[-1]):
            self.verify(body)
            self.assertIn("FILE_EVIDENCE", json.dumps(body))
        self.assertNotIn("base64", json.dumps(self.requests[1]))

    async def test_storage_limit_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(memory, "session_directory", return_value=Path(directory)):
            identifier = memory.new_session()
            async with memory.conversation("chat", identifier) as entry:
                entry["messages"].append({"role": "user", "content": "old"})
            path = memory._session_path("chat", identifier)
            before = path.read_bytes()
            with patch.object(memory, "MAX_SESSION_BYTES", len(before) + 1):
                with self.assertRaisesRegex(ValueError, "storage safety"):
                    async with memory.conversation("chat", identifier) as entry:
                        entry["messages"].append({"role": "user", "content": "new" * 100})
            self.assertEqual(path.read_bytes(), before)

    async def test_native_counter_receives_all_transmitted_images_or_unavailable(self):
        counted = []
        async def count(request):
            counted.append(await request.json())
            return web.json_response({"input_tokens": 1234})
        app = web.Application()
        app.router.add_post("/v1/chat/completions/input_tokens", count)
        async with TestServer(app) as server, aiohttp.ClientSession() as session:
            base = str(server.make_url("/v1"))
            key = client._instance_key(base, "")
            content, _ = images.user_content("COMPARE", self.batch, {"image_max_size": 10},
                                             "enabled", [], "m")
            payload = {"model": "m", "messages": [{"role": "user", "content": content}]}
            try:
                client._native_instances[key] = {"profile": "llamacpp", "expires": time.monotonic() + 30,
                                                 "generation": "fixture", "models": ["m"]}
                result = await client.count_chat(session, base, "", payload)
                self.assertEqual(result["tokens"], 1234)
                self.assertTrue(result["equivalent"])
                self.verify(counted[0])
                client._native_instances[key]["profile"] = "strata"
                self.assertIsNone(await client.count_chat(session, base, "", payload))
                self.assertEqual(len(counted), 1)
            finally:
                client._native_instances.pop(key, None)


if __name__ == "__main__":
    unittest.main()
