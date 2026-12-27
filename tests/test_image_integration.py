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

from core import memory, session_transport, context
from providers import client
from services import documents, images
from services.image_config import DEFAULT_SETTINGS as IMAGE_DEFAULTS
from tests.test_timeouts import load_nodes
from tests.test_image_metadata import MetadataFixture


class ImageIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from tests.file_fixture import document_path
        self.document_path = document_path(self)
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
        text = [part["text"] for part in content if part["type"] == "text"]
        metadata = [item for item in text if " metadata (" in item]
        self.assertEqual(len(metadata), 3 * batches)
        self.assertTrue(all('"status":"unavailable"' in item for item in metadata))
        inventory = [item for item in text if item.startswith("Attached file inventory (")]
        self.assertLessEqual(len(inventory), batches)
        self.assertEqual([item for item in text if " metadata (" not in item
                          and not item.startswith("Attached file inventory (")],
                         ["COMPARE", "Image 1", "Image 2", "Image 3"] * batches)
        for i, part in enumerate(attached):
            picture = Image.open(io.BytesIO(base64.b64decode(part["image_url"]["url"].split(",")[1])))
            self.assertEqual(picture.size, (40, 20))
            self.assertEqual(picture.getpixel((0, 0))[0], (0, 127, 255)[i % 3])
        self.assertNotIn("base64", str(body["messages"][0]) if body["messages"][0]["role"] == "system" else "")

    async def test_generate_default_reasoning_and_original_dimensions_for_large_batch(self):
        batch = np.zeros((9, 20, 40, 3), np.float32)
        node = self.nodes["generate"].LLMGenerate
        await node.execute(self.model, prompt="compare", image=batch,
                           model_config={"image_config": dict(IMAGE_DEFAULTS.as_dict(), image_labels=False)})
        body = self.requests[-1]
        self.assertNotIn("reasoning_effort", body)
        parts = body["messages"][-1]["content"]
        text = [p["text"] for p in parts if p["type"] == "text"]
        self.assertEqual([item for item in text if " metadata (" not in item], ["compare"])
        self.assertEqual(len([item for item in text if " metadata (" in item]), 9)
        attached = [p for p in parts if p["type"] == "image_url"]
        self.assertEqual(len(attached), 9)
        for item in attached:
            picture = Image.open(io.BytesIO(base64.b64decode(item["image_url"]["url"].split(",")[1])))
            self.assertEqual(picture.size, (40, 20))
        await node.execute(self.model, prompt="compare", image=self.batch, reasoning_effort="high")
        self.assertEqual(self.requests[-1]["reasoning_effort"], "high")
        self.assertIn("Image 1", json.dumps(self.requests[-1]))

    async def test_connected_image_config_defaults_and_megapixels_through_generate(self):
        image_node = self.nodes["image_config"].LLMImageConfig
        model_node = self.nodes["config"].LLMModelConfig
        generate = self.nodes["generate"].LLMGenerate
        batch = np.zeros((1, 600, 1440, 3), np.float32)
        for agent in (None, {"assets_tool": False, "web_tool": False,
                             "inspect_workflow_tool": False, "tool_mode": "native",
                             "max_iterations": 2}):
            for limit, expected in ((None, (1440, 600)), (0.5, (1095, 456)), (1.0, (1440, 600))):
                with self.subTest(agent=agent is not None, megapixels=limit):
                    image_config = image_node.execute(**({} if limit is None else {"max_megapixels": limit}))[0]
                    model_config = model_node.execute(image_config=image_config)[0]
                    await generate.execute(self.model, prompt="inspect", image=batch,
                                           model_config=model_config, agent_config=agent)
                    parts = self.requests[-1]["messages"][-1]["content"]
                    attached = [p for p in parts if p["type"] == "image_url"]
                    self.assertEqual(len(attached), 1)
                    self.assertEqual(context.image_dimensions(attached[0]["image_url"]), expected)
                    self.assertNotIn("max_megapixels", self.requests[-1])
                    self.assertEqual(image_config["max_megapixels"], 0.0 if limit is None else limit)

    async def test_image_config_generate_propagation_and_exact_inheritance(self):
        node = self.nodes["generate"].LLMGenerate
        image_cfg = dict(IMAGE_DEFAULTS.as_dict(), max_megapixels=0.000128, image_labels=False,
                         include_metadata=False)
        for agent in (None, {"assets_tool": False, "web_tool": False,
                             "inspect_workflow_tool": False, "tool_mode": "native",
                             "max_iterations": 2}):
            first = await node.execute(self.model, prompt="package", image=self.batch,
                                       model_config={"image_config": image_cfg}, agent_config=agent)
            sent = copy.deepcopy(self.requests[-1]["messages"])
            attached = [p for m in sent if isinstance(m.get("content"), list)
                        for p in m["content"] if p["type"] == "image_url"]
            self.assertEqual(len(attached), 3)
            for part in attached:
                self.assertTrue(part["image_url"]["url"].startswith("data:image/png;base64,"))
                self.assertEqual(context.image_dimensions(part["image_url"]), (16, 8))
            self.assertNotIn("image_config", self.requests[-1])
            self.assertNotIn("Image 1", json.dumps(sent))
            original, _ = session_transport.unpack(first[2])
            future = dict(IMAGE_DEFAULTS.as_dict(), max_megapixels=0.000008, include_metadata=False)
            with patch.object(images, "encode_batch", wraps=images.encode_batch) as encoder:
                second = await node.execute(self.model, prompt="follow", session=first[2],
                                            model_config={"image_config": future}, agent_config=agent)
            self.assertEqual(encoder.call_count, 0)
            inherited, _ = session_transport.unpack(second[2])
            self.assertEqual(inherited["messages"][:len(original["messages"])], original["messages"])
            self.assertEqual(inherited["generate_signature"], original["generate_signature"])

    async def test_png_metadata_reaches_direct_and_agent_requests_and_history(self):
        node = self.nodes["generate"].LLMGenerate
        image_config = self.nodes["image_config"].LLMImageConfig
        model_config = self.nodes["config"].LLMModelConfig
        batch = np.zeros((2, 2, 4, 3), np.float32)
        with MetadataFixture() as fixture:
            names = [fixture.png("first.png", {"prompt": '{"seed":18446744073709551615}'}),
                     fixture.png("second.png", {"parameters": "Seed: 22, Steps: 30"})]
            hidden = fixture.hidden(names)
            with patch.object(node, "hidden", hidden, create=True):
                for agent in (None, {"assets_tool": False, "web_tool": False,
                                     "inspect_workflow_tool": False, "tool_mode": "native",
                                     "max_iterations": 2}):
                    for enabled in (False, True):
                        with self.subTest(agent=agent is not None, metadata=enabled):
                            cfg = model_config.execute(image_config=image_config.execute(
                                include_metadata=enabled)[0])[0]
                            result = await node.execute(self.model, prompt="compare", image=batch,
                                                        model_config=cfg, agent_config=agent)
                            parts = self.requests[-1]["messages"][-1]["content"]
                            self.assertEqual([p["type"] for p in parts],
                                             ["text", "text", "text", "image_url", "text", "text", "image_url"]
                                             if enabled else ["text", "text", "image_url", "text", "image_url"])
                            serialized = json.dumps(parts)
                            self.assertEqual("18446744073709551615" in serialized, enabled)
                            self.assertEqual("Seed: 22" in serialized, enabled)
                            self.assertNotIn("include_metadata", self.requests[-1])
                            self.assertNotIn("18446744073709551615", result[3])
                            if enabled:
                                original, _ = session_transport.unpack(result[2])
                                # Disabling affects future attachments, not prior saved text.
                                with patch.object(images, "image_metadata",
                                                  side_effect=AssertionError("must not reread")):
                                    follow = await node.execute(self.model, prompt="follow", session=result[2],
                                                                agent_config=agent)
                                inherited, _ = session_transport.unpack(follow[2])
                                self.assertEqual(inherited["messages"][:len(original["messages"])],
                                                 original["messages"])

    async def test_default_png_metadata_is_sent_without_image_config(self):
        node = self.nodes["generate"].LLMGenerate
        batch = np.zeros((1, 2, 4, 3), np.float32)
        with MetadataFixture() as fixture:
            name = fixture.png("default.png", {"prompt": '{"seed":4242}'})
            hidden = fixture.hidden([name])
            with patch.object(node, "hidden", hidden, create=True):
                await node.execute(self.model, prompt="describe", image=batch)
        parts = self.requests[-1]["messages"][-1]["content"]
        text = [part["text"] for part in parts if part["type"] == "text"]
        metadata = [item for item in text if item.startswith("Image 1 metadata")]
        self.assertEqual(len(metadata), 1)
        self.assertIn('{\\"seed\\":4242}', metadata[0])
        self.assertNotIn("include_metadata", self.requests[-1])

    async def test_image_packaging_does_not_change_video_frames(self):
        from tests.test_video_preparation import tensor_video
        from services.video_config import DEFAULT_SETTINGS as VIDEO_DEFAULTS
        config = {"image_config": dict(IMAGE_DEFAULTS.as_dict(), max_megapixels=0.00005, image_labels=False),
                  "video_config": dict(VIDEO_DEFAULTS.as_dict(), sampling="all_frames", max_megapixels=0)}
        with patch.object(client, "reliable_context", return_value=50000):
            await self.nodes["generate"].LLMGenerate.execute(
                self.model, prompt="mixed", image=self.batch, video=tensor_video(),
                model_config=config)
        parts = [p for p in self.requests[-1]["messages"][-1]["content"] if p["type"] == "image_url"]
        self.assertEqual(len(parts), 7)
        for part in parts[:3]:
            self.assertTrue(part["image_url"]["url"].startswith("data:image/png;base64,"))
            self.assertEqual(context.image_dimensions(part["image_url"]), (10, 5))
        for part in parts[3:]:
            self.assertTrue(part["image_url"]["url"].startswith("data:image/png;base64,"))
            self.assertEqual(context.image_dimensions(part["image_url"]), (12, 8))
        self.assertEqual(config["image_config"]["max_megapixels"], 0.00005)
        text = [p["text"] for p in self.requests[-1]["messages"][-1]["content"] if p["type"] == "text"]
        self.assertFalse(any(item.startswith("Image ") and " metadata (" not in item for item in text))
        self.assertEqual([item for item in text if item.startswith("Video frame at ")],
                         ["Video frame at {} seconds".format(t) for t in ("0", "0.5", "1", "1.5")])

    async def test_chat_three_images_files_memory_reopen(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(memory, "session_directory", return_value=Path(directory)), \
                patch.object(documents, "extract_documents", return_value=[("synthetic.txt", [("", "FILE_EVIDENCE")])]):
            identifier = memory.new_session()
            for _ in range(2):
                await self.nodes["chat"].LLMChat.execute(
                    self.model, "system", "COMPARE", image=self.batch, vision="enabled",
                    model_config={}, memory=True, sessions=identifier,
                    files={"file_path": self.document_path})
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
                        model_config={},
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
                model_config={})
        self.assertEqual(len(self.requests), 1)
        self.verify(self.requests[0])

    async def test_forced_compaction_preserves_current_three_images_and_documents(self):
        self.overflow = True
        entry = {"messages": [{"role": "user", "content": "historical " * 100},
                              {"role": "assistant", "content": "historical answer " * 100}]}
        with patch.object(documents, "extract_documents", return_value=[("x", [("", "FILE_EVIDENCE")])]):
            await self.nodes["chat"].LLMChat._execute(
                self.model, "system", "COMPARE", self.batch, {},
                "enabled", "medium", -1, entry,
                {"enabled": True, "keep_recent_tokens": 10}, files={"file_path": self.document_path})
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
            with patch("core.memory.shutil.disk_usage") as usage:
                usage.return_value.free = 1
                with self.assertRaisesRegex(ValueError, "disk space"):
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
            content, _ = images.user_content("COMPARE", self.batch, {},
                                             "enabled", [], "m")
            payload = {"model": "m", "messages": [{"role": "user", "content": content}]}
            try:
                client._native_instances[key] = {"profile": "llamacpp", "expires": time.monotonic() + 30,
                                                 "generation": "fixture", "models": ["m"],
                                                 "multimodal_count_verified": True}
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
