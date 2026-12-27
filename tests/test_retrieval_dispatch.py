"""Offline provider-capture regression for retrieved attachment handoff."""
import copy
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import providers
import services
from providers import client
from core.agent import engine
from services import documents
from services.retrieval import media
from tests.test_retrieval_multimodal import png
from tests.test_timeouts import load_nodes
from tests.test_attachment_memory import owner
from core import attachments


class RetrievalDispatchTests(unittest.IsolatedAsyncioTestCase):
    def test_reuse_after_projection_restores_on_evidence_turn(self):
        stored = {"messages": []}
        parts = [{"type": "image_url", "image_url": {"url": "fixture"}}]
        first = attachments.AttachmentMemory(owner("A"), stored, stored)
        stored["messages"].append({"role": "user", "content": first.take("retrieval", parts)})
        first.commit(stored, stored["messages"], 0)
        reuse = attachments.AttachmentMemory(owner("A"), stored, stored)
        note = reuse.take("retrieval", parts)
        evidence = {"role": "user", "content": note}
        reuse.groups[-1]["current"] = evidence
        original = {"role": "user", "content": "question"}
        reuse.apply([original, evidence], original)
        self.assertTrue(any(part.get("type") == "image_url" for part in evidence["content"]))
        self.assertEqual(original["content"], "question")

    async def test_agent_attaches_resolved_image_after_tool_result(self):
        from tests.file_fixture import document_path
        source_path = document_path(self)
        nodes = load_nodes()
        module = nodes["agent"]
        hit = {"kind": "image", "asset_id": "asset", "collection_id": "collection",
               "source_revision": "revision", "matches": []}
        class Index:
            search_structured = MagicMock()
            search_async = AsyncMock(return_value={"results": [], "media": [hit]})
            resolve_media_evidence = MagicMock()

        index = Index()
        index.resolve_media_evidence.return_value = {
            "kind": "image", "source_revision": "revision", "data": png()}
        package = types.ModuleType("dispatch_test")
        core = types.ModuleType("dispatch_test.core")
        generation = types.ModuleType("dispatch_test.core.generation")
        generation.preparation = nodes["preparation"]
        fake_core = types.ModuleType("timeout_test.core")
        aliases = {"dispatch_test": package, "dispatch_test.core": core,
                   "dispatch_test.core.generation": generation,
                   "dispatch_test.services": services,
                   "dispatch_test.services.retrieval": sys.modules["services.retrieval"],
                   "dispatch_test.services.retrieval.media": media,
                   "dispatch_test.providers": providers,
                   "timeout_test.core": fake_core,
                   "comfy": module.comfy,
                   "comfy.model_management": module.comfy.model_management}
        with patch.dict(sys.modules, aliases):
            spec = importlib.util.spec_from_file_location(
                "dispatch_test.core.retrieval_dispatch",
                Path(__file__).resolve().parents[1] / "core" / "retrieval_dispatch.py")
            dispatch = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(dispatch)
            late = {"collection_id": "c", "asset_id": "a", "source_revision": "r",
                    "matches": [{"segment": {"start": 600.0, "end": 610.0}}]}
            self.assertEqual(dispatch._audio_evidence(late)["start"], 600.0)
            late["matches"][0]["segment"]["end"] = 800.0
            self.assertIsNone(dispatch._audio_evidence(late))
            fake_core.retrieval_dispatch = dispatch
            session = MagicMock()
            session.__aenter__ = AsyncMock(return_value=session)
            session.__aexit__ = AsyncMock(return_value=False)
            captured = []

            async def turn(session, base, key, payload, **kwargs):
                captured.append(copy.deepcopy(payload))
                if len(captured) == 1:
                    return "", "", [{"id": "call", "name": "search_documents",
                                      "arguments": json.dumps({"query": "red", "include_media": True})}]
                return "done", "", []

            with patch.object(aiohttp, "ClientSession", return_value=session), \
                 patch.object(client, "resolve_key", return_value=""), \
                 patch.object(client, "ensure_vllm_awake", new_callable=AsyncMock), \
                 patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None), \
                 patch.object(documents, "load_index", return_value=index), \
                 patch.object(engine, "chat_turn", side_effect=turn):
                await module.LLMAgent.execute(
                    {"base_url": "http://invalid", "model": "m"}, "question",
                    vision="enabled", files={"file_path": source_path},
                    agent_config={"tool_registration": "static", "tool_mode": "native",
                                  "web_tool": False, "rag_config": {
                                      "embedding_model_path": "unused", "device": "CPU", "top_k": 2}})
                image_capture = captured[:]
                index.resolve_media_evidence.assert_called_once_with(hit)
                index.resolve_media_evidence.reset_mock()
                captured.clear()
                await module.LLMAgent.execute(
                    {"base_url": "http://invalid", "model": "m"}, "question",
                    vision="disable", files={"file_path": source_path},
                    agent_config={"tool_registration": "static", "tool_mode": "native",
                                  "web_tool": False, "rag_config": {
                                      "embedding_model_path": "unused", "device": "CPU", "top_k": 2}})
                disabled_capture = captured[:]
                index.resolve_media_evidence.assert_not_called()
                captured.clear()
                index.search_async.return_value = {"results": [], "media": [{
                    "kind": "audio", "asset_id": "audio", "collection_id": "collection",
                    "source_revision": "revision", "matches": [{"segment": {"start": 1, "end": 2}}]}]}
                await module.LLMAgent.execute(
                    {"base_url": "http://invalid", "model": "m"}, "question",
                    vision="enabled", files={"file_path": source_path},
                    agent_config={"tool_registration": "static", "tool_mode": "native",
                                  "web_tool": False, "rag_config": {
                                      "embedding_model_path": "unused", "device": "CPU", "top_k": 2}})
                audio_capture = captured[:]
                index.resolve_media_evidence.assert_not_called()
                captured.clear()
                video = {"kind": "video", "asset_id": "video", "collection_id": "collection",
                         "source_revision": "revision", "matches": [
                             {"segment": {"start": 1, "end": 2}}]}
                index.search_async.return_value = {"results": [], "media": [video]}
                index.resolve_media_evidence.return_value = {
                    "kind": "video", "source_revision": "revision", "data": b"video"}
                video_types = types.ModuleType("comfy_api.latest._input_impl.video_types")
                video_types.VideoFromFile = MagicMock()
                frame = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                with patch.dict(sys.modules, {"comfy_api.latest._input_impl.video_types": video_types}), \
                     patch.object(dispatch.video_content, "prepare", return_value=(
                         [{"type": "text", "text": ""}, frame], [])) as sampler:
                    await module.LLMAgent.execute(
                        {"base_url": "http://invalid", "model": "m"}, "question",
                        vision="enabled", files={"file_path": source_path},
                        agent_config={"tool_registration": "static", "tool_mode": "native",
                                      "web_tool": False, "rag_config": {
                                          "embedding_model_path": "unused", "device": "CPU", "top_k": 2}})
                video_capture = captured[:]
                sampler.assert_called_once()
                self.assertEqual(video_types.VideoFromFile.call_args.kwargs,
                                 {"start_time": 1, "duration": 1})
                captured.clear()
                index.resolve_media_evidence.return_value["source_revision"] = "stale"
                with self.assertRaisesRegex(ValueError, "Invalid retrieved media evidence"):
                    await module.LLMAgent.execute(
                        {"base_url": "http://invalid", "model": "m"}, "question",
                        vision="enabled", files={"file_path": source_path},
                        agent_config={"tool_registration": "static", "tool_mode": "native",
                                      "web_tool": False, "rag_config": {
                                          "embedding_model_path": "unused", "device": "CPU", "top_k": 2}})
                self.assertEqual(len(captured), 1)
                captured.clear()
                index.search_async.return_value = {"results": [], "media": [hit]}
                index.resolve_media_evidence.return_value = {
                    "kind": "image", "source_revision": "revision", "data": png()}
                result = await module.LLMAgent.execute(
                    {"base_url": "http://invalid", "model": "m"}, "question",
                    vision="enabled", files={"file_path": source_path},
                    agent_config={"tool_registration": "static", "tool_mode": "native",
                                  "max_iterations": 1, "web_tool": False, "rag_config": {
                                      "embedding_model_path": "unused", "device": "CPU", "top_k": 2}})
                closing_history = result[2]
        self.assertEqual(len(image_capture), 2)
        messages = image_capture[1]["messages"]
        self.assertEqual([m["role"] for m in messages[-3:]], ["assistant", "tool", "user"])
        self.assertNotIn("base64", messages[-2]["content"])
        self.assertTrue(any(p.get("type") == "image_url" and
                            p["image_url"]["url"].startswith("data:image/png;base64,")
                            for p in messages[-1]["content"]))
        self.assertNotIn("data:image/", json.dumps(disabled_capture))
        self.assertIn("visual evidence unavailable", json.dumps(disabled_capture))
        self.assertIn("audio input unsupported", json.dumps(audio_capture))
        self.assertNotIn("data:audio/", json.dumps(audio_capture))
        self.assertIn("data:image/png;base64,AAAA", json.dumps(video_capture[1]))
        self.assertIn("data:image/png;base64,", closing_history)
        self.assertNotIn("Iteration budget exhausted", closing_history)
