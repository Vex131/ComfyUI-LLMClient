"""Actual shared native intake/search/tool loop with synthetic model transports."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import numpy as np
import providers
import services
import services.retrieval
from core.agent import engine
from providers import client
from services import documents
from services.retrieval import native, native_media
from tests.test_retrieval_multimodal import FakeEngine
from tests.test_timeouts import load_nodes
from tests.test_native_audio import native as native_audio, components
from services.video_config import VideoSettings


class ModularGenerationHandoffTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_worker_closes_late_index_without_publication(self):
        module = load_nodes()["agent"]
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        cancelled, lock, owned = threading.Event(), threading.Lock(), []
        index = types.SimpleNamespace(_connection_owner=types.SimpleNamespace(close=MagicMock()))

        def loader(path, config):
            entered.set()
            if not release.wait(5):
                raise AssertionError("test did not release builder")
            return index

        def work():
            try:
                return module._owned_media_index(loader, None, {}, owned, lock, cancelled)
            finally:
                finished.set()

        task = asyncio.create_task(documents.run_cpu_task(work))
        self.assertTrue(await asyncio.to_thread(entered.wait, 5))
        try:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            with lock:
                cancelled.set()
        finally:
            release.set()
        self.assertTrue(await asyncio.to_thread(finished.wait, 5))
        self.assertEqual(owned, [])
        index._connection_owner.close.assert_called_once()

    async def test_native_image_and_audio_search_reaches_provider_and_closes_index(self):
        nodes = load_nodes()
        module = nodes["agent"]
        fake_core = types.ModuleType("timeout_test.core")
        generation = types.ModuleType("handoff_fixture.core.generation")
        generation.preparation = nodes["preparation"]
        aliases = {
            "handoff_fixture": types.ModuleType("handoff_fixture"),
            "handoff_fixture.core": types.ModuleType("handoff_fixture.core"),
            "handoff_fixture.core.generation": generation,
            "handoff_fixture.services": services,
            "handoff_fixture.services.retrieval": services.retrieval,
            "handoff_fixture.services.retrieval.media": services.retrieval.media,
            "handoff_fixture.providers": providers,
            "timeout_test.core": fake_core,
            "timeout_test.services.retrieval": services.retrieval,
            "timeout_test.services.retrieval.native": native,
            "timeout_test.services.retrieval.native_media": native_media,
            "comfy": module.comfy, "comfy.model_management": module.comfy.model_management,
        }
        registry = types.SimpleNamespace(refresh=lambda: None)
        embedding = types.SimpleNamespace(registry=registry, runtime=None)
        real_load = native_media.load_native_media_index
        indices = []

        def load(path, config):
            index = real_load(path, config)
            indices.append(index)
            return index

        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        with patch.dict(sys.modules, aliases):
            spec = importlib.util.spec_from_file_location(
                "handoff_fixture.core.retrieval_dispatch",
                Path(__file__).resolve().parents[1] / "core/retrieval_dispatch.py")
            dispatch = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(dispatch)
            fake_core.retrieval_dispatch = dispatch
            for modality in ("image", "audio", "video"):
                captured = []

                async def turn(session, base, key, payload, **kwargs):
                    captured.append(copy.deepcopy(payload))
                    if len(captured) == 1:
                        return "", "", [{"id": "search", "name": "search_documents",
                                         "arguments": json.dumps({
                                             "query": "red sound", "intent": modality,
                                             "include_media": True})}]
                    return "source-grounded answer", "", []

                cfg = {"tool_registration": "static", "tool_mode": "native", "web_tool": False,
                       "rag_config": {"device": "CPU", "retrieval": {"retrieval": "lexical"},
                                      "visual_model": "clip", "audio_model": "clap",
                                      "native_modalities": [modality]}}
                options = ({"image": np.zeros((1, 2, 2, 3), dtype=np.float32)}
                           if modality == "image" else {"audio": native_audio()}
                           if modality == "audio" else {"video": components()})
                model_config = ({"video_config": VideoSettings(
                    start_time=0.5, end_time=1.5, sampling="uniform_count", target_frames=1).as_dict()}
                                if modality == "video" else {})
                with self.subTest(modality=modality), \
                        patch.object(aiohttp, "ClientSession", return_value=session), \
                        patch.object(client, "resolve_key", return_value=""), \
                        patch.object(client, "ensure_vllm_awake", new_callable=AsyncMock), \
                        patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None), \
                        patch.object(native_media, "embedding_engine", return_value=embedding), \
                        patch.object(native_media, "MediaEmbeddingEngine", return_value=FakeEngine()), \
                        patch.object(native_media, "load_native_media_index", side_effect=load), \
                        patch.object(engine, "chat_turn", side_effect=turn):
                    await module.run(
                        {"base_url": "http://invalid", "model": "fixture"}, "find evidence",
                        cfg, model_config, "medium", 7, options.get("image"), "enabled",
                        {"messages": []}, None, audio=options.get("audio"), video=options.get("video"))
                self.assertEqual(len(captured), 2)
                messages = captured[-1]["messages"]
                tool = next(message for message in messages if message.get("role") == "tool")
                evidence = json.loads(tool["content"])
                self.assertTrue(evidence["media"])
                self.assertEqual(evidence["media"][0]["kind"], "image" if modality == "video" else modality)
                image_parts = [part for message in messages
                               for part in (message["content"] if isinstance(message.get("content"), list) else [])
                               if part.get("type") == "image_url"]
                if modality in ("image", "video"):
                    self.assertTrue(image_parts)
                    self.assertEqual(evidence["media_dispatch"]["queued"], 1)
                    if modality == "video":
                        provenance = evidence["media"][0]["native_provenance"][0]
                        self.assertGreaterEqual(provenance["start"], 0.5)
                        self.assertLess(provenance["start"], 1.5)
                        self.assertIn("Retrieved sampled video frame", json.dumps(messages))
                else:
                    self.assertFalse(image_parts)
                    self.assertTrue(evidence["media_dispatch"]["audio_evidence"])
                    self.assertIn("unsupported", json.dumps(evidence["media_dispatch"]["unsupported"]))
                self.assertNotIn("input_audio", json.dumps(captured))
                with self.assertRaises(Exception):
                    indices[-1]._store.db.execute("SELECT 1")


if __name__ == "__main__":
    unittest.main()
