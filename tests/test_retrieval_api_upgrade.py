"""Corrective transport contracts; all media/model inputs are disposable fixtures."""
import asyncio
import contextvars
import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from aiohttp import FormData
from aiohttp.test_utils import AioHTTPTestCase

from services import documents
from tests import test_retrieval_api as original

_load_api = original._load_api


class StorageContextTests(unittest.TestCase):
    def test_document_worker_copies_context_and_does_not_leak_it(self):
        selected = contextvars.ContextVar("test_retrieval_storage", default="default")
        async def exercise():
            token = selected.set("hdd")
            try:
                self.assertEqual(await documents.run_cpu_task(selected.get), "hdd")
            finally:
                selected.reset(token)
            self.assertEqual(await documents.run_cpu_task(selected.get), "default")
        asyncio.run(exercise())

    def test_metadata_io_copies_context(self):
        api = _load_api()
        async def exercise():
            token = api._STORAGE_LOCATION.set("archive")
            try:
                self.assertEqual(await api._io_task(api._STORAGE_LOCATION.get), "archive")
            finally:
                api._STORAGE_LOCATION.reset(token)
            self.assertIsNone(await api._io_task(api._STORAGE_LOCATION.get))
        asyncio.run(exercise())

    def test_embedding_and_reranking_use_operator_device(self):
        api = _load_api()
        provider = importlib.import_module("services.retrieval.provider")
        embedding = types.SimpleNamespace(embed=mock.Mock(return_value={}))
        ranker = types.SimpleNamespace(rerank=mock.Mock(return_value={}))
        aliases = {"_retrieval_api_test.services.retrieval.provider": provider}
        with (mock.patch.dict(sys.modules, aliases),
              mock.patch.object(api, "_engines", return_value=(embedding, ranker)),
              mock.patch.object(api, "_request_execution", return_value={
                  "device": "GPU", "execution_profile": "pinned-fixture", "precision": "model-default"})):
            allowed = {"models": ["model", "ranker"]}
            api._inference(allowed, "model", ["text"], None, None)
            api._rerank(allowed, "ranker", "query", ["text"], None, None)
        self.assertEqual(embedding.embed.call_args.kwargs["device"], "GPU")
        self.assertEqual(ranker.rerank.call_args.kwargs["device"], "GPU")


class CorrectiveHTTPTests(AioHTTPTestCase):
    get_application = original.EmbeddingsHTTPTests.get_application

    async def test_external_raw_paths_and_traversal_are_rejected(self):
        for location in ("../secret", "C:\\private", "/private", "..", ""):
            response = await self.client.get("/llmclient/v1/collections", params={"storage": location})
            self.assertEqual(response.status, 400)

    async def test_illustria_envelope_remains_complete_and_prefix_free(self):
        texts = ["Instruct: caller-owned\nQuery:" + "a" * 100 for _ in range(16)]
        def infer(config, model, inputs, dimensions, cancel):
            self.assertEqual(inputs, texts)
            self.assertEqual(model, "org/model")
            return {"model": model, "data": [
                {"index": i, "embedding": [1.0, float(i)]} for i in range(16)]}
        with mock.patch.object(self.api, "_inference", side_effect=infer):
            response = await self.client.post("/llmclient/v1/embeddings", json={
                "model": "org/model", "input": texts, "encoding_format": "float"})
            self.assertEqual(response.status, 200)
            payload = await response.json()
            self.assertEqual(payload["model"], "org/model")
            self.assertEqual([row["index"] for row in payload["data"]], list(range(16)))
            self.assertLess(len(await response.read()), 2 * 1024 * 1024)

    async def test_admin_routes_do_not_accept_inference_only_permission(self):
        # Real permission enforcement is tested separately; transport must ask for admin.
        async def deny(request, permission):
            self.assertEqual(permission, "admin")
            from aiohttp import web
            raise web.HTTPUnauthorized()
        with mock.patch.object(self.api, "_admit", side_effect=deny):
            for operation in ("load", "release", "refresh", "cleanup"):
                response = await self.client.post("/llmclient/v1/admin/" + operation, json={})
                self.assertEqual(response.status, 401)

    async def test_media_upload_job_search_and_owner_scoped_content(self):
        from tests.test_retrieval_multimodal import FakeEngine, png
        from services.retrieval import indexing, storage
        with tempfile.TemporaryDirectory() as directory:
            engine = FakeEngine()
            engine.embed = mock.Mock(wraps=engine.embed)
            aliases = {"_retrieval_api_test.services.retrieval.storage": storage,
                       "_retrieval_api_test.services.retrieval.indexing": indexing}
            with (mock.patch.dict(sys.modules, aliases),
                  mock.patch.object(self.api, "_data_path", side_effect=lambda name: Path(directory) / name),
                  mock.patch.object(self.api, "_job_current_config", return_value=self.config),
                  mock.patch.object(self.api, "_media_engine", return_value=engine)):
                response = await self.client.post("/llmclient/v1/collections", json={"name": "media"})
                collection = (await response.json())["id"]
                url = "/llmclient/v1/collections/" + collection
                form = FormData()
                form.add_field("file", png(), filename="../../image.png", content_type="image/png")
                response = await self.client.post(url + "/media", data=form)
                self.assertEqual(response.status, 201, await response.text())
                asset = (await response.json())["asset_id"]
                response = await self.client.post(url + "/media/" + asset + "/index", json={
                    "model": "org/model", "config": {"precision": "fp32"}})
                self.assertEqual(response.status, 400)
                response = await self.client.post(url + "/media/" + asset + "/index", json={
                    "model": "org/model", "config": {"device": "CPU"}})
                self.assertEqual(response.status, 202, await response.text())
                job = (await response.json())["id"]
                await asyncio.gather(*list(self.api._JOB_TASKS))
                choices = self.api._job_options("alice", job)
                self.assertEqual(choices["identity"], "org/model-revision")
                self.assertEqual(choices["execution"]["device"], "CPU")
                self.assertEqual(engine.embed.call_args.kwargs["config"]["device"], "CPU")
                response = await self.client.get("/llmclient/v1/jobs/" + job)
                self.assertEqual((await response.json())["state"], "completed")
                response = await self.client.post(url + "/media-search", json={
                    "queries": [{"model": "org/model", "modality": "text", "input": "red picture"}],
                    "config": {"device": "CPU"}})
                self.assertEqual(response.status, 200, await response.text())
                self.assertEqual((await response.json())["data"][0]["asset_id"], asset)
                self.assertEqual(engine.embed.call_args.kwargs["config"]["device"], "CPU")
                response = await self.client.get(url + "/media/" + asset + "/content")
                self.assertEqual(response.status, 200)
                self.assertEqual(await response.read(), png())
                response = await self.client.post("/llmclient/v1/multimodal/embeddings", json={
                    "model": "org/model", "modality": "image",
                    "input": [{"collection_id": collection, "asset_id": asset}]})
                self.assertEqual(response.status, 200, await response.text())
                self.assertEqual(len((await response.json())["vectors"]), 1)
                with mock.patch.object(self.api, "_authenticate", return_value=(self.config, "bob")):
                    response = await self.client.get(url + "/media/" + asset + "/content")
                    self.assertEqual(response.status, 404)
                    response = await self.client.post("/llmclient/v1/multimodal/embeddings", json={
                        "model": "org/model", "modality": "image",
                        "input": [{"collection_id": collection, "asset_id": asset}]})
                    self.assertEqual(response.status, 404)
