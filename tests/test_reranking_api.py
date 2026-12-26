"""Loopback HTTP qualification with synthetic scores, no model inference."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase

from services.retrieval import provider
from services.retrieval.models import ModelRegistry
from services.retrieval.reranking import RerankingInputError
from tests.test_retrieval_api import _load_api


class RerankingHTTPTests(AioHTTPTestCase):
    async def get_application(self):
        self.api = _load_api()
        self.config = {"enabled": True, "models": ["Qwen/Qwen3-Reranker-4B"], "tokens": [],
                       "auth_mode": "anonymous", "permissions": ["inference"],
                       "operations": ["inference"]}
        patcher = patch.object(provider, "load_config", return_value=self.config)
        patcher.start()
        self.addCleanup(patcher.stop)
        routes = web.RouteTableDef()
        self.api.register_routes(routes)
        app = web.Application()
        app.add_routes(routes)
        return app

    def body(self, **extra):
        return {"model": self.config["models"][0], "query": "current appearance",
                "documents": ["Nara is now a dragon.", "Orchard harvest."], **extra}

    def output(self):
        return {"model": self.config["models"][0], "canonical_model": "Qwen/Qwen3-Reranker-4B",
                "results": [{"index": 0, "relevance_score": 0.8}, {"index": 1, "relevance_score": 0.1}],
                "revision": "a" * 64, "identity": "b" * 64,
                "requested_precision": "bf16", "actual_precision": "bf16",
                "requested_device": "GPU", "device": "cuda:7",
                "physical_device": {"name": "fixture 3060", "uuid": "GPU-fixture", "path": "PRIVATE"},
                "instruction_supported": True, "custom_instruction_applied": True,
                "score_semantics": "yes_no_softmax_relevance; not calibrated factual-truth probability",
                "usage": {"input_tokens": 100}, "timing": {"seconds": 0.01},
                "batches": [{"candidates": 2, "padded_tokens": 120}],
                "memory": {"allocated_bytes": 123, "free_bytes": 1000, "private": "PRIVATE"},
                "private": "PRIVATE"}

    async def test_compatible_complete_and_instruction_metadata_no_database(self):
        def inference(*args):
            self.assertEqual(args[-1], "Preserve contradictions")
            return self.output()
        with patch.object(self.api, "_rerank", side_effect=inference), \
                patch.object(self.api.sqlite3, "connect", side_effect=AssertionError("persistent write")), \
                patch.object(self.api, "_data_path", side_effect=AssertionError("storage accessed")):
            response = await self.client.post("/llmclient/v1/rerank",
                                              json=self.body(instruction="Preserve contradictions"))
            self.assertEqual(response.status, 200, await response.text())
            result = await response.json()
        for field in ("revision", "identity", "actual_precision", "device", "canonical_model"):
            self.assertEqual(result[field], self.output()[field])
        self.assertEqual(result["usage"]["input_tokens"], 100)
        self.assertNotIn("PRIVATE", json.dumps(result))
        with patch.object(self.api, "_rerank", return_value={
                "model": self.config["models"][0], "results": self.output()["results"]}):
            response = await self.client.post("/llmclient/v1/rerank", json=self.body())
            self.assertEqual(response.status, 200)
        output = self.output()
        output["results"] = output["results"][:1]
        with patch.object(self.api, "_rerank", return_value=output):
            response = await self.client.post("/llmclient/v1/rerank", json=self.body(top_n=1))
            self.assertEqual(response.status, 200)

    async def test_limits_protected_fields_typed_errors(self):
        with patch.object(self.api, "_rerank", side_effect=AssertionError("inference started")):
            for extra in ({"precision": "fp32"}, {"device": "cuda:0"}, {"top_n": True},
                          {"documents": ["doc"] * 129}, {"instruction": None},
                          {"instruction": ""}, {"instruction": "é" * 2049}):
                response = await self.client.post("/llmclient/v1/rerank", json=self.body(**extra))
                self.assertEqual(response.status, 400, extra.keys())
            response = await self.client.post("/llmclient/v1/rerank",
                                              json=self.body(query="x" * 1024**2))
            self.assertEqual(response.status, 413)
            response = await self.client.post("/llmclient/v1/rerank", data="text/plain")
            self.assertEqual(response.status, 415)
        with patch.object(self.api, "_rerank", side_effect=RerankingInputError("Reranking input exceeds model or configured token limit.")):
            response = await self.client.post("/llmclient/v1/rerank", json=self.body())
            self.assertEqual(response.status, 400)
            self.assertEqual((await response.json())["error"]["code"], "invalid_reranking_input")
        with patch.object(self.api, "_rerank", side_effect=RuntimeError("private allocator details")):
            response = await self.client.post("/llmclient/v1/rerank", json=self.body())
            self.assertEqual(response.status, 503)
            self.assertNotIn("private", await response.text())

    async def test_bad_index_score_and_order_contracts(self):
        cases = [
            [{"index": 0, "relevance_score": 1.}],
            [{"index": 0, "relevance_score": 1.}, {"index": 0, "relevance_score": 0.}],
            [{"index": 0, "relevance_score": 1.}, {"index": 2, "relevance_score": 0.}],
            [{"index": 0, "relevance_score": float("nan")}, {"index": 1, "relevance_score": 0.}],
            [{"index": 0, "relevance_score": 0.}, {"index": 1, "relevance_score": 1.}],
            [{"index": 1, "relevance_score": 0.5}, {"index": 0, "relevance_score": 0.5}],
        ]
        for rows in cases:
            with patch.object(self.api, "_rerank", return_value={**self.output(), "results": rows}):
                response = await self.client.post("/llmclient/v1/rerank", json=self.body())
                self.assertEqual(response.status, 502)

    async def test_anonymous_authenticated_disabled_and_inference_only(self):
        with patch.object(self.api, "_rerank", return_value=self.output()):
            self.config.update(auth_mode="token", tokens=[{
                "owner": "adapter", "secret_ref": "retrieval.adapter", "permissions": ["inference"]}])
            with patch.object(self.api.credstore, "get_secret", return_value="fixture-token"):
                for headers, expected in (({}, 401), ({"Authorization": "Bearer wrong"}, 401),
                                          ({"Authorization": "Bearer fixture-token"}, 200)):
                    response = await self.client.post("/llmclient/v1/rerank", json=self.body(), headers=headers)
                    self.assertEqual(response.status, expected)
            self.config.update(auth_mode="anonymous", tokens=[])
            response = await self.client.post("/llmclient/v1/rerank", json=self.body())
            self.assertEqual(response.status, 200)
            response = await self.client.get("/llmclient/v1/collections")
            self.assertEqual(response.status, 401)
            self.config["enabled"] = False
            response = await self.client.post("/llmclient/v1/rerank", json=self.body())
            self.assertEqual(response.status, 404)

    async def test_discovery_is_local_metadata_not_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            for name in ("config.json", "tokenizer.json", "model.safetensors"):
                (model_dir / name).write_text("{}")
            registry = ModelRegistry()
            registry.register(self.config["models"][0], model_dir)
            with patch.object(self.api, "_registry", return_value=registry), \
                    patch.object(self.api, "_engines", side_effect=AssertionError("model load")), \
                    patch.object(self.api.sqlite3, "connect", side_effect=AssertionError("database")):
                response = await self.client.get("/llmclient/v1/models")
                self.assertEqual(response.status, 200, await response.text())
                data = await response.json()
                model = next(row for row in data["data"] if row["id"] == self.config["models"][0])
                self.assertEqual(model["precisions"], ["model-default", "bf16", "fp32", "fp16"])
                self.assertTrue(model["instruction_supported"])
                self.assertTrue(model["installed"])
                self.assertFalse(model["inference_attested"])
                self.assertIsNone(model["identity"])
                self.assertNotIn(str(model_dir), json.dumps(data))
                response = await self.client.get("/llmclient/v1/capabilities")
                self.assertTrue((await response.json())["reranking"]["instruction_field"])

    async def test_handler_cancellation_signals_worker(self):
        class Request:
            pass
        cancel_seen = []
        entered = asyncio.Event()
        async def body(_):
            return self.body()
        async def admitted(*_):
            return self.config, "adapter"
        async def work(function, *args):
            cancel_seen.append(args[-2])
            entered.set()
            await asyncio.Future()
        with patch.object(self.api, "_body", body), patch.object(self.api, "_admit", admitted), \
                patch.object(self.api.documents, "run_cpu_task", work):
            task = asyncio.create_task(self.api.rerank(Request()))
            await entered.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(cancel_seen[0].is_set())


if __name__ == "__main__":
    unittest.main()
