"""External verified selection against real disposable SQLite storage."""
import sys
import importlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase

from services.retrieval import indexing, settings, storage
from tests.test_retrieval_api import _load_api

search = importlib.import_module("services.retrieval.search")

class ExternalFinalSelectionTests(AioHTTPTestCase):
    async def get_application(self):
        self.api = _load_api()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "retrieval.sqlite3"
        self.config = {"enabled": True, "models": ["fixture"], "tokens": []}
        for patcher in (
            mock.patch.object(self.api, "_authenticate", return_value=(self.config, "alice")),
            mock.patch.object(self.api, "_data_path", return_value=self.path),
            mock.patch.dict(sys.modules, {
                "_retrieval_api_test.services.retrieval.storage": storage,
                "_retrieval_api_test.services.retrieval.indexing": indexing,
                "_retrieval_api_test.services.retrieval.search": search,
            }),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        store = storage.RetrievalStore(self.path)
        try:
            self.collection = store.create_collection("alice", "fixture")
            store.put_document("alice", self.collection, "source", [
                "apple first\n\napple second\n\nunassessed context"])
            indexing.build_index(
                store, "alice", self.collection,
                lambda model, texts, **kwargs: {"identity": "revision", "data": [
                    {"embedding": [1.0]} for _ in texts]},
                "fixture", lambda text: len(text.split()), max_tokens=3,
                overlap_chars=0, model_revision="revision")
        finally:
            store.close()
        routes = web.RouteTableDef()
        self.api.register_routes(routes)
        app = web.Application()
        app.add_routes(routes)
        return app

    async def test_verified_primaries_and_independently_assessed_neighbor(self):
        class Engine:
            def embed(self, *args, **kwargs):
                raise AssertionError("lexical search must not embed")

        policy = settings.load_settings()
        policy["verification"] = {"profiles": {"check": {
            "resource_policy": "operator_isolated", "max_context": 16384,
            "external_enabled": True, "model": {"base_url": "http://fixture", "model": "fixture"},
            "model_config": {"max_output_tokens": 64}}}}

        async def classify(query, candidates, options, cancel=None):
            rows = [{"index": item["index"], "status": "verified",
                     "classification": "supporting" if "first" in item["text"] else "contextual",
                     "quotes": []} for item in candidates]
            return {"status": "ok", "candidates": rows,
                    "selected_indices": [row["index"] for row in rows
                                         if row["classification"] == "supporting"]}

        with mock.patch.object(settings, "load_settings", return_value=policy), \
                mock.patch.object(self.api, "_engines", return_value=(Engine(), None)), \
                mock.patch.object(self.api, "_verify_evidence", side_effect=classify):
            response = await self.client.post(
                "/llmclient/v1/collections/" + self.collection + "/search", json={
                    "query": "apple", "mode": "lexical", "limit": 1, "neighbors": 1,
                    "context_bytes": 1000, "config": {"verification": {
                        "profile": "check", "max_candidates": 5}}})
            self.assertEqual(response.status, 200, await response.text())
            result = await response.json()
        self.assertEqual(result["data"][0]["text"].strip(), "apple first")
        self.assertEqual(result["data"][0]["evidence_role"], "primary")
        neighbor = result["data"][0]["neighbors"][0]
        self.assertEqual(neighbor["text"].strip(), "apple second")
        self.assertEqual(neighbor["evidence_role"], "context")
        self.assertEqual(neighbor["verification"]["classification"], "contextual")
        self.assertTrue(neighbor["independently_assessed"])
        self.assertEqual(result["verification"]["coverage"]["covered_candidates"], 2)


if __name__ == "__main__":
    unittest.main()
