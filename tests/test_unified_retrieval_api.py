"""Request-scoped API configuration, with synthetic inference only."""
import copy
import json
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase

from services.retrieval import provider
from services.retrieval import settings
from tests.test_retrieval_api import _load_api


class UnifiedExecutionHTTPTests(AioHTTPTestCase):
    async def get_application(self):
        self.api = _load_api()
        self.config = {
            "enabled": True, "models": ["embed", "rank"], "tokens": [],
            "auth_mode": "anonymous", "permissions": ["inference"],
            "operations": ["inference"],
        }
        patcher = patch.object(provider, "load_config", return_value=self.config)
        patcher.start()
        self.addCleanup(patcher.stop)
        routes = web.RouteTableDef()
        self.api.register_routes(routes)
        app = web.Application()
        app.add_routes(routes)
        return app

    async def test_embedding_config_is_scoped_and_forwarded(self):
        before = copy.deepcopy(self.config)
        calls = []

        class Engine:
            def embed(self, model, inputs, **kwargs):
                calls.append(kwargs)
                return {"model": model, "identity": "existing-space",
                        "data": [{"index": i, "embedding": [1., 0.]} for i in range(len(inputs))]}

        with patch.object(self.api, "_engines", return_value=(Engine(), None)), \
                patch.object(self.api, "_request_execution", return_value={"device": "CPU"}) as resolve, \
                patch.object(self.api.sqlite3, "connect", side_effect=AssertionError("database write")):
            response = await self.client.post("/llmclient/v1/embeddings", json={
                "model": "embed", "input": ["document"], "config": {"device": "CPU"}})
            self.assertEqual(response.status, 200, await response.text())
            self.assertEqual((await response.json())["identity"], "existing-space")
        self.assertEqual(calls[0]["config"], {"device": "CPU"})
        self.assertEqual(calls[0]["device"], "CPU")
        resolve.assert_called_once_with(self.config, "embed", "embedding", {"device": "CPU"})
        self.assertEqual(self.config, before)

    async def test_rerank_config_context_mapping_and_metadata(self):
        calls = []

        class Engine:
            def rerank(self, model, query, documents, **kwargs):
                calls.append((documents, kwargs))
                return {"model": model, "execution_identity": "resident-profile",
                        "identity": "score-with-context", "actual_precision": "bf16",
                        "results": [{"index": 1, "relevance_score": .9},
                                    {"index": 0, "relevance_score": .2}]}

        context = {"aliases": [{"entity": "Mara", "alias": "Lantern"}]}
        with patch.object(self.api, "_engines", return_value=(None, Engine())), \
                patch.object(self.api, "_request_execution", return_value={
                    "device": "GPU", "execution_profile": "approved-ranker", "precision": "bf16"}):
            response = await self.client.post("/llmclient/v1/rerank", json={
                "model": "rank", "query": "Who repaired the bridge?",
                "documents": ["original A", "original B"],
                "context": context, "config": {"execution_profile": "approved-ranker", "precision": "bf16"}})
            self.assertEqual(response.status, 200, await response.text())
            body = await response.json()
        self.assertEqual([row["index"] for row in body["results"]], [1, 0])
        self.assertEqual(body["execution_identity"], "resident-profile")
        self.assertEqual(calls[0][0], ["original A", "original B"])
        self.assertEqual(calls[0][1]["context"], context)
        self.assertEqual(calls[0][1]["config"]["precision"], "bf16")

    async def test_execution_schema_cannot_set_operator_fields(self):
        for config in (None, [], {"cuda_device": "cuda:0"}, {"path": "C:/private"},
                       {"allow_gpu": True}, {"precision": 16}, {"execution_profile": ""}):
            with self.subTest(config=config), patch.object(
                    self.api, "_inference", side_effect=AssertionError("inference started")):
                response = await self.client.post("/llmclient/v1/embeddings", json={
                    "model": "embed", "input": "text", "config": config})
                self.assertEqual(response.status, 400, await response.text())

    async def test_forbidden_profile_fails_not_fallback(self):
        with patch.object(self.api, "_request_execution", side_effect=ValueError("Forbidden")), \
                patch.object(self.api, "_engines", return_value=(object(), object())):
            for path, body in (
                ("embeddings", {"model": "embed", "input": "text"}),
                ("rerank", {"model": "rank", "query": "question", "documents": ["evidence"]}),
            ):
                response = await self.client.post("/llmclient/v1/" + path, json={
                    **body, "config": {"execution_profile": "forbidden"}})
                self.assertEqual(response.status, 400, await response.text())
        self.assertEqual(self.config["models"], ["embed", "rank"])

    async def test_duplicate_top_level_device_stays_invalid(self):
        response = await self.client.post("/llmclient/v1/rerank", json={
            "model": "rank", "query": "q", "documents": ["d"], "device": "CPU",
            "config": {"device": "CPU"}})
        self.assertEqual(response.status, 400)

    async def test_verification_is_named_bounded_and_not_administration(self):
        approved = {"verification": {"profiles": {"document-check": {"external_enabled": True}}}}
        result = {"status": "ok", "profile": "document-check",
                  "candidates": [{"index": 17, "classification": "supporting", "quotes": ["exact"]}],
                  "selected_indices": [17]}
        body = {"query": "information need", "candidates": [{"index": 17, "text": "exact evidence"}],
                "config": {"profile": "document-check", "max_candidates": 4}}
        with patch.object(settings, "load_settings", return_value=approved), \
                patch.object(self.api, "_verify_evidence", AsyncMock(return_value=result)) as verify:
            response = await self.client.post("/llmclient/v1/verify", json=body)
            self.assertEqual(response.status, 200, await response.text())
            self.assertEqual((await response.json())["selected_indices"], [17])
            self.assertEqual(verify.await_count, 1)
            for invalid in ({"model": {"base_url": "http://private", "model": "x"}},
                            {"profile": "unknown"}, {"profile": "document-check", "max_candidates": 33},
                            {"profile": "document-check", "model_config": {}}):
                response = await self.client.post("/llmclient/v1/verify", json={**body, "config": invalid})
                self.assertEqual(response.status, 400)
            self.assertEqual(verify.await_count, 1)
            response = await self.client.post("/llmclient/v1/admin/release", json={})
            self.assertEqual(response.status, 401)

    async def test_verification_failure_is_not_successful_empty_evidence(self):
        approved = {"verification": {"profiles": {"check": {"external_enabled": True}}}}
        with patch.object(settings, "load_settings", return_value=approved):
            for state, status in (("malformed", 502), ("failed", 503)):
                with patch.object(self.api, "_verify_evidence", AsyncMock(return_value={
                        "status": state, "candidates": [{"index": 0, "status": "unqualified"}],
                        "selected_indices": []})):
                    response = await self.client.post("/llmclient/v1/verify", json={
                        "query": "q", "candidates": ["d"], "config": {"profile": "check"}})
                    self.assertEqual(response.status, status)
                    self.assertEqual((await response.json())["status"], state)

    async def test_verification_handler_forwards_disconnect_signal(self):
        from aiohttp.test_utils import make_mocked_request
        transport = unittest.mock.Mock()
        transport.is_closing.return_value = False
        request = make_mocked_request("POST", "/llmclient/v1/verify", transport=transport)
        async def verify(query, candidates, options, cancel=None):
            self.assertFalse(cancel())
            transport.is_closing.return_value = True
            self.assertTrue(cancel())
            return {"status": "ok", "selected_indices": [], "candidates": []}
        with patch.object(self.api, "_admit", AsyncMock(return_value=(self.config, "owner"))), \
                patch.object(self.api, "_body", AsyncMock(return_value={
                    "query": "q", "candidates": [], "config": {"profile": "check"}})), \
                patch.object(self.api, "_verification_config", return_value={"profile": "check"}), \
                patch.object(self.api, "_verify_evidence", side_effect=verify):
            response = await self.api.verify_evidence(request)
        self.assertEqual(response.status, 200)

    def test_search_nested_conflicts_rejected_without_resolution(self):
        for body in (
            {"mode": "semantic", "config": {"retrieval": {"retrieval": "lexical"}}},
            {"limit": 3, "config": {"retrieval": {"top_k": 4}}},
            {"lexical_candidates": 2, "config": {"retrieval": {"lexical_candidates": 3}}},
            {"config": {"storage": "C:/private"}},
        ):
            with self.subTest(body=body), self.assertRaises(web.HTTPBadRequest):
                self.api._search_configuration(body)

    def test_search_shared_defaults_and_explicit_precedence(self):
        real = settings.load_settings()
        trusted = copy.deepcopy(real)
        trusted["retrieval"] = {"defaults": {"retrieval": "lexical", "candidate_count": 12, "top_k": 4}}
        with patch.object(settings, "load_settings", return_value=trusted):
            resolved = self.api._search_configuration({"query": "maintenance"})
            self.assertEqual(resolved["mode"], "lexical")
            self.assertEqual(resolved["limit"], 4)
            self.assertEqual(resolved["lexical_candidates"], 12)
            resolved = self.api._search_configuration({
                "query": "maintenance", "limit": 2,
                "config": {"retrieval": {"retrieval": "semantic", "candidate_count": 8}}})
            self.assertEqual(resolved["mode"], "semantic")
            self.assertEqual(resolved["limit"], 2)
            self.assertEqual(resolved["semantic_candidates"], 8)

    async def test_integrated_verification_shortlist_mapping_and_valid_empty(self):
        self.config.update(permissions=["inference", "collections"], operations=["inference", "collections"])
        trusted = copy.deepcopy(settings.load_settings())
        trusted["verification"] = {"profiles": {"check": {"external_enabled": True}}}
        rows = [{"id": 10 + i, "passage_id": "p" + str(i), "text": text,
                 "document_id": "d", "document_revision": "r", "start": 0, "end": len(text)}
                for i, text in enumerate(("context only", "supporting passage"))]
        assessed = {"status": "ok", "candidates": [
            {"index": 0, "classification": "contextual", "quotes": []},
            {"index": 1, "classification": "supporting", "quotes": ["supporting passage"]}],
            "selected_indices": [1]}
        body = {"query": "need", "mode": "lexical", "limit": 1,
                "config": {"verification": {"profile": "check", "max_candidates": 2}}}
        with patch.object(settings, "load_settings", return_value=trusted), \
                patch.object(self.api, "_search", side_effect=lambda *args: {"data": copy.deepcopy(rows)}) as search, \
                patch.object(self.api, "_finalize_verified", side_effect=lambda *args: args[-3]) as finalize, \
                patch.object(self.api, "_prepare_verification", side_effect=lambda query, candidates, options: (candidates, {})), \
                patch.object(self.api, "_verify_evidence", AsyncMock(side_effect=lambda *args, **kwargs: copy.deepcopy(assessed))) as verify:
            response = await self.client.post("/llmclient/v1/collections/fixture/search", json=body)
            self.assertEqual(response.status, 200, await response.text())
            result = await response.json()
            self.assertEqual([row["passage_id"] for row in result["data"]], ["p1"])
            self.assertEqual(result["verification"]["candidate_mapping"][1]["index"], 1)
            self.assertEqual(result["verification"]["candidate_mapping"][1]["passage_id"], "p1")
            self.assertEqual(search.call_args.args[-1]["limit"], 2)
            self.assertTrue(search.call_args.args[-1]["_primary_only"])
            self.assertEqual(finalize.call_args.args[-3][0]["verification"]["classification"], "supporting")
            self.assertEqual(finalize.call_args.args[-1][10]["classification"], "contextual")
            self.assertEqual(verify.call_args.args[1][1]["text"], "supporting passage")
            self.assertTrue(callable(verify.call_args.kwargs["cancel"]))
            assessed["selected_indices"] = []
            response = await self.client.post("/llmclient/v1/collections/fixture/search", json=body)
            self.assertEqual(response.status, 200, await response.text())
            self.assertEqual((await response.json())["data"], [])
            assessed["status"] = "failed"
            response = await self.client.post("/llmclient/v1/collections/fixture/search", json=body)
            self.assertEqual(response.status, 503)
            self.assertNotIn("data", await response.json())

    async def test_integrated_zero_covered_is_not_successful_rejection(self):
        self.config.update(permissions=["inference", "collections"], operations=["inference", "collections"])
        trusted = copy.deepcopy(settings.load_settings())
        trusted["verification"] = {"profiles": {"check": {
            "external_enabled": True, "model": {"base_url": "http://localhost:1234/v1", "model": "test"},
            "model_config": {}, "resource_policy": "operator_isolated", "max_context": 32768}}}
        body = {"query": "q", "mode": "lexical",
                "config": {"verification": {"profile": "check", "max_candidates": 2}}}
        rows = [{"id": 1, "text": "x" * 20000}]
        with patch.object(settings, "load_settings", return_value=trusted), \
                patch.object(self.api, "_search", return_value={"data": rows}) as search, \
                patch.object(self.api, "_finalize_verified") as finalize:
            response = await self.client.post("/llmclient/v1/collections/fixture/search", json=body)
            search.assert_called_once()
            self.assertEqual(response.status, 400, await response.text())
            self.assertIn("No verification candidates fit", await response.text())
            finalize.assert_not_called()

    async def test_integrated_partial_coverage_reports_omission(self):
        self.config.update(permissions=["inference", "collections"], operations=["inference", "collections"])
        trusted = copy.deepcopy(settings.load_settings())
        trusted["verification"] = {"profiles": {"check": {
            "external_enabled": True, "model": {"base_url": "http://localhost:1234/v1", "model": "test"},
            "model_config": {}, "resource_policy": "operator_isolated", "max_context": 32768}}}
        body = {"query": "q", "mode": "lexical",
                "config": {"verification": {"profile": "check", "max_candidates": 2}}}
        rows = [{"id": 1, "text": "a" * 16000}, {"id": 2, "text": "b" * 16000}]
        assessment = {"status": "ok", "selected_indices": [0], "candidates": [
            {"index": 0, "classification": "supporting", "quotes": ["a"]}]}
        with patch.object(settings, "load_settings", return_value=trusted), \
                patch.object(self.api, "_search", return_value={"data": rows}), \
                patch.object(self.api, "_finalize_verified", side_effect=lambda *args: args[-3]), \
                patch.object(self.api, "_verify_evidence", AsyncMock(return_value=assessment)) as verify:
            response = await self.client.post("/llmclient/v1/collections/fixture/search", json=body)
            self.assertEqual(response.status, 200, await response.text())
            result = await response.json()
            self.assertEqual([row["id"] for row in result["data"]], [1])
            self.assertEqual(len(verify.call_args.args[1]), 1)
            self.assertEqual(result["verification"]["coverage"], {
                "total_candidates": 2, "covered_candidates": 1, "omitted_candidates": 1,
                "limiting_reason": "context_budget"})

    def test_legacy_query_bounds_and_trusted_ceiling(self):
        result = self.api._search_configuration({
            "query": "q", "context_bytes": 0, "context_tokens": 0, "neighbors": 5,
            "lexical_candidates": 1000})
        self.assertEqual(result["context_bytes"], 0)
        self.assertEqual(result["neighbors"], 5)
        trusted = copy.deepcopy(settings.load_settings())
        trusted["retrieval"] = {"defaults": {"candidate_count": 8}, "limits": {"candidate_count": 16}}
        with patch.object(settings, "load_settings", return_value=trusted):
            with self.assertRaises(ValueError):
                self.api._search_configuration({"query": "q", "semantic_candidates": 17})
            resolved = self.api._search_configuration({"query": "q", "semantic_candidates": 12})
            self.assertEqual(resolved["semantic_candidates"], 12)
            self.assertEqual(resolved["lexical_candidates"], 8)

    def test_implicit_defaults_obey_operator_ceilings(self):
        trusted = copy.deepcopy(settings.load_settings())
        trusted["retrieval"] = {"limits": {"candidate_count": 7, "top_k": 2,
                                               "chunk_size": 64, "context_bytes": 100}}
        with patch.object(settings, "load_settings", return_value=trusted):
            resolved = settings.resolve_retrieval()
            self.assertEqual((resolved["top_k"], resolved["candidate_count"]), (2, 7))
            self.assertLess(resolved["chunk_overlap"], resolved["chunk_size"])
            body = self.api._search_configuration({"query": "q"})
            self.assertEqual((body["limit"], body["semantic_candidates"], body["context_bytes"]),
                             (2, 7, 100))
            with self.assertRaises(ValueError):
                settings._resolve_retrieval({}, {"defaults": {"top_k": 3}, "limits": {"top_k": 2}})

    def test_stage_candidate_controls_and_limits(self):
        trusted = copy.deepcopy(settings.load_settings())
        trusted["retrieval"] = {"limits": {"candidate_count": 100, "rerank_candidates": 12}}
        with patch.object(settings, "load_settings", return_value=trusted):
            body = self.api._search_configuration({
                "query": "q", "mode": "hybrid_rerank", "lexical_candidates": 9,
                "config": {"retrieval": {"candidate_count": 40, "semantic_candidates": 13,
                                          "rerank_candidates": 8}}})
            self.assertEqual((body["lexical_candidates"], body["semantic_candidates"],
                              body["rerank_candidates"]), (9, 13, 8))
            with self.assertRaises(ValueError):
                settings.resolve_retrieval({"rerank_candidates": 13})
            with self.assertRaises(ValueError):
                settings._resolve_retrieval({}, {"defaults": {"rerank_candidates": 13},
                                                  "limits": {"rerank_candidates": 12}})

    def test_omitted_token_ceiling_is_not_bypassed_for_lexical_search(self):
        trusted = copy.deepcopy(settings.load_settings())
        trusted["retrieval"] = {"limits": {"context_tokens": 0}}
        with patch.object(settings, "load_settings", return_value=trusted):
            resolved = self.api._search_configuration({"query": "q", "mode": "lexical"})
            self.assertEqual(resolved["context_bytes"], 0)
            trusted["retrieval"]["limits"]["context_tokens"] = 12
            with self.assertRaises(ValueError):
                self.api._search_configuration({"query": "q", "mode": "lexical"})
            resolved = self.api._search_configuration({"query": "q", "mode": "lexical", "model": "embed"})
            self.assertEqual(resolved["context_tokens"], 12)

    async def test_verification_shortlist_cannot_exceed_operator_candidate_limit(self):
        self.config.update(permissions=["inference", "collections"], operations=["inference", "collections"])
        trusted = copy.deepcopy(settings.load_settings())
        trusted["retrieval"] = {"limits": {"candidate_count": 3}}
        trusted["verification"] = {"profiles": {"check": {"external_enabled": True}}}
        with patch.object(settings, "load_settings", return_value=trusted), \
                patch.object(self.api, "_search", side_effect=AssertionError("search ran")):
            response = await self.client.post("/llmclient/v1/collections/fixture/search", json={
                "query": "q", "mode": "lexical", "config": {"verification": {
                    "profile": "check", "max_candidates": 4}}})
            self.assertEqual(response.status, 400)

    async def test_media_search_enforces_omitted_context_ceiling(self):
        self.config.update(permissions=["inference", "collections"], operations=["inference", "collections"])
        trusted = copy.deepcopy(settings.load_settings())
        trusted["retrieval"] = {"limits": {"context_bytes": 0}}
        with patch.object(settings, "load_settings", return_value=trusted), \
                patch.object(self.api, "_store_call", return_value={"id": "fixture"}), \
                patch.object(self.api, "_media_search", side_effect=AssertionError("media search ran")):
            response = await self.client.post("/llmclient/v1/collections/fixture/media-search", json={
                "queries": [{"model": "embed", "modality": "text", "input": "q"}]})
            self.assertEqual(response.status, 200, await response.text())
            self.assertEqual((await response.json())["data"], [])


if __name__ == "__main__":
    unittest.main()
