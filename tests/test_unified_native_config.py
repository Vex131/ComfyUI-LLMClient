"""Native retrieval configuration and asynchronous verification regressions."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

from services.retrieval.native import NativeIndex, configured_adapter, normalize_config
from services.retrieval import settings
from tests.test_retrieval_native import FixtureEngine


class ConfigEngine(FixtureEngine):
    def __init__(self):
        super().__init__()
        self.options = []

    def compatibility_identity(self, model, **kwargs):
        self.options.append(("identity", kwargs))
        return super().compatibility_identity(model, **kwargs)

    def token_count(self, model, texts, **kwargs):
        self.options.append(("count", kwargs))
        return super().token_count(model, texts, **kwargs)

    def embed(self, model, texts, **kwargs):
        self.options.append(("embed", kwargs))
        return super().embed(model, texts, **kwargs)


class NativeControlsTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_unverified_results_preserve_expanded_neighbors(self):
        index = NativeIndex.__new__(NativeIndex)
        index.config = {"neighbor_count": 1}
        primary = {"id": 1, "text": "primary", "expanded": False}
        neighbor = {"id": 2, "text": "nearby context", "expanded": True}
        def search(query, top_k, *, cancel):
            self.assertTrue(callable(cancel))
            self.assertFalse(cancel())
            return {"results": [primary, neighbor]}
        index.search_structured = search
        result = await index.search_async("query", top_k=1)
        self.assertEqual(result["results"], [primary, neighbor])

    async def test_media_verification_rejects_unverified_media(self):
        from services.retrieval.native_media import NativeMediaIndex
        index = NativeMediaIndex.__new__(NativeMediaIndex)
        index.config = {"verification": {"profile": "check"}}
        with patch("services.documents.run_cpu_task", AsyncMock(
                return_value={"results": [], "media": [{"kind": "image"}]})):
            with self.assertRaisesRegex(ValueError, "media evidence"):
                await index.search_async("apple", intent="image")

    async def test_real_index_controls_and_verification(self):
        config = {"device": "CPU", "embedding_config": {"execution_profile": "fixture"},
                  "relevance_threshold": 0.5, "exact_phrase": True}
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            source.write_text("apple evidence", encoding="utf-8")
            engine = ConfigEngine()
            index = NativeIndex(str(source), config, engine)
            try:
                self.assertEqual(index.search_structured("orange")["results"], [])
                self.assertEqual(len(index.search_structured("apple")["results"]), 1)
                for operation in ("identity", "count", "embed"):
                    self.assertTrue(any(name == operation and opts.get("config") == config["embedding_config"]
                                        for name, opts in engine.options))
                before = len(engine.calls)
                trusted = settings.load_settings()
                trusted["verification"] = {"profiles": {"check": {
                    "resource_policy": "operator_isolated", "max_context": 8192,
                    "model": {"base_url": "http://127.0.0.1:9999/v1", "model": "fixture"},
                    "model_config": {"max_output_tokens": 512},
                }}}
                with patch.object(settings, "load_settings", return_value=trusted):
                    adapter = configured_adapter(index, {**config, "verification": {"profile": "check"}})
                self.assertEqual(len(engine.calls), before)
                verified = {"status": "ok", "profile": "check", "candidates": [
                    {"index": 0, "classification": "supporting", "status": "verified", "quotes": []}],
                    "selected_indices": [0]}
                with patch.object(settings, "load_settings", return_value=trusted), \
                        patch("services.retrieval.verification.verify", AsyncMock(return_value=verified)):
                    result = await adapter.search_async("apple", 1)
                self.assertEqual(result["results"][0]["verification"]["classification"], "supporting")
                verified["selected_indices"] = []
                with patch.object(settings, "load_settings", return_value=trusted), \
                        patch("services.retrieval.verification.verify", AsyncMock(return_value=verified)):
                    self.assertEqual((await adapter.search_async("apple", 1))["results"], [])
                verified["status"] = "failed"
                with patch.object(settings, "load_settings", return_value=trusted), \
                        patch("services.retrieval.verification.verify", AsyncMock(return_value=verified)):
                    with self.assertRaisesRegex(RuntimeError, "verification failed"):
                        await adapter.search_async("apple", 1)
            finally:
                index._store.close()

    def test_invalid_threshold_and_legacy_defaults(self):
        self.assertEqual(normalize_config({"device": "CPU", "top_k": 5,
                                           "embedding_model_path": "local"})["retrieval"]["retrieval"], "semantic")
        for config in ({"relevance_threshold": float("nan")},
                       {"retrieval": "lexical", "relevance_threshold": 0.0},
                       {"exact_phrase": "true"}):
            with self.assertRaises(ValueError):
                normalize_config(config)

    def test_reranker_device_and_profile_are_forwarded(self):
        calls = []
        class Reranker:
            def __init__(self, **kwargs):
                pass
            def rerank(self, model, query, texts, **kwargs):
                calls.append(kwargs)
                return {"results": [{"index": i, "relevance_score": 1.0}
                                    for i in range(len(texts))]}
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            source.write_text("apple evidence", encoding="utf-8")
            engine = FixtureEngine()
            engine.registry = engine.runtime = None
            config = {"device": "CPU", "retrieval": {"retrieval": "hybrid_rerank",
                       "reranking_device": "model-default", "reranking_execution_profile": "rank"}}
            index = NativeIndex(str(source), config, engine)
            try:
                with patch("services.retrieval.reranking.RerankingEngine", Reranker):
                    index.search_structured("apple")
                self.assertIsNone(calls[0]["device"])
                self.assertEqual(calls[0]["config"], {"execution_profile": "rank"})
            finally:
                index._store.close()
