"""Native configuration regressions require no model weights or user data."""

import unittest
import tempfile
import asyncio
import threading
from pathlib import Path
from unittest.mock import patch

from services.retrieval.native import normalize_config, config_identity


class NativeConfigurationTests(unittest.TestCase):
    def test_native_load_reports_missing_model_and_unknown_execution_profile(self):
        from services.retrieval import native
        from services.retrieval.embeddings import EmbeddingEngine
        from services.retrieval.models import ModelRegistry
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            source.write_text("evidence", encoding="utf-8")
            model = Path(directory, "model")
            engine = EmbeddingEngine(registry=ModelRegistry({}))
            with patch.object(native, "embedding_engine", return_value=engine):
                config = {"embedding_model_path": str(model), "device": "CPU"}
                with self.assertRaisesRegex(ValueError, "Model directory not found"):
                    native.load_native_index(str(source), config)
                model.mkdir()
                for name in ("config.json", "tokenizer.json", "model.safetensors"):
                    (model / name).write_text("{}", encoding="utf-8")
                config["embedding_config"] = {"execution_profile": "missing-profile"}
                with self.assertRaisesRegex(ValueError, "Unknown execution profile"):
                    native.load_native_index(str(source), config)

    def test_legacy_defaults_are_ephemeral_semantic(self):
        config = normalize_config({"embedding_model_path": "local", "top_k": 5, "device": "CPU"})
        self.assertEqual(config["persistence"], {"persistence": "ephemeral"})
        self.assertEqual(config["retrieval"], {"retrieval": "semantic"})

    def test_invalid_limits_fail_before_extraction(self):
        for field, value in (("top_k", True), ("chunk_overlap", 800),
                             ("candidate_count", 201), ("neighbor_count", -1),
                             ("context_bytes", 0), ("device", "other")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                normalize_config({field: value})

    def test_persistence_requires_explicit_named_collection(self):
        with self.assertRaises(ValueError):
            normalize_config({"persistence": {"persistence": "collection"}})
        config = normalize_config({"persistence": {"persistence": "collection", "collection_name": "notes"}})
        self.assertEqual(config["persistence"]["collection_name"], "notes")

    def test_every_retrieval_setting_changes_identity(self):
        baseline = config_identity({})
        for changed in ({"retrieval": "lexical"}, {"chunk_size": 900},
                        {"context_bytes": 20000}, {"neighbor_count": 1},
                        {"persistence": "automatic"},
                        {"retrieval": {"retrieval": "hybrid_rerank", "reranking_model": "fixture"}}):
            self.assertNotEqual(config_identity(changed), baseline)


class FixtureEngine:
    def __init__(self):
        self.calls = []

    def register_local(self, path):
        return "fixture"

    def compatibility_identity(self, model, **kwargs):
        return "fixture-space-v1"

    def token_count(self, model, texts, **kwargs):
        return {"counts": [len(text) for text in texts], "max_tokens": 256}

    def embed(self, model, texts, **kwargs):
        self.calls.extend(texts)
        return {"identity": "fixture-space-v1",
                "data": [{"index": i, "embedding": [1., 0.] if "apple" in text else [0., 1.]}
                         for i, text in enumerate(texts)]}


class NativeCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_verifier_host_interrupt_is_translated_but_task_cancellation_is_preserved(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from services.retrieval import native

        class HostInterrupted(Exception):
            pass

        index = object.__new__(native.NativeIndex)
        index.config = {"verification": {"max_candidates": 1}}
        for host_interrupted in (False, True):
            with self.subTest(host_interrupted=host_interrupted):
                def interrupt():
                    if host_interrupted:
                        raise HostInterrupted()

                host = SimpleNamespace(throw_exception_if_processing_interrupted=interrupt)
                with patch.dict("sys.modules", {"comfy.model_management": host}), \
                        patch.object(index, "search_structured", return_value={}), \
                        patch.object(native, "verify_result", new=AsyncMock(side_effect=asyncio.CancelledError)):
                    expected = HostInterrupted if host_interrupted else asyncio.CancelledError
                    with self.assertRaises(expected):
                        await index.search_async("fixture", cancel=threading.Event())

    async def test_host_interrupt_uses_prompt_worker_exception_not_task_cancellation(self):
        from types import SimpleNamespace
        from services.retrieval import native

        class HostInterrupted(Exception):
            pass

        def interrupt():
            raise HostInterrupted()

        host = SimpleNamespace(throw_exception_if_processing_interrupted=interrupt)
        signal = threading.Event()
        signal.set()
        index = object.__new__(native.NativeIndex)
        with patch.dict("sys.modules", {"comfy.model_management": host}):
            with self.assertRaises(HostInterrupted):
                await native.load_native_index_async("fixture", {}, cancel=signal)
            with self.assertRaises(HostInterrupted):
                await index.search_async("fixture", cancel=signal)
            signal.clear()
            index.config = {}

            def stopped_worker(*args, **kwargs):
                signal.set()
                raise RuntimeError("cancelled")

            with patch.object(native, "load_native_index", side_effect=stopped_worker):
                with self.assertRaises(HostInterrupted):
                    await native.load_native_index_async("fixture", {}, cancel=signal)
            signal.clear()
            with patch.object(index, "search_structured", side_effect=stopped_worker):
                with self.assertRaises(HostInterrupted):
                    await index.search_async("fixture", cancel=signal)

    async def test_native_load_task_signals_running_worker_and_recovers(self):
        from services.retrieval import native
        started, release, finished = threading.Event(), threading.Event(), threading.Event()
        observed = []

        def load(path, config, *, cancel):
            started.set()
            try:
                if not release.wait(5):
                    raise RuntimeError("test worker timed out")
                observed.append(cancel())
                return object()
            finally:
                finished.set()

        with patch.object(native, "load_native_index", side_effect=load):
            task = asyncio.create_task(native.load_native_index_async("fixture", {}))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 5))
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertFalse(finished.is_set())
            finally:
                release.set()
                self.assertTrue(await asyncio.to_thread(finished.wait, 5))
        self.assertEqual(observed, [True])
        marker = object()
        with patch.object(native, "load_native_index", return_value=marker):
            self.assertIs(await native.load_native_index_async("fixture", {}), marker)

    async def test_native_build_cancellation_preserves_publication_and_retries(self):
        from services.retrieval import native
        from services.retrieval.storage import RetrievalStore
        stopped = threading.Event()

        class Engine(FixtureEngine):
            stop_after_forward = False

            def embed(self, *args, **kwargs):
                result = super().embed(*args, **kwargs)
                if self.stop_after_forward:
                    self.stop_after_forward = False
                    stopped.set()
                return result

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            source.write_text("apple original evidence", encoding="utf-8")
            database = Path(directory, "collections.sqlite3")
            config = {"device": "CPU", "persistence": "automatic"}
            engine = Engine()
            with patch.object(native, "storage_path", return_value=database):
                first = native.NativeIndex(str(source), config, engine)
                source.write_text("apple changed evidence", encoding="utf-8")
                engine.stop_after_forward = True
                with self.assertRaisesRegex(RuntimeError, "cancelled"):
                    native.NativeIndex(str(source), config, engine, cancel=stopped)
                store = RetrievalStore(database)
                try:
                    collection = store.get_collection(native._NATIVE_OWNER, first.collection_id)
                    self.assertEqual(collection["active_build"], first.build_id)
                    self.assertEqual(store.db.execute(
                        "SELECT state FROM builds WHERE id!=?", (first.build_id,)).fetchone()[0], "cancelled")
                finally:
                    store.close()
                stopped.clear()
                recovered = native.NativeIndex(str(source), config, engine, cancel=stopped)
                self.assertNotEqual(recovered.build_id, first.build_id)
                self.assertIn("changed", recovered.search_structured("apple")["results"][0]["text"])

    async def test_search_forwards_cancellation_to_embedding_tokenizer_and_reranker(self):
        from services.retrieval.native import NativeIndex
        observed = {}
        class Engine(FixtureEngine):
            registry = runtime = None
            def embed(self, model, texts, **kwargs):
                if kwargs.get("purpose") == "query":
                    observed["embed"] = kwargs.get("cancel")
                return super().embed(model, texts, **kwargs)
            def token_count(self, model, texts, **kwargs):
                observed["token_count"] = kwargs.get("cancel")
                return super().token_count(model, texts, **kwargs)
        class Ranker:
            def __init__(self, **kwargs):
                pass
            def rerank(self, model, query, texts, **kwargs):
                observed["rerank"] = kwargs.get("cancel")
                return {"results": [{"index": i, "relevance_score": 1.0}
                                    for i in range(len(texts))]}
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            source.write_text("apple evidence", encoding="utf-8")
            index = NativeIndex(str(source), {"device": "CPU", "retrieval": {
                "retrieval": "hybrid_rerank"}}, Engine())
            try:
                observed.clear()
                with patch("services.retrieval.reranking.RerankingEngine", Ranker):
                    result = await index.search_async("apple", cancel=threading.Event())
                self.assertTrue(result["results"])
                self.assertEqual(set(observed), {"embed", "token_count", "rerank"})
                self.assertTrue(all(callable(value) for value in observed.values()))
            finally:
                index._store.close()

    async def test_task_cancellation_signals_worker_without_interrupting_forward(self):
        from services.retrieval.native import NativeIndex
        index = NativeIndex.__new__(NativeIndex)
        index.config = normalize_config({"retrieval": "lexical"})
        started, release, finished = threading.Event(), threading.Event(), threading.Event()
        observed = []

        def worker(query, top_k, *, cancel):
            started.set()
            try:
                if not release.wait(5):
                    raise RuntimeError("test worker timed out")
                observed.append(cancel())
                return {"results": []}
            finally:
                finished.set()

        with patch.object(index, "search_structured", side_effect=worker):
            task = asyncio.create_task(index.search_async("q"))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 5))
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertFalse(finished.is_set())
            finally:
                release.set()
                self.assertTrue(await asyncio.to_thread(finished.wait, 5))
        self.assertEqual(observed, [True])

    async def test_worker_error_remains_actionable(self):
        from services.retrieval.native import NativeIndex
        index = NativeIndex.__new__(NativeIndex)
        index.config = normalize_config({"retrieval": "lexical"})
        with patch.object(index, "search_structured", side_effect=RuntimeError("model unavailable")):
            with self.assertRaisesRegex(RuntimeError, "model unavailable"):
                await index.search_async("q")

    async def test_search_cancellation_during_query_forward_drains_without_returning_results(self):
        from services.retrieval.native import NativeIndex
        started, release, finished = threading.Event(), threading.Event(), threading.Event()

        class BlockingEngine(FixtureEngine):
            def embed(self, model, texts, **kwargs):
                if kwargs.get("purpose") == "query":
                    self.query_cancel = kwargs.get("cancel")
                    started.set()
                    try:
                        if not release.wait(5):
                            raise RuntimeError("test worker timed out")
                        return super().embed(model, texts, **kwargs)
                    finally:
                        finished.set()
                return super().embed(model, texts, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            source.write_text("apple evidence", encoding="utf-8")
            engine = BlockingEngine()
            index = NativeIndex(str(source), {"retrieval": "semantic", "device": "CPU"}, engine)
            signal = threading.Event()
            try:
                task = asyncio.create_task(index.search_async("apple", cancel=signal))
                self.assertTrue(await asyncio.to_thread(started.wait, 5))
                signal.set()
                release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertTrue(await asyncio.to_thread(finished.wait, 5))
                self.assertTrue(callable(engine.query_cancel))
                self.assertTrue(engine.query_cancel())
            finally:
                release.set()
                if not finished.is_set():
                    await asyncio.to_thread(finished.wait, 5)
                index._store.close()

class NativeServiceTests(unittest.TestCase):
    def test_native_token_budget_excludes_whole_overbudget_passages(self):
        from services.retrieval.native import NativeIndex
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            source.write_text("apple evidence", encoding="utf-8")
            for mode in ("lexical", "semantic"):
                index = NativeIndex(str(source), {"retrieval": mode, "device": "CPU",
                                    "context_tokens": 1}, FixtureEngine())
                try:
                    self.assertEqual(index.search_structured("apple")["results"], [])
                finally:
                    index._store.close()

    def test_reranking_candidate_bounds_include_two_hundred(self):
        from services.retrieval.native import NativeIndex
        class Reranker:
            def __init__(self, **kwargs):
                pass
            def rerank(self, model, query, texts, top_n=None, **kwargs):
                return {"results": [{"index": i, "relevance_score": 1.0}
                                    for i in range(min(top_n, len(texts)))]}
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            source.write_text("apple evidence", encoding="utf-8")
            for count in (100, 101, 200):
                engine = FixtureEngine()
                engine.registry = None
                engine.runtime = None
                index = NativeIndex(str(source), {"device": "CPU", "candidate_count": count,
                                    "retrieval": {"retrieval": "hybrid_rerank"}}, engine)
                try:
                    with patch("services.retrieval.reranking.RerankingEngine", Reranker):
                        self.assertIn("apple", index.search_structured("apple")["results"][0]["text"])
                finally:
                    index._store.close()

    def test_old_collection_instance_never_mixes_new_build_provenance(self):
        from services.retrieval.native import NativeIndex
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            source.write_text("apple old evidence", encoding="utf-8")
            config = {"retrieval": "lexical", "device": "CPU", "neighbor_count": 1,
                      "persistence": {"persistence": "collection", "collection_name": "shared"}}
            Path(directory, "store").mkdir()
            with patch.dict("os.environ", {"COMFYUI_LLMCLIENT_RETRIEVAL_DIR": str(Path(directory, "store"))}):
                first = NativeIndex(str(source), config, FixtureEngine())
                source.write_text("apple new evidence", encoding="utf-8")
                second = NativeIndex(str(source), config, FixtureEngine())
                with self.assertRaisesRegex(RuntimeError, "ready"):
                    first.search_structured("apple")
                row = second.search_structured("apple")["results"][0]
                self.assertEqual(row["index_id"], second.build_id)
                self.assertEqual(row["text"], "apple new evidence")

    def test_explicit_persistence_restart_and_changed_source(self):
        from services.retrieval.native import NativeIndex
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            source.write_text("apple orchard\n\nbanana market", encoding="utf-8")
            engine = FixtureEngine()
            config = {"device": "CPU", "embedding_model_path": "fixture",
                      "persistence": {"persistence": "collection", "collection_name": "notes"}}
            Path(directory, "store").mkdir()
            with patch.dict("os.environ", {"COMFYUI_LLMCLIENT_RETRIEVAL_DIR": str(Path(directory, "store"))}):
                first = NativeIndex(str(source), config, engine)
                result = first.search_structured("apple", 2)
                self.assertTrue(result["index_ready"])
                self.assertIn("apple", result["results"][0]["text"])
                calls = len(engine.calls)
                resumed = NativeIndex(None, config, engine)
                self.assertEqual(resumed.build_id, first.build_id)
                self.assertEqual(len(engine.calls), calls)
                source.write_text("apple orchard revised", encoding="utf-8")
                changed = NativeIndex(str(source), config, engine)
                self.assertNotEqual(changed.build_id, first.build_id)
                self.assertEqual(changed.search_structured("apple")["results"][0]["text"],
                                 "apple orchard revised")

    def test_ephemeral_lexical_has_no_embedding_dependency_or_disk_storage(self):
        from services.retrieval.native import NativeIndex
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.md")
            source.write_text("# Orchard\n\napple and pear", encoding="utf-8")
            destination = Path(directory, "must-not-exist")
            engine = FixtureEngine()
            with patch.dict("os.environ", {"COMFYUI_LLMCLIENT_RETRIEVAL_DIR": str(destination)}):
                index = NativeIndex(str(source), {"retrieval": "lexical", "device": "CPU"}, engine)
                try:
                    rows = index.search_structured("pear", 5)
                    self.assertIn("pear", rows["results"][0]["text"])
                    self.assertEqual(engine.calls, [])
                    self.assertFalse(destination.exists())
                finally:
                    index._store.close()

    def test_output_budget_selects_whole_original_passages(self):
        from services.retrieval.native import NativeIndex
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            text = ("apple sentence. " * 80) + "\n\n" + ("banana sentence. " * 80)
            source.write_text(text, encoding="utf-8")
            text = source.read_bytes().decode("utf-8-sig")
            index = NativeIndex(str(source), {"retrieval": "lexical", "device": "CPU",
                                "chunk_size": 200, "chunk_overlap": 20,
                                "context_bytes": 256, "neighbor_count": 3}, FixtureEngine())
            try:
                result = index.search_structured("sentence", 3)
                self.assertLessEqual(len(result["results"]), 3)
                self.assertLessEqual(sum(len(row["text"].encode()) for row in result["results"]), 256)
                for row in result["results"]:
                    self.assertEqual(text[row["start"]:row["end"]], row["text"])
            finally:
                index._store.close()
