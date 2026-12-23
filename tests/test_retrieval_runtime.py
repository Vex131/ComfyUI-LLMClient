import math
import tempfile
import threading
import unittest
import time
import sys
import types
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path

from services.retrieval.cache import LRUCache
from services.retrieval.embeddings import EmbeddingEngine
from services.retrieval.models import ModelProfile, ModelRegistry, model_identity, installation_status, QUERY_PREFIX
from services.retrieval.reranking import RerankingEngine
from services.retrieval.runtime import ModelRuntime, resolve_device


class FakeTokenizer:
    def __call__(self, texts, *args, **kwargs):
        return {"input_ids": [[1] * len(text) for text in texts]}


class FakeEmbedding:
    tokenizer = FakeTokenizer()
    max_seq_length = 10

    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        return [[3, 4] for _ in texts]


class FakeReranker:
    tokenizer = FakeTokenizer()
    max_length = 10

    def predict(self, pairs, **kwargs):
        return [float(len(doc)) for _, doc in pairs]


class RuntimeTests(unittest.TestCase):
    def test_model_mutation_after_last_batch_cannot_publish_index(self):
        from services.retrieval.storage import RetrievalStore
        from services.retrieval.indexing import build_index
        import services.retrieval.indexing as indexing
        engine = EmbeddingEngine(self.registry, self.runtime, lambda *_: FakeEmbedding(), LRUCache())
        with tempfile.TemporaryDirectory() as directory:
            store = RetrievalStore(Path(directory, "index.sqlite3"))
            try:
                collection = store.create_collection("owner", "mutation")
                store.put_document("owner", collection, "source", ["hi apple"])
                vectors = indexing._vectors
                def mutate_after_inference(*args):
                    output = vectors(*args)
                    (self.path / "model.safetensors").write_bytes(b"changed-after-final-batch")
                    return output
                with patch.object(indexing, "_vectors", side_effect=mutate_after_inference), \
                        self.assertRaisesRegex(ValueError, "changed"), \
                        engine.session("embed") as session:
                    build_index(store, "owner", collection, session.embed, "embed", session.count,
                                max_tokens=session.max_tokens, model_revision=session.identity)
                self.assertIsNone(store.get_collection("owner", collection)["active_build"])
                self.assertEqual(store.list_builds("owner", collection)[0]["state"], "failed")
            finally:
                store.close()

    def test_pinned_session_hashes_weights_only_at_boundaries_and_detects_mutation(self):
        import services.retrieval.embeddings as embeddings
        (self.path / "model.safetensors").write_bytes(b"x" * (8 * 1024 * 1024))
        self.runtime = ModelRuntime(max_bytes=32 * 1024 * 1024)
        backend = FakeEmbedding()
        engine = EmbeddingEngine(self.registry, self.runtime, lambda *_: backend, LRUCache())
        with patch.object(embeddings, "model_identity", wraps=model_identity) as digest:
            with engine.session("embed") as session:
                for _ in range(40):
                    session.embed("embed", ["hi"])
            self.assertEqual(digest.call_count, 2)
        with self.assertRaisesRegex(ValueError, "changed"):
            with engine.session("embed") as session:
                (self.path / "model.safetensors").write_bytes(b"replacement")
                session.embed("embed", ["hi"])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        (self.path / "model.safetensors").write_bytes(b"abc")
        (self.path / "config.json").write_text("{}")
        (self.path / "tokenizer.json").write_text("{}")
        self.registry = ModelRegistry({})
        self.registry.register("embed", self.path, profile=ModelProfile("embed", "embedding",
                               "sentence-transformers", 2, 10))
        self.registry.register("rank", self.path, profile=ModelProfile("rank", "reranking",
                               "cross-encoder", max_tokens=10))
        self.runtime = ModelRuntime(max_bytes=1000)

    def test_embed_raw_validation_cache_and_identity(self):
        backend = FakeEmbedding()
        engine = EmbeddingEngine(self.registry, self.runtime, lambda *_: backend, LRUCache())
        result = engine.embed("embed", ["hi"])
        self.assertEqual(result["data"], [{"index": 0, "embedding": [0.6, 0.8]}])
        self.assertEqual(backend.calls[0][0], ["hi"])
        engine.embed("embed", ["hi"])
        self.assertEqual(len(backend.calls), 2)
        self.assertEqual(engine.cache.stats()["entries"], 0)
        engine.embed("embed", ["hi"], purpose="query")
        engine.embed("embed", ["hi"], purpose="query")
        self.assertEqual(len(backend.calls), 3)
        self.assertEqual(engine.cache.stats()["hits"], 1)
        with self.assertRaises(ValueError):
            engine.embed("embed", ["longer than limit"])
        with self.assertRaises(ValueError):
            engine.embed("embed", ["hi"], dimensions=1)
        before = model_identity(self.path)
        (self.path / "model.safetensors").write_bytes(b"xyz")
        self.assertNotEqual(before, model_identity(self.path))

    def test_invalid_vector_and_gpu_rejected(self):
        backend = FakeEmbedding()
        backend.encode = lambda *args, **kwargs: [[math.nan, 0]]
        engine = EmbeddingEngine(self.registry, self.runtime, lambda *_: backend, LRUCache())
        with self.assertRaises(ValueError):
            engine.embed("embed", ["hi"])
        with self.assertRaises(ValueError):
            engine.embed("embed", ["hi"], device="GPU")
        with self.assertRaises(ValueError):
            engine.embed(str(self.path), ["hi"])

    def test_reranking_sort_and_complete_scores(self):
        engine = RerankingEngine(self.registry, self.runtime, lambda *_: FakeReranker())
        result = engine.rerank("rank", "q", ["a", "abc", "ab"], top_n=2)
        self.assertEqual(result["results"], [{"index": 1, "relevance_score": 3.0},
                                              {"index": 2, "relevance_score": 2.0}])
        with self.assertRaises(ValueError):
            engine.rerank("rank", "q", ["abc"], top_n=0)

    def test_local_registration_and_token_count(self):
        engine = EmbeddingEngine(self.registry, self.runtime, lambda *_: FakeEmbedding(), LRUCache(),
                                 tokenizer_factory=lambda _: (FakeTokenizer(), 10))
        model = engine.register_local(self.path)
        self.assertEqual(engine.token_count(model, ["abc"]), {"counts": [3], "max_tokens": 10})
        self.assertEqual(engine.embed(model, ["abc"])["data"][0]["embedding"], [0.6, 0.8])

    def test_qwen_reranker_uses_prepared_backend_not_cross_encoder(self):
        self.registry.register("qwen", self.path, profile=ModelProfile(
            "qwen", "reranking", "qwen-reranker", max_tokens=10))

        class Qwen:
            max_length = 10
            def prepare(self, pairs):
                return [[1] * len(doc) for _, doc in pairs]
            def score_prepared(self, tokens):
                return [float(len(item)) for item in tokens]

        engine = RerankingEngine(self.registry, self.runtime, lambda *_: Qwen())
        self.assertEqual(engine.rerank("qwen", "q", ["a", "abc"])["results"][0]["index"], 1)

    def test_active_lease_survives_cancellation_until_worker_exits(self):
        entered, release, cancel = threading.Event(), threading.Event(), threading.Event()
        errors = []
        class Slow(FakeEmbedding):
            def encode(self, texts, **kwargs):
                entered.set()
                release.wait(5)
                return [[3, 4]]
        engine = EmbeddingEngine(self.registry, self.runtime, lambda *_: Slow(), LRUCache())
        def work():
            try:
                engine.embed("embed", ["hi"], cancel=cancel)
            except RuntimeError as exc:
                errors.append(str(exc))
        thread = threading.Thread(target=work)
        thread.start()
        try:
            self.assertTrue(entered.wait(5))
            cancel.set()
            self.assertEqual(self.runtime.stats()["active"], 1)
        finally:
            release.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(self.runtime.stats()["active"], 0)
        self.assertTrue(errors)

    def test_session_single_lease_and_settings_identity(self):
        loads = []
        engine = EmbeddingEngine(self.registry, self.runtime,
                                 lambda *_: (loads.append(1) or FakeEmbedding()), LRUCache())
        identity = engine.compatibility_identity("embed")
        with engine.session("embed") as session:
            self.assertEqual(session.identity, identity)
            self.assertEqual(session.count("abc"), 3)
            self.assertEqual(session.count("ab"), 2)
            self.assertEqual(session.embed("embed", ["abc"])["identity"], identity)
            self.assertEqual(session.max_tokens, 10)
            self.assertEqual(self.runtime.release()["busy"], 1)
        self.assertEqual(len(loads), 1)
        self.assertEqual(self.runtime.stats()["resident"], 0)
        old = self.registry.profiles["embed"]
        self.registry.profiles["embed"] = replace(old, pooling="different")
        self.assertNotEqual(engine.compatibility_identity("embed"), identity)

    def test_residency_admission_and_release(self):
        profile = self.registry.lookup("embed")
        runtime = ModelRuntime(max_bytes=1000, residency="resident", admission_timeout=0.03)
        started = threading.Event()
        failures = []
        with runtime.lease(("embed",), profile, "CPU", lambda *_: FakeEmbedding()):
            def attempt():
                started.set()
                try:
                    with runtime.lease(("other",), profile, "CPU", lambda *_: FakeEmbedding()):
                        pass
                except RuntimeError:
                    failures.append(True)
            thread = threading.Thread(target=attempt)
            thread.start()
            self.assertTrue(started.wait(1))
            thread.join(1)
            self.assertEqual(failures, [True])
            self.assertEqual(runtime.release(), {"released": 0, "busy": 1})
        self.assertEqual(runtime.stats()["resident"], 1)
        self.assertEqual(runtime.release(), {"released": 1, "busy": 0})
        idle = ModelRuntime(max_bytes=1000, residency="idle_timeout", idle_seconds=0.02)
        with idle.lease(("embed",), profile, "CPU", lambda *_: FakeEmbedding()):
            pass
        time.sleep(0.08)
        self.assertEqual(idle.stats()["resident"], 0)

    def test_numeric_batch_and_cache_ttl(self):
        backend = FakeEmbedding()
        engine = EmbeddingEngine(self.registry, self.runtime, lambda *_: backend, LRUCache(ttl_seconds=0.01))
        engine.embed("embed", ["x"] * 65, purpose="document")
        self.assertEqual([len(call[0]) for call in backend.calls], [32, 32, 1])
        self.assertEqual(engine.cache.stats()["entries"], 0)
        for value in (True, "3", math.nan, 0):
            backend.encode = lambda *args, v=value, **kwargs: [[v, 0]]
            with self.assertRaises(ValueError):
                engine.embed("embed", ["x"])
        backend.encode = lambda *args, **kwargs: [[3, 4]]
        engine.embed("embed", ["x"], purpose="query")
        time.sleep(0.03)
        self.assertEqual(engine.cache.stats()["entries"], 0)
        self.assertEqual(engine.cache.stats()["expired"], 1)
        with self.assertRaises(ValueError):
            engine.embed("embed", ["x"] * 257)

    def test_preset_local_detection_and_raw_query_prefix(self):
        path = self.path / "Qwen3-Embedding-0.6B"
        path.mkdir()
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (path / name).write_text("{}")
        class Qwen(FakeEmbedding):
            max_seq_length = 1000
            def encode(self, texts, **kwargs):
                self.calls.append((list(texts), kwargs))
                return [[1.0] * 1024 for _ in texts]
        backend = Qwen()
        engine = EmbeddingEngine(self.registry, ModelRuntime(max_bytes=10000),
                                 lambda *_: backend, LRUCache())
        model = engine.register_local(path)
        self.assertEqual(self.registry.lookup(model).backend, "qwen-embedding")
        engine.embed(model, ["hi"])
        engine.embed(model, ["hi"], purpose="query")
        self.assertEqual(backend.calls[0][0], ["hi"])
        self.assertEqual(backend.calls[1][0], [QUERY_PREFIX + "hi"])
        self.assertNotEqual(engine.compatibility_identity(model, dimensions=32),
                            engine.compatibility_identity(model))
        (path / "model.safetensors").unlink()
        self.assertFalse(installation_status(path))

    def test_gpu_device_and_cleanup_are_comfy_managed(self):
        calls = []
        comfy = types.ModuleType("comfy")
        management = types.ModuleType("comfy.model_management")
        management.get_torch_device = lambda: "mps"
        management.soft_empty_cache = lambda: calls.append("cleanup")
        comfy.model_management = management
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": management}):
            self.assertEqual(resolve_device("GPU"), "mps")
            runtime = ModelRuntime(max_bytes=1000, allow_gpu=True)
            with runtime.lease(("embed",), self.registry.lookup("embed"), "GPU", lambda *_: object()):
                self.assertEqual(runtime.release()["busy"], 1)
            self.assertEqual(calls, ["cleanup"])

    def test_sharded_installation_and_alias(self):
        registry = ModelRegistry()
        registry.register("qwen3-embedding-0.6b", self.path)
        self.assertEqual(registry.lookup("qwen3-embedding-0.6b").backend, "qwen-embedding")
        (self.path / "model.safetensors").unlink()
        (self.path / "model.safetensors.index.json").write_text('{"weight_map":{"x":"part.safetensors"}}')
        self.assertFalse(installation_status(self.path))
        (self.path / "part.safetensors").write_bytes(b"x")
        self.assertTrue(installation_status(self.path))


if __name__ == "__main__":
    unittest.main()
