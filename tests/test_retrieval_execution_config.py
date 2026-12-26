import json
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from services.retrieval.cache import LRUCache
from services.retrieval.embeddings import EmbeddingEngine
from services.retrieval.models import MODEL_PROFILES, ModelProfile, ModelRegistry
from services.retrieval.reranking import RerankingEngine
from services.retrieval.runtime import ModelRuntime
from services.retrieval.settings import resolve_execution
from tests.test_retrieval_runtime import FakeEmbedding, FakeReranker


class ExecutionConfigTests(unittest.TestCase):
    def test_operator_restriction_error_identifies_field_and_values(self):
        from services.retrieval.settings import validate_settings_document
        with self.assertRaisesRegex(ValueError, r"device.*GPU.*CPU"):
            validate_settings_document({"runtime": {
                "execution_defaults": {"device": "GPU"},
                "model_overrides": {"embed": {"device": "CPU"}}}})
        runtime = {"execution_defaults": {}, "model_defaults": {}, "execution_profiles": {},
                   "model_overrides": {"embed": {"device": "CPU"}},
                   "external_execution_profiles": [], "allow_gpu": True}
        with patch("services.retrieval.settings.load_settings", return_value={"runtime": runtime}):
            with self.assertRaisesRegex(ValueError, r"device.*GPU.*CPU"):
                resolve_execution("embed", "embedding", {"device": "GPU"})

    def test_external_gpu_requires_physical_pin_even_when_queue_is_idle(self):
        runtime = {
            "execution_defaults": {}, "model_defaults": {}, "execution_profiles": {},
            "model_overrides": {}, "external_execution_profiles": [], "allow_gpu": True,
        }
        with patch("services.retrieval.settings.load_settings", return_value={"runtime": runtime}), \
                patch("services.retrieval.provider.external_device", return_value="GPU"):
            with self.assertRaisesRegex(ValueError, "pinned physical route"):
                resolve_execution("embed", "embedding", {"device": "GPU"}, external=True,
                                  provider_config={"models": ["embed"]})

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name, data in (("config.json", "{}"), ("tokenizer.json", "{}"), ("model.safetensors", "abc")):
            (self.root / name).write_text(data, encoding="utf-8")
        self.registry = ModelRegistry({})
        self.registry.register("embed", self.root, profile=ModelProfile(
            "embed", "embedding", "sentence-transformers", 2, 10))
        self.registry.register("rank", self.root, profile=ModelProfile(
            "rank", "reranking", "cross-encoder", max_tokens=10))
        self.settings = self.root / "settings.json"
        self.settings.write_text(json.dumps({"runtime": {"execution_profiles": {
            "gpu-a": {"device": "GPU", "cuda_device": "cuda:1", "expected_gpu_uuid": "GPU-abc"},
            "gpu-b": {"device": "GPU", "cuda_device": "cuda:2", "expected_gpu_uuid": "GPU-def"},
        }}}), encoding="utf-8")
        self.env = patch.dict(os.environ, {"COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS": str(self.settings)})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_embedding_profile_pin_and_resident_reuse(self):
        runtime = ModelRuntime(max_bytes=10000, allow_gpu=True, residency="resident")
        loads = []
        engine = EmbeddingEngine(self.registry, runtime,
                                 lambda *_: loads.append(1) or FakeEmbedding(), LRUCache())
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(
            get_device_properties=lambda device: types.SimpleNamespace(
                uuid={"cuda:1": "abc", "cuda:2": "def"}[device])))
        with patch.dict(sys.modules, {"torch": torch}):
            base = engine.compatibility_identity("embed")
            first = engine.embed("embed", ["hi"], device="GPU", config={"execution_profile": "gpu-a"})
            engine.embed("embed", ["hi"], device="GPU", config={"execution_profile": "gpu-a"})
            second = engine.embed("embed", ["hi"], device="GPU", config={"execution_profile": "gpu-b"})
            self.assertEqual(first["identity"], base)
            self.assertEqual(second["identity"], base)
            self.assertEqual(first["device"], "cuda:1")
            self.assertEqual(second["device"], "cuda:2")
            self.assertEqual(len(loads), 2)
            torch.cuda.get_device_properties = lambda _: types.SimpleNamespace(uuid="wrong")
            with self.assertRaisesRegex(RuntimeError, "UUID"):
                engine.embed("embed", ["hi"], device="GPU", config={"execution_profile": "gpu-a"})

    def test_embedding_default_loader_receives_pinned_physical_device(self):
        runtime = ModelRuntime(max_bytes=10000, allow_gpu=True, residency="resident")
        routes = []
        def loader(profile, device, actual_device=None):
            routes.append((device, actual_device))
            return FakeEmbedding()
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(
            get_device_properties=lambda _: types.SimpleNamespace(uuid="abc")))
        with patch("services.retrieval.embeddings._load", loader), patch.dict(sys.modules, {"torch": torch}):
            engine = EmbeddingEngine(self.registry, runtime, cache=LRUCache())
            engine.embed("embed", ["hi"], device="GPU", config={"execution_profile": "gpu-a"})
        self.assertEqual(routes, [("GPU", "cuda:1")])

    def test_cross_encoder_context_is_not_silently_ignored(self):
        engine = RerankingEngine(self.registry, ModelRuntime(max_bytes=10000), lambda *_: FakeReranker())
        with self.assertRaisesRegex(ValueError, "context"):
            engine.rerank("rank", "q", ["a"], context={"alias": "x"})

    def test_qwen_context_changes_scoring_not_residency(self):
        self.registry.register("qwen", self.root, profile=ModelProfile(
            "qwen", "reranking", "qwen-reranker", max_tokens=100))
        class Backend:
            max_length = 100
            actual_precision = "fp32"
            def __init__(self):
                self.instructions = []
            def prepare(self, pairs, instruction=None):
                self.instructions.append(instruction)
                return [[1, 2] for _ in pairs]
            def score_prepared(self, tokens):
                return [float("alias" in self.instructions[-1])] * len(tokens)
        backend = Backend()
        loads = []
        runtime = ModelRuntime(max_bytes=10000, residency="resident")
        engine = RerankingEngine(self.registry, runtime, lambda *_: loads.append(1) or backend)
        with patch("services.retrieval.reranking.importlib.metadata.version", return_value="1"):
            first = engine.rerank("qwen", "q", ["a"], context={"alias": "one"}, config={})
            second = engine.rerank("qwen", "q", ["a"], context={"alias": "two"}, config={})
        self.assertNotEqual(first["identity"], second["identity"])
        self.assertEqual(first["execution_identity"], second["execution_identity"])
        self.assertIsNotNone(first["execution_identity"])
        self.assertEqual(len(loads), 1)
        self.assertIn("Non-authoritative caller context", backend.instructions[0])
        self.assertEqual(first["results"][0]["index"], 0)
        with self.assertRaises(ValueError):
            engine.rerank("qwen", "q", ["a"], context={"invalid": float("nan")})

    def test_external_gpu_requires_allowlist_exclusive_and_empty_queue(self):
        config = {"models": ["embed"]}
        request = {"execution_profile": "gpu-a"}
        with self.assertRaises(ValueError):
            resolve_execution("embed", "embedding", request, external=True, provider_config=config)
        value = json.loads(self.settings.read_text(encoding="utf-8"))
        value["runtime"]["external_gpu_models"] = ["embed"]
        value["runtime"]["external_gpu_mode"] = "operator_exclusive"
        value["runtime"]["external_execution_profiles"] = ["gpu-a"]
        self.settings.write_text(json.dumps(value), encoding="utf-8")
        queue = types.SimpleNamespace(get_current_queue=lambda: ([], []))
        server = types.SimpleNamespace(PromptServer=types.SimpleNamespace(
            instance=types.SimpleNamespace(prompt_queue=queue)))
        with patch.dict(sys.modules, {"server": server}):
            result = resolve_execution("embed", "embedding", request, external=True, provider_config=config)
            self.assertEqual(result["device"], "GPU")
            queue.get_current_queue = lambda: ([1], [])
            with self.assertRaises(RuntimeError):
                resolve_execution("embed", "embedding", request, external=True, provider_config=config)

    def test_local_registered_preset_keeps_legacy_id_and_shares_residency(self):
        directory = self.root / "all-MiniLM-L6-v2"
        directory.mkdir()
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (directory / name).write_bytes((self.root / name).read_bytes())
        canonical = "sentence-transformers/all-MiniLM-L6-v2"
        self.registry.register(canonical, directory, profile=MODEL_PROFILES[canonical])
        class Backend(FakeEmbedding):
            def encode(self, texts, **kwargs):
                return [[3, 4] + [0] * 382 for _ in texts]
        loads = []
        runtime = ModelRuntime(max_bytes=10000, residency="resident")
        factory = lambda *_: loads.append(1) or Backend()
        native = EmbeddingEngine(self.registry, runtime, factory, LRUCache())
        api = EmbeddingEngine(self.registry, runtime, factory, LRUCache())
        local = native.register_local(directory)
        expected = "local:" + hashlib.sha256(str(directory.resolve()).encode()).hexdigest()
        self.assertEqual(local, expected)
        first = native.embed(local, ["hi"])
        second = api.embed(canonical, ["hi"])
        self.assertEqual(first["identity"], second["identity"])
        self.assertEqual(len(loads), 1)

    def test_native_ready_build_keeps_legacy_local_id(self):
        from services.retrieval.native import NativeIndex, _NATIVE_OWNER
        from services.retrieval.storage import RetrievalStore
        directory = self.root / "all-MiniLM-L6-v2"
        directory.mkdir()
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (directory / name).write_bytes((self.root / name).read_bytes())
        engine = EmbeddingEngine(self.registry, ModelRuntime(max_bytes=10000),
                                 lambda *_: self.fail("ready build must not load a model"), LRUCache())
        local = engine.register_local(directory)
        revision = engine.compatibility_identity(local, device="CPU", config={})
        store = RetrievalStore(str(self.root / "old-build.sqlite3"))
        self.addCleanup(store.close)
        collection = store.create_collection(_NATIVE_OWNER, "old")
        identity = [local, None, 256, 0, "native-structure-v1", revision, 800, 150]
        with store.transaction():
            store.db.execute("INSERT INTO builds(id,collection_id,revision,identity,state,fingerprint) VALUES(?,?,?,?,?,?)",
                             ("ready", collection, 0, json.dumps(identity), "ready", revision))
            store.db.execute("UPDATE collections SET active_build=? WHERE id=?", ("ready", collection))
        index = NativeIndex.__new__(NativeIndex)
        index.mode, index.model_id, index.device, index.engine = "semantic", local, "CPU", engine
        index.collection_id = collection
        index.config = {"chunk_size": 800, "chunk_overlap": 150}
        index._build(store)
        self.assertEqual(index.build_id, "ready")

    def test_alias_uses_canonical_model_defaults(self):
        value = json.loads(self.settings.read_text(encoding="utf-8"))
        value["runtime"]["model_defaults"] = {
            "sentence-transformers/all-MiniLM-L6-v2": {"execution_profile": "gpu-a"}}
        self.settings.write_text(json.dumps(value), encoding="utf-8")
        self.assertEqual(resolve_execution("all-MiniLM-L6-v2", "embedding")["execution_profile"], "gpu-a")

    def test_reranker_resolves_device_and_reuses_equivalent_profiles(self):
        value = json.loads(self.settings.read_text(encoding="utf-8"))
        value["runtime"]["execution_profiles"]["gpu-copy"] = dict(value["runtime"]["execution_profiles"]["gpu-a"])
        self.settings.write_text(json.dumps(value), encoding="utf-8")
        runtime = ModelRuntime(max_bytes=10000, allow_gpu=True, residency="resident")
        loads = []
        engine = RerankingEngine(self.registry, runtime, lambda *_: loads.append(1) or FakeReranker())
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(
            get_device_properties=lambda _: types.SimpleNamespace(uuid="abc")))
        with patch.dict(sys.modules, {"torch": torch}), patch.object(
                runtime, "gpu_memory", return_value={"name": "fake", "uuid": "GPU-abc", "free_bytes": 2**40}):
            first = engine.rerank("rank", "q", ["abc"], device=None, config={"execution_profile": "gpu-a"})
            second = engine.rerank("rank", "q", ["abc"], config={"execution_profile": "gpu-copy"})
            self.assertEqual(first["requested_device"], "GPU")
            self.assertEqual(first["device"], "cuda:1")
            self.assertEqual(second["requested_device"], "GPU")
            self.assertEqual(len(loads), 1)
            self.assertEqual(engine.preload("rank", config={"execution_profile": "gpu-copy"})["device"], "cuda:1")
            self.assertEqual(len(loads), 1)
            with self.assertRaises(ValueError):
                engine.rerank("rank", "q", ["abc"], device="CPU", config={"execution_profile": "gpu-a"})
            with self.assertRaises(ValueError):
                engine.rerank("rank", "q", ["abc"], precision="fp32", config={"precision": "fp16"})

    def test_embedding_cpu_profile_reuses_unnamed_and_conflicts_fail(self):
        value = json.loads(self.settings.read_text(encoding="utf-8"))
        value["runtime"]["execution_profiles"]["cpu"] = {"device": "CPU"}
        self.settings.write_text(json.dumps(value), encoding="utf-8")
        loads = []
        engine = EmbeddingEngine(self.registry, ModelRuntime(max_bytes=10000, residency="resident"),
                                 lambda *_: loads.append(1) or FakeEmbedding(), LRUCache())
        identity = engine.embed("embed", ["hi"])["identity"]
        self.assertEqual(engine.embed("embed", ["hi"], config={"execution_profile": "cpu"})["identity"], identity)
        self.assertEqual(len(loads), 1)
        with self.assertRaises(ValueError):
            engine.embed("embed", ["hi"], device="GPU", config={"device": "CPU"})

    def test_default_gpu_profile_does_not_restrict_explicit_cpu(self):
        value = json.loads(self.settings.read_text(encoding="utf-8"))
        value["runtime"]["execution_profiles"]["gpu-a"]["precision"] = "bf16"
        value["runtime"]["model_defaults"] = {"rank": {"execution_profile": "gpu-a"}}
        self.settings.write_text(json.dumps(value), encoding="utf-8")
        cpu = resolve_execution("rank", "reranking", {"device": "CPU"})
        self.assertEqual(cpu, {"device": "CPU", "precision": "model-default"})
        with self.assertRaises(ValueError):
            resolve_execution("rank", "reranking", {"device": "CPU", "execution_profile": "gpu-a"})
        with self.assertRaises(ValueError):
            resolve_execution("rank", "reranking", {"precision": "fp32"})


if __name__ == "__main__":
    unittest.main()
