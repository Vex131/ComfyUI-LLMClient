import json
import os
import tempfile
import unittest
import types
import sys
import threading
from pathlib import Path
from unittest.mock import patch

from services.retrieval.cache import LRUCache
from services.retrieval.embeddings import EmbeddingEngine
from services.retrieval.models import (ModelProfile, ModelRegistry, cached_model_identity,
                                       invalidate_model_identity, model_identity)
from services.retrieval.provider import external_device, validate_config
from services.retrieval.runtime import ModelRuntime
from services.retrieval.reranking import RerankingEngine
from services.retrieval.settings import load_settings
from tests.test_retrieval_runtime import FakeEmbedding, FakeTokenizer


class RuntimeUpgradeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (self.root / name).write_text("abc" if name.endswith(".safetensors") else "{}")
        self.registry = ModelRegistry({})
        self.profile = self.registry.register("embed", self.root, profile=ModelProfile(
            "embed", "embedding", "sentence-transformers", 2, 10))
        self.addCleanup(invalidate_model_identity)

    def test_settings_and_external_gpu_require_explicit_exclusivity(self):
        settings = self.root / "settings.json"
        config = {"enabled": True, "models": ["embed"], "tokens": [
            {"owner": "a", "secret_ref": "retrieval.a", "permissions": ["admin"]}]}
        validate_config(config)
        with patch.dict(os.environ, {"COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS": str(settings)}):
            settings.write_text(json.dumps({"runtime": {"external_gpu_models": ["embed"]}}))
            with self.assertRaisesRegex(ValueError, "operator-exclusive"):
                external_device(config, "embed")
            settings.write_text(json.dumps({"runtime": {"external_gpu_models": ["embed"],
                                                       "external_gpu_mode": "operator_exclusive"}}))
            self.assertEqual(external_device(config, "embed", admit=False), "GPU")
            queue = types.SimpleNamespace(get_current_queue=lambda: ([], []))
            server = types.SimpleNamespace(PromptServer=types.SimpleNamespace(
                instance=types.SimpleNamespace(prompt_queue=queue)))
            with patch.dict(sys.modules, {"server": server}):
                self.assertEqual(external_device(config, "embed"), "GPU")
                queue.get_current_queue = lambda: (["running-fixture"], [])
                with self.assertRaisesRegex(RuntimeError, "queued or running"):
                    external_device(config, "embed")
                queue.get_current_queue = lambda: ([], ["queued-fixture"])
                with self.assertRaises(RuntimeError):
                    external_device(config, "embed")
            self.assertEqual(load_settings()["runtime"]["identity_policy"], "strict")
            settings.write_text('{"runtime":{"allow_gpu":"yes"}}')
            with self.assertRaises(ValueError):
                load_settings()

    def test_metadata_identity_cache_detects_changes_and_explicit_invalidation(self):
        with patch("services.retrieval.models.model_identity", wraps=model_identity) as digest:
            original = cached_model_identity(self.root, "metadata")
            self.assertEqual(cached_model_identity(self.root, "metadata"), original)
            self.assertEqual(digest.call_count, 1)
            (self.root / "model.safetensors").write_text("new")
            self.assertNotEqual(cached_model_identity(self.root, "metadata"), original)
            self.assertEqual(digest.call_count, 2)
            invalidate_model_identity(self.root)
            cached_model_identity(self.root, "metadata")
            self.assertEqual(digest.call_count, 3)
            cached_model_identity(self.root, "strict")
            self.assertEqual(digest.call_count, 4)

    def test_query_hit_avoids_lease_and_tokenization(self):
        backend = FakeEmbedding()
        runtime = ModelRuntime(max_bytes=1000)
        engine = EmbeddingEngine(self.registry, runtime, lambda *_: backend, LRUCache())
        first = engine.embed("embed", ["hi"], purpose="query")
        with patch.object(runtime, "lease", side_effect=AssertionError("leased")), \
                patch.object(backend.tokenizer, "__call__", side_effect=AssertionError("tokenized")):
            second = engine.embed("embed", ["hi"], purpose="query")
        self.assertEqual(first["data"], second["data"])
        self.assertEqual(first["usage"], second["usage"])
        self.assertEqual(second["device"], "cpu")

    def test_token_counts_reused_without_another_lease(self):
        runtime = ModelRuntime(max_bytes=1000)
        engine = EmbeddingEngine(self.registry, runtime, lambda *_: FakeEmbedding(), LRUCache(),
                                 tokenizer_factory=lambda _: (FakeTokenizer(), 10))
        with patch.object(runtime, "lease", side_effect=AssertionError("leased")):
            first = engine.token_count("embed", ["hi"])
            self.assertEqual(engine.token_count("embed", ["hi"]), first)
        self.assertEqual(first["counts"], [2])

    def test_per_device_budget_and_trusted_profile_refresh(self):
        runtime = ModelRuntime(max_bytes=1000, allow_gpu=True, residency="resident",
                               device_budgets={"CPU": 1000, "GPU": 1})
        with runtime.lease(("cpu",), self.profile, "CPU", lambda *_: object()):
            with self.assertRaisesRegex(RuntimeError, "budget"):
                with runtime.lease(("gpu",), self.profile, "GPU", lambda *_: object()):
                    pass
        self.assertEqual(runtime.stats()["devices"]["CPU"]["resident"], 1)
        config = load_settings()
        config["runtime"]["profiles"] = [{"id": "custom", "kind": "embedding",
                                            "backend": "sentence-transformers",
                                            "path": str(self.root), "dimensions": 2}]
        registry = ModelRegistry({}).refresh(root=self.root, settings=config)
        self.assertEqual(registry.lookup("custom").dimensions, 2)
        config["runtime"]["profiles"][0]["precisions"] = ["fp16"]
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            registry.refresh(root=self.root, settings=config)

    def test_credential_disable_and_revoke_preserve_other_configuration(self):
        from tools import configure_retrieval as tool
        from services.retrieval import provider
        path = self.root / "provider.json"
        initial = {"enabled": True, "models": ["embed", "rank"], "tokens": [
            {"owner": owner, "secret_ref": "retrieval." + owner, "permissions": ["inference"]}
            for owner in ("alice", "bob")]}
        path.write_text(json.dumps(initial))
        deleted = []
        secrets = types.SimpleNamespace(delete_secret=deleted.append)
        def load(name, _path):
            return provider if name == "retrieval_provider_config" else secrets
        with patch.object(tool, "_load", side_effect=load), \
                patch.object(provider, "config_path", return_value=path):
            self.assertEqual(tool.main(["--disable"]), 0)
            disabled = json.loads(path.read_text())
            self.assertFalse(disabled["enabled"])
            self.assertEqual(disabled["models"], initial["models"])
            self.assertEqual(disabled["tokens"], initial["tokens"])
            self.assertEqual(tool.main(["--revoke", "--owner", "alice"]), 0)
        result = json.loads(path.read_text())
        self.assertEqual(result["tokens"], [initial["tokens"][1]])
        self.assertEqual(result["models"], initial["models"])
        self.assertEqual(deleted, ["retrieval.alice"])

    def test_preload_uses_shared_lease_without_inference(self):
        self.registry.register("rank", self.root, profile=ModelProfile(
            "rank", "reranking", "cross-encoder", max_tokens=10))
        runtime = ModelRuntime(max_bytes=1000, residency="resident")
        engine = EmbeddingEngine(self.registry, runtime, lambda *_: FakeEmbedding(), LRUCache())
        ranker = RerankingEngine(self.registry, runtime, lambda *_: object())
        self.assertEqual(engine.preload("embed")["device"], "cpu")
        self.assertEqual(ranker.preload("rank")["runtime"]["resident"], 2)
        self.assertEqual(runtime.release("embed")["released"], 1)

    def test_credential_create_and_update_preserve_other_owner_and_models(self):
        from tools import configure_retrieval as tool
        from services.retrieval import provider
        path = self.root / "provider.json"
        model = "sentence-transformers/all-MiniLM-L6-v2"
        installed = self.root / "llm_embeddings" / "all-MiniLM-L6-v2"
        installed.mkdir(parents=True)
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (installed / name).write_text("abc" if name.endswith(".safetensors") else "{}")
        old = {"owner": "alice", "secret_ref": "retrieval.alice", "permissions": ["inference"]}
        path.write_text(json.dumps({"enabled": True, "models": [model], "tokens": [old]}))
        secrets = {}
        store = types.SimpleNamespace(set_secret=lambda key, value: secrets.update({key: value}))
        def load(name, _path):
            return provider if name == "retrieval_provider_config" else store
        folders = types.SimpleNamespace(models_dir=str(self.root))
        with patch.object(tool, "_load", side_effect=load), \
                patch.object(provider, "config_path", return_value=path), \
                patch.object(tool.getpass, "getpass", return_value="test-token"), \
                patch.dict(sys.modules, {"folder_paths": folders}):
            self.assertEqual(tool.main(["--owner", "bob", "--model", model,
                                        "--permission", "admin"]), 0)
            self.assertEqual(tool.main(["--owner", "bob", "--permission", "collections"]), 0)
        result = json.loads(path.read_text())
        self.assertEqual(result["models"], [model])
        self.assertEqual(result["tokens"][0], old)
        self.assertEqual(result["tokens"][1]["permissions"], ["collections"])
        self.assertEqual(secrets["retrieval.bob"], "test-token")

    def test_refresh_media_profiles_and_vocab_merges_installation(self):
        installed = self.root / "llm_media" / "clap-htsat-unfused"
        installed.mkdir(parents=True)
        for name in ("config.json", "vocab.json", "merges.txt", "model.safetensors"):
            (installed / name).write_text("{}")
        (installed / "config.json").write_text(json.dumps({
            "model_type": "clap", "architectures": ["ClapModel"], "projection_dim": 512,
            "audio_config": {"enable_fusion": False, "num_mel_bins": 64, "projection_dim": 512},
            "text_config": {"max_position_embeddings": 514}}))
        (installed / "preprocessor_config.json").write_text(json.dumps({
            "feature_extractor_type": "ClapFeatureExtractor", "sampling_rate": 48000,
            "nb_max_samples": 480000, "feature_size": 64,
            "padding": "repeatpad", "truncation": "rand_trunc"}))
        (installed / "tokenizer_config.json").write_text(json.dumps({
            "tokenizer_class": "RobertaTokenizer", "model_max_length": 512}))
        registry = ModelRegistry({}).refresh(root=self.root)
        self.assertEqual(registry.lookup("laion/clap-htsat-unfused").backend, "clap")
        config = load_settings()
        config["runtime"]["profiles"] = [{"id": "custom-audio", "kind": "multimodal",
                                            "backend": "clap", "path": str(installed)}]
        registry.refresh(root=self.root, settings=config)
        self.assertEqual(registry.lookup("custom-audio").backend, "clap")
        (installed / "merges.txt").unlink()
        with self.assertRaises(ValueError):
            registry.lookup("custom-audio")

    def test_real_tokenizer_entry_loads_local_only_and_honors_module_limit(self):
        (self.root / "config.json").write_text("{}")
        (self.root / "sentence_bert_config.json").write_text('{"max_seq_length": 4}')
        calls = []
        tokenizer = FakeTokenizer()
        tokenizer.model_max_length = 9
        auto = types.SimpleNamespace(from_pretrained=lambda path, **kwargs: (calls.append((path, kwargs)) or tokenizer))
        engine = EmbeddingEngine(self.registry, ModelRuntime(max_bytes=1000),
                                 lambda *_: self.fail("model loaded"), LRUCache())
        with patch.dict(sys.modules, {"transformers": types.SimpleNamespace(AutoTokenizer=auto)}):
            self.assertEqual(engine.token_count("embed", ["hi"])["max_tokens"], 4)
            engine.token_count("embed", ["a"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], {"local_files_only": True, "trust_remote_code": False})

    def test_pinned_immutable_warm_query_does_not_read_weights(self):
        revision = model_identity(self.root)
        settings = self.root.parent / (self.root.name + "-settings.json")
        self.addCleanup(lambda: settings.unlink(missing_ok=True))
        settings.write_text(json.dumps({"runtime": {"identity_policy": "immutable_revision",
                                                    "immutable_revisions": {str(self.root): revision}}}))
        opens = []
        original = Path.open
        def track(path, *args, **kwargs):
            if path.name == "model.safetensors":
                opens.append(path)
            return original(path, *args, **kwargs)
        backend = FakeEmbedding()
        engine = EmbeddingEngine(self.registry, ModelRuntime(max_bytes=1000),
                                 lambda *_: backend, LRUCache())
        with patch.dict(os.environ, {"COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS": str(settings)}), \
                patch.object(Path, "open", track):
            engine.embed("embed", ["hi"], purpose="query")
            engine.embed("embed", ["hi"], purpose="query")
            self.assertEqual(len(opens), 1)
            self.assertEqual(len(backend.calls), 1)
            (self.root / "model.safetensors").write_text("different")
            with self.assertRaisesRegex(ValueError, "pin"):
                engine.embed("embed", ["hi"], purpose="query")

    def test_device_admission_and_model_override(self):
        runtime = ModelRuntime(max_bytes=1000, residency="resident", admission_timeout=0.05,
                               device_admission={"CPU": 2, "GPU": 1},
                               model_overrides={"embed": {"device": "CPU", "admission": 1}})
        self.registry.register("other", self.root, profile=ModelProfile(
            "other", "embedding", "sentence-transformers", 2, 10))
        other = self.registry.lookup("other")
        failures = []
        with runtime.lease(("embed",), self.profile, "CPU", lambda *_: object()):
            def attempt():
                try:
                    with runtime.lease(("embed",), self.profile, "CPU", lambda *_: object()):
                        pass
                except RuntimeError:
                    failures.append("timeout")
            thread = threading.Thread(target=attempt)
            thread.start()
            thread.join(1)
            self.assertEqual(failures, ["timeout"])
            with runtime.lease(("other",), other, "CPU", lambda *_: object()):
                self.assertEqual(runtime.stats()["active"], 2)
        with self.assertRaises(ValueError):
            runtime.validate_device("embed", "GPU")

    def test_device_capabilities_reports_actual_or_unavailable(self):
        from services.retrieval import runtime
        with patch.object(runtime, "resolve_device", return_value="cuda:2"):
            result = runtime.device_capabilities()
        self.assertEqual(result["GPU"]["actual"], "cuda:2")
        self.assertTrue(result["GPU"]["available"])
        with patch.object(runtime, "resolve_device", side_effect=RuntimeError("none")):
            result = runtime.device_capabilities()
        self.assertFalse(result["GPU"]["available"])
        self.assertIsNone(result["GPU"]["actual"])


if __name__ == "__main__":
    unittest.main()
