"""External inference refuses to evict unrelated resident retrieval models."""
import unittest
import copy
import sys
import tempfile
import sqlite3
import types
from pathlib import Path
from unittest.mock import patch

from services.retrieval.models import ModelProfile
from services.retrieval.runtime import ModelRuntime, external_inference, _EXTERNAL_INFERENCE
from services.retrieval import settings, provider
from services.retrieval.models import ModelRegistry
from services.retrieval.multimodal import MediaEmbeddingEngine
from tests.test_retrieval_api import _load_api


class ExternalResidencyTests(unittest.TestCase):
    def test_legacy_job_options_are_read_without_schema_mutation(self):
        api = _load_api()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "jobs.sqlite3"
            db = sqlite3.connect(path)
            db.execute("CREATE TABLE external_jobs (id TEXT, owner TEXT)")
            db.execute("INSERT INTO external_jobs VALUES (?, ?)", ("job", "alice"))
            db.commit()
            db.close()
            with patch.object(api, "_data_path", return_value=path):
                self.assertEqual(api._job_options("alice", "job"), {})
                with self.assertRaises(KeyError):
                    api._job_options("bob", "job")
            db = sqlite3.connect(path)
            try:
                self.assertEqual([r[1] for r in db.execute("PRAGMA table_info(external_jobs)")],
                                 ["id", "owner"])
            finally:
                db.close()

    def test_job_revalidates_current_owner_and_model_grants(self):
        api = _load_api()
        config = {"enabled": True, "models": ["model"], "tokens": [{
            "owner": "alice", "secret_ref": "retrieval.fixture",
            "permissions": ["collections", "inference"]}]}
        with patch.object(provider, "load_config", return_value=config):
            self.assertIs(api._job_current_config("alice", "model"), config)
            for owner, model in (("bob", "model"), ("alice", "other")):
                with self.assertRaises(ValueError):
                    api._job_current_config(owner, model)
            config["tokens"][0]["permissions"] = ["collections"]
            with self.assertRaises(ValueError):
                api._job_current_config("alice", "model")

    def test_media_backend_checks_physical_uuid_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for filename in ("config.json", "tokenizer.json", "model.safetensors"):
                (root / filename).write_text("{}")
            registry = ModelRegistry({})
            registry.register("visual", root, profile=ModelProfile(
                "visual", "multimodal", "clip", dimensions=2))
            runtime = ModelRuntime(allow_gpu=True, model_overrides={
                "visual": {"device": "GPU", "cuda_device": "cuda:2", "expected_gpu_uuid": "GPU-approved"}})
            loader = unittest.mock.Mock(side_effect=AssertionError("model load"))
            engine = MediaEmbeddingEngine(registry, runtime, loader)
            torch = types.SimpleNamespace(cuda=types.SimpleNamespace(
                get_device_properties=lambda route: types.SimpleNamespace(uuid="wrong")))
            with patch.dict(sys.modules, {"torch": torch}), self.assertRaisesRegex(RuntimeError, "UUID"):
                engine.embed("visual", "text", ["query"], device="GPU")
            loader.assert_not_called()

    def test_all_external_build_and_media_paths_use_shared_pin_validation(self):
        api = _load_api()
        policy = copy.deepcopy(settings.load_settings())
        policy["runtime"]["model_defaults"] = {}
        policy["runtime"]["execution_profiles"] = {}
        policy["runtime"]["execution_defaults"] = {}
        policy["runtime"]["model_overrides"] = {}
        config = {"models": ["model"]}
        embedding = types.SimpleNamespace(session=unittest.mock.Mock())
        media = types.SimpleNamespace(embed=unittest.mock.Mock())
        media_embed = media.embed
        store = types.SimpleNamespace(close=lambda: None)
        import services.retrieval.storage as storage
        import services.retrieval.multimodal as multimodal

        class Service:
            def __init__(self, store, engine, limits):
                self.engine = engine
            def search(self, *args, **kwargs):
                return self.engine.embed("model", "text", ["query"])
            def index(self, *args, **kwargs):
                raise AssertionError("unvalidated inference")

        with patch.object(settings, "load_settings", return_value=policy), \
                patch.object(provider, "external_device", return_value="GPU"), \
                patch.object(api, "_engines", return_value=(embedding, None)), \
                patch.object(api, "_media_engine", return_value=media), \
                patch.object(api, "_job_update", return_value=True) as update, \
                patch.object(api, "_job_read", return_value={"state": "running"}), \
                patch.object(api, "_job_options", return_value={}), \
                patch.object(storage, "RetrievalStore", return_value=store), \
                patch.object(multimodal, "MultimodalService", Service):
            api._build_job(config, "owner", "job", "collection", "model")
            self.assertEqual(update.call_args.args[-1], "failed")
            embedding.session.assert_not_called()
            with self.assertRaisesRegex(ValueError, "pinned physical route"):
                api._multimodal_embedding(config, "owner", {
                    "model": "model", "modality": "text", "input": ["query"]})
            with self.assertRaisesRegex(ValueError, "pinned physical route"):
                api._media_search(config, "owner", "collection", {"queries": [
                    {"model": "model", "modality": "text", "input": "query"}]}, store=store)
            api._build_media_job(config, "owner", "job", "collection", "asset", "model", "index")
            self.assertEqual(update.call_args.args[-1], "failed")
            media_embed.assert_not_called()

    def test_external_busy_preserves_idle_resident_and_scope_resets(self):
        runtime = ModelRuntime(max_bytes=1, residency="resident")
        first = ModelProfile("first", "embedding", "sentence-transformers", path="unused")
        second = ModelProfile("second", "embedding", "sentence-transformers", path="unused")
        with patch.object(runtime, "estimate_model_bytes", return_value=1):
            with runtime.lease("first", first, "CPU", lambda *_: object()):
                pass
            with external_inference():
                with self.assertRaisesRegex(RuntimeError, "budget is busy"):
                    with runtime.lease("second", second, "CPU", lambda *_: object()):
                        self.fail("External inference must not evict unrelated weights")
            self.assertIn("first", runtime._models)
            self.assertNotIn("second", runtime._models)
            self.assertFalse(_EXTERNAL_INFERENCE.get())
            # Native admission retains the existing LRU behavior.
            with runtime.lease("second", second, "CPU", lambda *_: object()):
                pass
            self.assertNotIn("first", runtime._models)
            self.assertIn("second", runtime._models)
        runtime.release()

    def test_transport_scope_is_trusted_nested_and_exception_safe(self):
        api = _load_api()
        observed = []

        @api._external_execution
        def inner():
            observed.append(_EXTERNAL_INFERENCE.get())
            raise ValueError("fixture")

        with self.assertRaises(ValueError):
            inner()
        self.assertEqual(observed, [True])
        self.assertFalse(_EXTERNAL_INFERENCE.get())
        with external_inference():
            with self.assertRaises(ValueError):
                inner()
            self.assertTrue(_EXTERNAL_INFERENCE.get())
        self.assertFalse(_EXTERNAL_INFERENCE.get())


if __name__ == "__main__":
    unittest.main()
