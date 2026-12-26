"""Physical-route policy drift must fail closed before model execution."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from services.retrieval import settings
from services.retrieval.embeddings import EmbeddingEngine
from services.retrieval.models import ModelProfile, ModelRegistry
from services.retrieval.runtime import ModelRuntime


class RouteConsistencyTests(unittest.TestCase):
    def test_shared_runtime_rejects_changed_physical_override(self):
        original = {"model": {"device": "GPU", "cuda_device": "cuda:0",
                               "expected_gpu_uuid": "GPU-a"}}
        policy = copy.deepcopy(settings.load_settings())
        policy["runtime"]["model_overrides"] = copy.deepcopy(original)
        runtime = ModelRuntime(allow_gpu=True, model_overrides=original, enforce_live_overrides=True)
        profile = ModelProfile("model", "embedding", "sentence-transformers")
        with patch.object(settings, "load_settings", side_effect=lambda: copy.deepcopy(policy)):
            self.assertEqual(runtime.execution_options(profile, "GPU")["cuda_device"], "cuda:0")
            policy["runtime"]["model_overrides"]["model"].update(
                cuda_device="cuda:1", expected_gpu_uuid="GPU-b")
            with self.assertRaisesRegex(ValueError, "physical.*changed"):
                runtime.execution_options(profile, "GPU")

    def test_embedding_entry_rejects_drift_before_loading_backend(self):
        original = {"canonical": {"device": "GPU", "cuda_device": "cuda:0",
                                   "expected_gpu_uuid": "GPU-a"}}
        policy = copy.deepcopy(settings.load_settings())
        policy["runtime"]["model_overrides"] = copy.deepcopy(original)
        runtime = ModelRuntime(allow_gpu=True, model_overrides=original, enforce_live_overrides=True)
        with tempfile.TemporaryDirectory() as directory:
            for name in ("config.json", "tokenizer.json", "model.safetensors"):
                Path(directory, name).write_text("{}", encoding="utf-8")
            registry = ModelRegistry({})
            registry.register("alias", directory, profile=ModelProfile(
                "alias", "embedding", "sentence-transformers", source="canonical"))
            loader = Mock()
            engine = EmbeddingEngine(registry, runtime, loader)
            with patch.object(settings, "load_settings", side_effect=lambda: copy.deepcopy(policy)):
                policy["runtime"]["model_overrides"]["canonical"]["cuda_device"] = "cuda:1"
                with self.assertRaisesRegex(ValueError, "physical.*changed"):
                    engine.embed("alias", ["query"], device="GPU", config={})
                loader.assert_not_called()

    def test_named_profile_route_drift_is_rejected(self):
        profile = ModelProfile("model", "embedding", "sentence-transformers")
        initial = {"gpu": {"device": "GPU", "cuda_device": "cuda:0",
                            "expected_gpu_uuid": "GPU-a"}}
        policy = copy.deepcopy(settings.load_settings())
        policy["runtime"]["execution_profiles"] = copy.deepcopy(initial)
        runtime = ModelRuntime(allow_gpu=True, execution_profiles=initial, enforce_live_overrides=True)
        with patch.object(settings, "load_settings", side_effect=lambda: copy.deepcopy(policy)):
            runtime.execution_options(profile, "GPU", execution_profile="gpu")
            policy["runtime"]["execution_profiles"]["gpu"]["expected_gpu_uuid"] = "GPU-b"
            with self.assertRaisesRegex(ValueError, "physical.*changed"):
                runtime.execution_options(profile, "GPU", execution_profile="gpu")

    def test_resident_lease_rechecks_route_after_admission(self):
        original = {"model": {"device": "GPU", "cuda_device": "cuda:0",
                               "expected_gpu_uuid": "GPU-a"}}
        policy = copy.deepcopy(settings.load_settings())
        policy["runtime"]["model_overrides"] = copy.deepcopy(original)
        runtime = ModelRuntime(allow_gpu=True, residency="resident",
                               model_overrides=original, enforce_live_overrides=True)
        profile = ModelProfile("model", "embedding", "sentence-transformers")
        runtime._models["key"] = {"model": object(), "bytes": 1, "active": 0,
                                  "used": 0, "device": "GPU"}
        policy["runtime"]["model_overrides"]["model"]["cuda_device"] = "cuda:1"
        with patch.object(settings, "load_settings", return_value=policy):
            with self.assertRaisesRegex(ValueError, "physical.*changed"):
                with runtime.lease("key", profile, "GPU", Mock()):
                    self.fail("drifted resident model must not be leased")
