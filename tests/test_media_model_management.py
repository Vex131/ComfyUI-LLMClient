import json
import asyncio
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))

from services.retrieval.models import (
    DEFAULT_REGISTRY, ModelRegistry, install_model, installation_status,
    media_model_options, native_media_registry, resolve_native_media_model,
)
from services.retrieval.multimodal import MEDIA_PROFILES


def write_clip(root, dimensions=512):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name, value in {
        "config.json": {"model_type": "clip", "architectures": ["CLIPModel"],
                        "projection_dim": dimensions,
                        "text_config": {"max_position_embeddings": 77}, "vision_config": {}},
        "preprocessor_config.json": {"feature_extractor_type": "CLIPFeatureExtractor", "crop_size": 224},
        "tokenizer_config.json": {"model_max_length": 77},
    }.items():
        (root / name).write_text(json.dumps(value), encoding="utf-8")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"fixture")


class MediaManagementTests(unittest.TestCase):
    def setUp(self):
        def info(repo_id, revision=None, **kwargs):
            names = ("config.json", "tokenizer.json", "tokenizer_config.json",
                     "preprocessor_config.json", "model.safetensors")
            return SimpleNamespace(sha=revision or "b" * 40,
                                   siblings=[SimpleNamespace(rfilename=n, size=100) for n in names])
        self.metadata = patch("huggingface_hub.HfApi.model_info", side_effect=info)
        self.metadata.start()
        self.addCleanup(self.metadata.stop)

    def test_cli_uses_shared_installer(self):
        from tools.download_retrieval_model import main
        with tempfile.TemporaryDirectory() as directory, \
             patch("huggingface_hub.snapshot_download", side_effect=lambda **kw: write_clip(kw["local_dir"])):
            self.assertEqual(main(["openai/clip-vit-base-patch32", "--models-dir", directory,
                                   "--revision", "c" * 40]), 0)
            self.assertTrue((Path(directory) / "llm_media" / "clip-vit-base-patch32").is_dir())

    def test_registered_preset_path_keeps_preset_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            write_clip(directory)
            profile = MEDIA_PROFILES["openai/clip-vit-base-patch32"]
            with patch.dict(DEFAULT_REGISTRY.profiles, {profile.id: replace(profile, path=directory)}), \
                 patch.object(DEFAULT_REGISTRY, "refresh"):
                result = resolve_native_media_model("Local path / local model", directory, "image")
            self.assertEqual(result, {"visual_model": profile.id})

    def test_download_route_uses_pinned_installer(self):
        from tests.test_provider_names import load_routes
        from services import documents
        routes = load_routes(SimpleNamespace())
        discovery = asyncio.run(routes.embedding_models(SimpleNamespace(query={"modality": "visual"})))
        options = json.loads(discovery.text)
        label = next(label for label, model in options["aliases"].items()
                     if model == "openai/clip-vit-base-patch32")
        async def body():
            return {"model": label, "modality": "visual"}
        with tempfile.TemporaryDirectory() as directory:
            def download(**kwargs):
                self.assertEqual(kwargs["revision"], "b" * 40)
                write_clip(kwargs["local_dir"])
            with patch.object(documents, "model_root", return_value=Path(directory) / "llm_embeddings"), \
                 patch.object(documents, "model_options", return_value=[]), \
                 patch("huggingface_hub.snapshot_download", side_effect=download):
                response = asyncio.run(routes.download_embedding_model(SimpleNamespace(json=body)))
            self.assertEqual(response.status, 200)
            self.assertTrue((Path(directory) / "llm_media" / "clip-vit-base-patch32").is_dir())

    def test_discovery_reports_installed_label_and_aliases(self):
        from tests.test_provider_names import load_routes
        import folder_paths
        routes = load_routes(SimpleNamespace())
        with tempfile.TemporaryDirectory() as directory:
            write_clip(Path(directory) / "llm_media" / "clip-vit-base-patch32")
            with patch.object(folder_paths, "models_dir", directory):
                result = json.loads(asyncio.run(routes.embedding_models(
                    SimpleNamespace(query={"modality": "visual"}))).text)
            model = "openai/clip-vit-base-patch32"
            label = result["status_aliases"][model]
            self.assertTrue(label.endswith(" | Downloaded"))
            self.assertIn(label.removesuffix(" | Downloaded"), result["models"])
            self.assertNotIn(label, result["models"])
            self.assertEqual(result["aliases"][label], model)
            self.assertEqual(result["status_aliases"][label.removesuffix(" | Downloaded")], label)

    def test_local_profile_private_and_revalidated(self):
        with tempfile.TemporaryDirectory() as directory:
            write_clip(directory)
            result = resolve_native_media_model("Local path / local model", directory, "image")
            identifier = result["visual_model"]
            descriptors = json.loads(json.dumps(result["native_media_models"]))
            registry = native_media_registry(DEFAULT_REGISTRY, descriptors)
            self.assertEqual(registry.lookup(identifier).dimensions, 512)
            self.assertNotIn(identifier, DEFAULT_REGISTRY.profiles)
            (Path(directory) / "model.safetensors").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                native_media_registry(DEFAULT_REGISTRY, result["native_media_models"])

    def test_registered_binary_install_remains_compatible_but_native_local_is_safe_only(self):
        from services.retrieval.models import MEDIA_PROFILES, installation_status
        with tempfile.TemporaryDirectory() as directory:
            write_clip(directory)
            root = Path(directory)
            (root / "model.safetensors").rename(root / "pytorch_model.bin")
            self.assertTrue(installation_status(
                root, MEDIA_PROFILES["openai/clip-vit-base-patch32"]))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                resolve_native_media_model("Local path / local model", directory, "visual")

    def test_unavailable_trusted_media_profile_does_not_disable_other_models(self):
        from services.retrieval.models import ModelProfile
        from services.retrieval.settings import load_settings
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_clip(root / "available")
            registry = ModelRegistry({})
            registry.register("text", root / "available", profile=ModelProfile(
                "text", "embedding", "sentence-transformers", 512))
            settings = load_settings()
            settings["runtime"]["profiles"] = [{
                "id": "unavailable", "kind": "multimodal", "backend": "clap",
                "path": str(root / "missing")}]
            registry.refresh(root=root, settings=settings)
            self.assertEqual(registry.lookup("text").id, "text")
            with self.assertRaisesRegex(ValueError, "installed local directory"):
                registry.lookup("unavailable")

    def test_media_loader_never_enables_unrestricted_binary_deserialization(self):
        from dataclasses import replace
        from unittest.mock import Mock
        from services.retrieval.multimodal import _load, MEDIA_PROFILES
        network = Mock()
        fake = SimpleNamespace(
            AutoProcessor=Mock(), CLIPModel=Mock(), SiglipModel=Mock(), ClapModel=Mock())
        fake.CLIPModel.from_pretrained.return_value = network
        with patch.dict(sys.modules, {"transformers": fake}):
            _load(replace(MEDIA_PROFILES["openai/clip-vit-base-patch32"], path="approved"),
                  "CPU", "cpu")
        kwargs = fake.CLIPModel.from_pretrained.call_args.kwargs
        self.assertIs(kwargs["weights_only"], True)
        self.assertIs(kwargs["local_files_only"], True)
        self.assertIs(kwargs["trust_remote_code"], False)

    def test_media_install_requires_pinned_revision_and_valid_metadata(self):
        profile = MEDIA_PROFILES["openai/clip-vit-base-patch32"]
        with tempfile.TemporaryDirectory() as directory:
            calls = []

            def download(**kwargs):
                calls.append(kwargs)
                write_clip(kwargs["local_dir"])

            with patch("huggingface_hub.snapshot_download", side_effect=download):
                with self.assertRaises(ValueError):
                    install_model(profile.id, directory, "main")
                destination = install_model(profile.id, directory, "a" * 40)
                self.assertTrue(installation_status(destination, profile))
                self.assertEqual(calls[0]["revision"], "a" * 40)
                self.assertEqual(destination.parent.name, "llm_media")
                with self.assertRaises(ValueError):
                    install_model(profile.id, directory, "a" * 40)
                self.assertEqual(len(calls), 1)
                (destination / "preprocessor_config.json").unlink()
                self.assertFalse(installation_status(destination, profile))

    def test_options_resolve_to_preset_and_invalid_architecture_rejected(self):
        result = resolve_native_media_model(media_model_options("image")[0], "", "image")
        self.assertEqual(result["visual_model"], "openai/clip-vit-base-patch32")
        with tempfile.TemporaryDirectory() as directory:
            write_clip(directory)
            (Path(directory) / "config.json").write_text('{"model_type": "unknown"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                resolve_native_media_model("Local path / local model", directory, "image")

    def test_path_selection_and_safe_weights_required(self):
        with tempfile.TemporaryDirectory() as directory:
            write_clip(directory)
            with self.assertRaises(ValueError):
                resolve_native_media_model(media_model_options("image")[0], directory, "image")
            with self.assertRaises(ValueError):
                resolve_native_media_model("Local path / local model", "relative/model", "image")
            (Path(directory) / "model.safetensors").unlink()
            (Path(directory) / "pytorch_model.bin").write_bytes(b"untrusted")
            with self.assertRaises(ValueError):
                resolve_native_media_model("Local path / local model", directory, "image")

    def test_unapproved_bin_only_and_concurrent_install_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            info = SimpleNamespace(sha="b" * 40, siblings=[
                SimpleNamespace(rfilename="pytorch_model.bin", size=10)])
            with patch("huggingface_hub.HfApi.model_info", return_value=info), \
                 patch("huggingface_hub.snapshot_download") as download:
                with self.assertRaisesRegex(ValueError, "safetensors"):
                    install_model("openai/clip-vit-base-patch32", directory, None)
                download.assert_not_called()
            lock = Path(directory) / "llm_media" / "clip-vit-base-patch32.install-lock"
            lock.parent.mkdir()
            lock.write_text("occupied", encoding="utf-8")
            with patch("huggingface_hub.snapshot_download") as download:
                with self.assertRaisesRegex(ValueError, "in progress"):
                    install_model("openai/clip-vit-base-patch32", directory, None)
                download.assert_not_called()

    def test_local_unfused_clap_and_fusion_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            write_clip(directory)
            root = Path(directory)
            config = {"model_type": "clap", "architectures": ["ClapModel"], "projection_dim": 512,
                      "audio_config": {"enable_fusion": False, "num_mel_bins": 64, "projection_dim": 512},
                      "text_config": {"max_position_embeddings": 514}}
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
            (root / "preprocessor_config.json").write_text(json.dumps({
                "feature_extractor_type": "ClapFeatureExtractor", "sampling_rate": 48000,
                "nb_max_samples": 480000, "feature_size": 64, "padding": "repeatpad",
                "truncation": "rand_trunc"}), encoding="utf-8")
            (root / "tokenizer_config.json").write_text(json.dumps({
                "tokenizer_class": "RobertaTokenizer", "model_max_length": 512}), encoding="utf-8")
            result = resolve_native_media_model("Local path / local model", directory, "audio")
            self.assertEqual(native_media_registry(DEFAULT_REGISTRY, result["native_media_models"])
                             .lookup(result["audio_model"]).backend, "clap")
            config["audio_config"]["enable_fusion"] = True
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaises(ValueError):
                resolve_native_media_model("Local path / local model", directory, "audio")


if __name__ == "__main__":
    unittest.main()
