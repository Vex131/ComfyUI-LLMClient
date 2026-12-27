"""Operator installation/configuration tests never download or store real secrets."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from services.retrieval.models import MODEL_PROFILES, check_embedding_representation


ROOT = Path(__file__).resolve().parents[1]


def model_metadata(revision):
    return SimpleNamespace(
        sha=revision,
        siblings=[SimpleNamespace(rfilename=name, size=100)
                  for name in ("config.json", "tokenizer.json", "model.safetensors")])


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class InstallationTests(unittest.TestCase):
    def test_explicit_download_stages_validates_and_promotes_without_overwrite(self):
        tool = load_tool("download_retrieval_model")
        with tempfile.TemporaryDirectory() as directory:
            def snapshot_download(**kwargs):
                target = Path(kwargs["local_dir"])
                self.assertEqual(kwargs["revision"], "a" * 40)
                for name in ("config.json", "tokenizer.json", "model.safetensors"):
                    (target / name).write_text("{}", encoding="utf-8")
            with patch.dict("sys.modules", {"huggingface_hub": SimpleNamespace(
                    snapshot_download=snapshot_download,
                    HfApi=lambda: SimpleNamespace(model_info=lambda *a, **kw: model_metadata("a" * 40)))}):
                args = ["qwen3-embedding-0.6b", "--models-dir", directory, "--revision", "a" * 40]
                self.assertEqual(tool.main(args), 0)
                installed = Path(directory, "llm_embeddings", "Qwen3-Embedding-0.6B")
                self.assertTrue(installed.is_dir())
                self.assertFalse(installed.with_name(installed.name + ".partial").exists())
                before = (installed / "model.safetensors").read_bytes()
                with self.assertRaises(SystemExit):
                    tool.main(args)
                self.assertEqual((installed / "model.safetensors").read_bytes(), before)

    def test_interrupted_download_is_not_promoted(self):
        tool = load_tool("download_retrieval_model")
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict("sys.modules", {"huggingface_hub": SimpleNamespace(
                    snapshot_download=lambda **kwargs: None,
                    HfApi=lambda: SimpleNamespace(model_info=lambda *a, **kw: model_metadata("b" * 40)))}):
                with self.assertRaisesRegex(SystemExit, "2"):
                    tool.main(["bge-reranker-v2-m3", "--models-dir", directory, "--revision", "b" * 40])
            parent = Path(directory, "llm_rerankers")
            self.assertFalse((parent / "bge-reranker-v2-m3").exists())
            self.assertTrue((parent / "bge-reranker-v2-m3.partial").exists())

    def test_builtin_pooling_cannot_silently_become_mean_pooling(self):
        from dataclasses import replace
        with tempfile.TemporaryDirectory() as directory:
            profile = replace(MODEL_PROFILES["Qwen/Qwen3-Embedding-0.6B"], path=directory)
            with self.assertRaisesRegex(ValueError, "pooling"):
                check_embedding_representation(profile)
            root = Path(directory)
            (root / "1_Pooling").mkdir()
            (root / "modules.json").write_text(json.dumps([
                {"type": "sentence_transformers.models.Pooling", "path": "1_Pooling"}]), encoding="utf-8")
            (root / "1_Pooling/config.json").write_text('{"pooling_mode_lasttoken":true}', encoding="utf-8")
            check_embedding_representation(profile)

    def test_operator_configuration_writes_policy_not_model_directory(self):
        from services.retrieval import provider
        tool = load_tool("configure_retrieval")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            policy = root / "operator" / "retrieval.json"
            model = root / "models" / "llm_embeddings" / "all-MiniLM-L6-v2"
            model.mkdir(parents=True)
            for name in ("config.json", "tokenizer.json", "model.safetensors"):
                (model / name).write_text("{}", encoding="utf-8")
            secrets = {}
            def local_load(name, path):
                return provider if name == "retrieval_provider_config" else SimpleNamespace(
                    set_secret=lambda key, value: secrets.update({key: value}))
            with patch.object(tool, "_load", side_effect=local_load), \
                    patch.object(provider, "config_path", return_value=policy), \
                    patch.object(tool.getpass, "getpass", return_value="disposable-fixture-token"), \
                    patch.dict("sys.modules", {"folder_paths": SimpleNamespace(models_dir=str(root / "models"))}):
                self.assertEqual(tool.main(["--owner", "fixture", "--model",
                                          "sentence-transformers/all-MiniLM-L6-v2",
                                          "--permission", "inference"]), 0)
            self.assertTrue(json.loads(policy.read_text(encoding="utf-8"))["enabled"])
            self.assertNotIn("disposable-fixture-token", policy.read_text(encoding="utf-8"))
            self.assertEqual(secrets, {"retrieval.fixture": "disposable-fixture-token"})
            self.assertTrue((model / "config.json").is_file())
