import importlib.util
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "retrieval_settings_discovery", Path(__file__).resolve().parents[1] / "services/retrieval/settings.py"
)
settings = importlib.util.module_from_spec(spec)
spec.loader.exec_module(settings)


class SettingsDiscoveryTests(unittest.TestCase):
    def test_default_and_explicit_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "comfyui-llmclient" / "retrieval-settings.json"
            target.parent.mkdir()
            target.write_text(json.dumps({"runtime": {"allow_gpu": False}}), encoding="utf-8")
            other = root / "other.json"
            other.write_text(json.dumps({"runtime": {"allow_gpu": True}}), encoding="utf-8")
            with patch.dict(os.environ, {"XDG_CONFIG_HOME": directory}, clear=True):
                self.assertFalse(settings.load_settings()["runtime"]["allow_gpu"])
                with patch.dict(os.environ, {"COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS": str(other)}):
                    self.assertTrue(settings.load_settings()["runtime"]["allow_gpu"])
                target.write_text("{", encoding="utf-8")
                with self.assertRaises(ValueError):
                    settings.load_settings()

    def test_instance_selection_and_unknown_port_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "settings.json"
            target.write_text(json.dumps({
                "runtime": {"allow_gpu": False, "cpu_workers": 2},
                "instances": {"8188": {"runtime": {"allow_gpu": True}},
                              "8189": {"runtime": {"cpu_workers": 3}}},
            }), encoding="utf-8")
            comfy = types.ModuleType("comfy")
            cli = types.ModuleType("comfy.cli_args")
            cli.args = types.SimpleNamespace(port=8188)
            with patch.dict(os.environ, {"COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS": str(target)}, clear=True), \
                    patch.dict(sys.modules, {"comfy": comfy, "comfy.cli_args": cli}):
                self.assertTrue(settings.load_settings()["runtime"]["allow_gpu"])
                cli.args.port = 8189
                self.assertFalse(settings.load_settings()["runtime"]["allow_gpu"])
                self.assertEqual(settings.load_settings()["runtime"]["cpu_workers"], 3)
                cli.args.port = 8190
                with self.assertRaises(ValueError):
                    settings.load_settings()
                cli.args.port = 8188
                value = json.loads(target.read_text(encoding="utf-8"))
                value["instances"]["8189"]["runtime"]["allow_gpu"] = "invalid"
                target.write_text(json.dumps(value), encoding="utf-8")
                with self.assertRaises(ValueError):
                    settings.load_settings()

    def test_resolvers_apply_defaults_restrictions_and_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "settings.json"
            target.write_text(json.dumps({
                "runtime": {
                    "execution_defaults": {"device": "CPU"},
                    "execution_profiles": {"cpu": {"device": "CPU", "precision": "model-default"}},
                    "model_overrides": {"embed": {"device": "CPU"}},
                },
                "retrieval": {"defaults": {"retrieval": "hybrid", "top_k": 7},
                              "limits": {"top_k": 10}},
                "verification": {"profiles": {}},
            }), encoding="utf-8")
            with patch.dict(os.environ, {"COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS": str(target)}, clear=True):
                self.assertEqual(settings.resolve_execution("embed", "embedding", {"execution_profile": "cpu"}),
                                 {"device": "CPU", "precision": "model-default", "execution_profile": "cpu"})
                for config in ({"execution_profile": "missing"}, {"device": "GPU"},
                               {"precision": "fp16"}, {"cuda_device": "cuda:0"}):
                    with self.assertRaises(ValueError):
                        settings.resolve_execution("embed", "embedding", config)
                self.assertEqual(settings.resolve_retrieval()["retrieval"], "hybrid")
                self.assertEqual(settings.resolve_retrieval()["top_k"], 7)
                service = settings.resolve_retrieval({"context_bytes": 0, "context_tokens": 0,
                                                      "neighbor_count": 5, "candidate_count": 1000})
                self.assertEqual((service["context_bytes"], service["context_tokens"],
                                  service["neighbor_count"], service["candidate_count"]), (0, 0, 5, 1000))
                with self.assertRaises(ValueError):
                    settings.resolve_retrieval({"top_k": 11})
                with self.assertRaises(ValueError):
                    settings.resolve_execution("embed", "embedding", external=True, provider_config={"models": []})

    def test_gpu_profile_requires_both_pins(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "settings.json"
            target.write_text(json.dumps({"runtime": {"execution_profiles": {
                "gpu": {"device": "GPU", "cuda_device": "cuda:0"}}}}), encoding="utf-8")
            with patch.dict(os.environ, {"COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS": str(target)}, clear=True):
                with self.assertRaises(ValueError):
                    settings.load_settings()

    def test_settings_cli_migration_is_dry_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "legacy.json"
            source.write_text(json.dumps({"runtime": {"allow_gpu": False}}), encoding="utf-8")
            env = {**os.environ, "COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS": str(source),
                   "XDG_CONFIG_HOME": str(Path(directory) / "config")}
            script = Path(__file__).resolve().parents[1] / "tools/configure_retrieval.py"
            result = subprocess.run([sys.executable, str(script), "--settings-migrate"],
                                    env=env, text=True, capture_output=True, check=True)
            self.assertEqual(json.loads(result.stdout)["action"], "dry-run")
            self.assertFalse((Path(directory) / "config").exists())
            shown = subprocess.run([sys.executable, str(script), "--settings-show"],
                                   env=env, text=True, capture_output=True, check=True)
            self.assertEqual(json.loads(shown.stdout)["source"], "environment")
            destination = Path(directory) / "config/comfyui-llmclient/retrieval-settings.json"
            destination.parent.mkdir(parents=True)
            destination.write_text('{"runtime": {"allow_gpu": true}}', encoding="utf-8")
            subprocess.run([sys.executable, str(script), "--settings-migrate", "--apply"],
                           env=env, text=True, capture_output=True, check=True)
            self.assertEqual(json.loads(destination.read_text(encoding="utf-8")), json.loads(source.read_text(encoding="utf-8")))
            self.assertTrue(json.loads(destination.with_name(destination.name + ".bak").read_text(encoding="utf-8"))["runtime"]["allow_gpu"])
            self.assertEqual(source.with_name(source.name + ".bak").read_bytes(), source.read_bytes())

    def test_cli_instance_validation_and_patch_with_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, patch_file = root / "settings.json", root / "patch.json"
            original = {"instances": {"8188": {"runtime": {"allow_gpu": False}},
                                      "8189": {"runtime": {"allow_gpu": True}}}}
            source.write_text(json.dumps(original), encoding="utf-8")
            patch_file.write_text(json.dumps({"instances": {"8188": {
                "retrieval": {"defaults": {"top_k": 8}}}}}), encoding="utf-8")
            env = {**os.environ, "COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS": str(source)}
            script = Path(__file__).resolve().parents[1] / "tools/configure_retrieval.py"
            command = [sys.executable, str(script), "--settings-patch", str(patch_file), "--instance-port", "8188"]
            subprocess.run(command, env=env, text=True, capture_output=True, check=True)
            self.assertEqual(json.loads(source.read_text(encoding="utf-8")), original)
            subprocess.run(command + ["--apply"], env=env, text=True, capture_output=True, check=True)
            updated = json.loads(source.read_text(encoding="utf-8"))
            self.assertEqual(updated["instances"]["8188"]["retrieval"]["defaults"]["top_k"], 8)
            self.assertTrue(updated["instances"]["8189"]["runtime"]["allow_gpu"])
            self.assertEqual(json.loads(source.with_name(source.name + ".bak").read_text(encoding="utf-8")), original)
            failure = subprocess.run(command + ["--apply"], env=env, text=True, capture_output=True)
            self.assertNotEqual(failure.returncode, 0)
            self.assertEqual(json.loads(source.read_text(encoding="utf-8")), updated)
            validate = subprocess.run([sys.executable, str(script), "--settings-validate", "--instance-port", "8189"],
                                      env=env, text=True, capture_output=True, check=True)
            self.assertTrue(json.loads(validate.stdout)["valid"])

    def test_per_model_defaults_and_verification_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "settings.json"
            value = {"runtime": {"execution_profiles": {"rank-gpu": {
                "device": "GPU", "precision": "bf16", "cuda_device": "cuda:0", "expected_gpu_uuid": "GPU-abc"}},
                "model_defaults": {"rank": {"execution_profile": "rank-gpu"}}},
                "verification": {"profiles": {"judge": {"resource_policy": "operator_isolated",
                    "max_context": 4096, "model": {"base_url": "http://localhost", "model": "judge"},
                    "model_config": {}, "external_enabled": False}}}}
            target.write_text(json.dumps(value), encoding="utf-8")
            with patch.dict(os.environ, {"COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS": str(target)}, clear=True):
                self.assertEqual(settings.resolve_execution("embed", "embedding")["device"], "CPU")
                selected = settings.resolve_execution("rank", "reranking")
                self.assertEqual((selected["device"], selected["precision"]), ("GPU", "bf16"))
                value["runtime"]["model_overrides"] = {"rank": {"expected_gpu_uuid": "GPU-other"}}
                target.write_text(json.dumps(value), encoding="utf-8")
                with self.assertRaises(ValueError):
                    settings.load_settings()
                del value["runtime"]["model_overrides"]
                value["verification"]["profiles"]["judge"]["resource_policy"] = "shared"
                target.write_text(json.dumps(value), encoding="utf-8")
                with self.assertRaises(ValueError):
                    settings.load_settings()


if __name__ == "__main__":
    unittest.main()
