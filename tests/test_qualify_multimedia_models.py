"""Offline guard tests; these do not qualify any model."""
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from tools import qualify_multimedia_models as runner


class QualificationGuardTests(unittest.TestCase):
    def test_authorization_and_port_are_required(self):
        with self.assertRaises(SystemExit):
            runner.parse_args(["--output", "unused.json"])
        with self.assertRaises(SystemExit):
            runner.parse_args(["--authorize-live", "--resources-confirmed", "--port", "8188",
                               "--output", "unused.json"])
        with self.assertRaises(SystemExit):
            runner.parse_args(["--native-configurations-only", "--output", "unused.json"])

    def test_native_only_flag_skips_embedding_requirement_not_matrix(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            def matrix_only(args, report):
                self.assertTrue(args.native_configurations_only)
                report["native_configurations"] = {
                    str(i): {"status": "OBSERVED"} for i in range(7)}
            with patch.object(runner, "initialize", return_value=None), \
                    patch.object(runner, "qualify", side_effect=matrix_only):
                self.assertEqual(runner.main(["--authorize-live", "--resources-confirmed",
                                              "--port", "8189", "--native-configurations-only",
                                              "--output", str(path)]), 0)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["status"], "OBSERVED")

    def test_existing_output_does_not_start_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.json"
            path.write_text("keep", encoding="utf-8")
            with patch.object(runner, "initialize") as initialize, patch.object(runner, "qualify") as qualify:
                with self.assertRaises(FileExistsError):
                    runner.main(["--authorize-live", "--resources-confirmed", "--port", "8189",
                                 "--output", str(path)])
                initialize.assert_not_called()
                qualify.assert_not_called()
            self.assertEqual(path.read_text(encoding="utf-8"), "keep")

    def test_missing_models_remain_unqualified(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            with patch.object(runner, "initialize", return_value=None), \
                    patch.object(runner, "qualify") as qualify:
                self.assertEqual(runner.main(["--authorize-live", "--resources-confirmed",
                                              "--port", "8189", "--output", str(path)]), 1)
                qualify.assert_called_once()
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["status"], "UNQUALIFIED")

    def test_initialize_forces_offline_before_import(self):
        import sys
        from types import ModuleType, SimpleNamespace
        comfy = ModuleType("comfy")
        cli = ModuleType("comfy.cli_args")
        cli.args = SimpleNamespace(port=None)
        args = runner.parse_args(["--authorize-live", "--resources-confirmed", "--port", "8189",
                                  "--output", "unused.json"])
        old_argv, old_path = sys.argv, list(sys.path)
        try:
            with patch.dict(sys.modules, {"comfy": comfy, "comfy.cli_args": cli}), \
                    patch.dict(os.environ, {}, clear=False):
                runner.initialize(args)
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
                self.assertEqual(cli.args.port, 8189)
        finally:
            sys.argv = old_argv
            sys.path[:] = old_path

    def test_missing_registry_models_never_load_or_download(self):
        import sys
        retrieval = types.ModuleType("services.retrieval")
        retrieval.media = types.ModuleType("services.retrieval.media")
        retrieval.native_media = types.ModuleType("services.retrieval.native_media")
        models = types.ModuleType("services.retrieval.models")
        models.DEFAULT_REGISTRY = types.SimpleNamespace(refresh=Mock(), lookup=Mock(side_effect=ValueError))
        multimodal = types.ModuleType("services.retrieval.multimodal")
        engine = Mock()
        multimodal.MediaEmbeddingEngine = Mock(return_value=engine)
        runtime = types.ModuleType("services.retrieval.runtime")
        instance = Mock()
        instance.stats.return_value = {"resident": 0, "active": 0}
        instance.release.return_value = {"released": 0, "busy": 0}
        runtime.SHARED_RUNTIME = instance
        modules = {"services.retrieval": retrieval, "services.retrieval.models": models,
                   "services.retrieval.multimodal": multimodal, "services.retrieval.runtime": runtime}
        report = {"models": {}}
        with patch.dict(sys.modules, modules), patch.object(runner, "fixtures") as fixtures, \
                patch.object(runner, "qualify_native_configurations") as matrix:
            runner.qualify(types.SimpleNamespace(device="CPU"), report)
        fixtures.assert_called_once()
        engine.embed.assert_not_called()
        self.assertEqual(report["models"][runner.VISUAL]["status"], "UNQUALIFIED")
        self.assertEqual(report["models"][runner.AUDIO]["status"], "UNQUALIFIED")
        self.assertEqual(report["retrieval"]["status"], "UNQUALIFIED")
        matrix.assert_called_once()
        instance.release.assert_called_once()

        report = {"models": {}}
        instance.reset_mock()
        with patch.dict(sys.modules, modules), patch.object(runner, "fixtures"), \
                patch.object(runner, "qualify_native_configurations") as matrix:
            runner.qualify(types.SimpleNamespace(device="CPU", native_configurations_only=True), report)
        matrix.assert_called_once()
        engine.embed.assert_not_called()
        self.assertNotIn("retrieval", report)
        instance.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
