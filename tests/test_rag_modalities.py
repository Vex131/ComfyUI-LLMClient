"""Coordinator compatibility and optional modality normalization."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import services
import services.retrieval
import services.retrieval.native


class ModalityConfigTests(unittest.TestCase):
    def test_coordinator_preserves_legacy_identity_and_validates_modalities(self):
        def custom(_):
            return types.SimpleNamespace(Input=lambda *a, **kw: None,
                                         Output=lambda *a, **kw: None)
        io = types.SimpleNamespace(ComfyNode=object, Custom=custom, NodeOutput=lambda *v: v)
        root = Path(__file__).resolve().parents[1]
        modules = {
            "rag_fixture": types.ModuleType("rag_fixture"),
            "rag_fixture.nodes": types.ModuleType("rag_fixture.nodes"),
            "rag_fixture.services": services,
            "rag_fixture.services.retrieval": services.retrieval,
            "rag_fixture.services.retrieval.native": services.retrieval.native,
            "comfy_api": types.ModuleType("comfy_api"),
            "comfy_api.latest": types.ModuleType("comfy_api.latest"),
        }
        modules["comfy_api.latest"].io = io
        with patch.dict(sys.modules, modules):
            for name in ("rag_modalities", "rag"):
                spec = importlib.util.spec_from_file_location(
                    "rag_fixture.nodes." + name, root / "nodes" / (name + ".py"))
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                spec.loader.exec_module(module)
            with patch.object(module.rag, "resolve_model", return_value="model"):
                node = module.LLMRagConfig
                model = {"embedding_model": "fixture"}
                legacy = node.execute(model, device="CPU")[0]
                equivalent = node.execute(model, device="CPU",
                                          document_rag={"chunk_size": 800, "chunk_overlap": 150})[0]
                self.assertEqual({k: v for k, v in equivalent.items() if k != "native_modalities"}, legacy)
                self.assertEqual(services.retrieval.native.index_config_identity(legacy),
                                 services.retrieval.native.index_config_identity(equivalent))
                document = sys.modules["rag_fixture.nodes.rag_modalities"].LLMDocumentRagConfig.execute(
                    model, device="CPU")[0]
                document_config = node.execute(model, document_rag=document)[0]
                self.assertEqual(document_config["native_modalities"], ["document"])
                self.assertEqual({k: v for k, v in document_config.items() if k != "native_modalities"}, legacy)
                configured = node.execute(model, image_rag={"visual_model": "clip"},
                                          video_rag={"visual_model": "clip"},
                                          audio_rag={"audio_model": "clap"})[0]
                self.assertEqual(configured["visual_model"], "clip")
                self.assertEqual(configured["audio_model"], "clap")
                self.assertEqual(configured["native_modalities"], ["document", "image", "video", "audio"])
                with patch.object(module.rag, "resolve_model", side_effect=AssertionError("unrelated model")):
                    media_only = node.execute(image_rag={"visual_model": "clip"})[0]
                    self.assertEqual(media_only["embedding_model_path"], "")
                mixed_legacy = node.execute(model, image_rag={"visual_model": "clip"})[0]
                self.assertEqual(mixed_legacy["embedding_model_path"], "model")
                self.assertEqual(mixed_legacy["native_modalities"], ["document", "image"])
                self.assertNotEqual(services.retrieval.native.index_config_identity(configured),
                                    services.retrieval.native.index_config_identity(legacy))
                with self.assertRaisesRegex(ValueError, "same visual model"):
                    node.execute(model, image_rag={"visual_model": "a"},
                                 video_rag={"visual_model": "b"})
                with self.assertRaises(ValueError):
                    node.execute(model, document_rag={"chunk_size": 80, "chunk_overlap": 80})


if __name__ == "__main__":
    unittest.main()
