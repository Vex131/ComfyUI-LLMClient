"""Native visual consolidation and modality execution, with no model inference."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import services
import services.retrieval
import services.retrieval.native
from services.retrieval.models import ModelProfile
from services.retrieval.native import index_config_identity, normalize_config
from services.retrieval.native_media import _ConfiguredMediaEngine


class VisualRagTests(unittest.TestCase):
    def setUp(self):
        custom = lambda _: types.SimpleNamespace(
            Input=lambda *a, **kw: None, Output=lambda *a, **kw: None)
        io = types.SimpleNamespace(ComfyNode=object, Custom=custom, NodeOutput=lambda *v: v)
        modules = {
            "visual_fixture": types.ModuleType("visual_fixture"),
            "visual_fixture.nodes": types.ModuleType("visual_fixture.nodes"),
            "visual_fixture.services": services,
            "visual_fixture.services.retrieval": services.retrieval,
            "visual_fixture.services.retrieval.native": services.retrieval.native,
            "comfy_api": types.ModuleType("comfy_api"),
            "comfy_api.latest": types.ModuleType("comfy_api.latest"),
        }
        modules["comfy_api.latest"].io = io
        self.modules = patch.dict(sys.modules, modules)
        self.modules.start()
        self.addCleanup(self.modules.stop)
        root = Path(__file__).resolve().parents[1]
        for name in ("rag_modalities", "rag"):
            spec = importlib.util.spec_from_file_location(
                "visual_fixture.nodes." + name, root / "nodes" / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            setattr(self, name, module)

    def test_image_video_and_combined_normalize_to_existing_contract(self):
        for images, videos, expected in (
            (True, False, ["image"]), (False, True, ["video"]),
            (True, True, ["image", "video"]),
        ):
            visual = {"visual_model": "clip", "index_images": images, "index_videos": videos}
            actual = self.rag.LLMRagConfigV3.execute(visual_rag=visual)[0]
            legacy = self.rag.LLMRagConfigV2.execute(
                image_rag={"visual_model": "clip"} if images else None,
                video_rag={"visual_model": "clip"} if videos else None)[0]
            self.assertEqual(actual, legacy)
            self.assertEqual(actual["native_modalities"], expected)
            self.assertEqual(index_config_identity(actual), index_config_identity(legacy))

    def test_document_visual_audio_connections_preserve_independent_execution(self):
        config = self.rag.LLMRagConfigV3.execute(
            document_rag={"embedding_model_path": "local", "device": "CPU",
                          "chunk_size": 800, "chunk_overlap": 150},
            visual_rag={"visual_model": "clip", "index_images": True, "index_videos": True,
                        "visual_execution": {"device": "GPU", "execution_profile": "approved"}},
            audio_rag={"audio_model": "clap", "audio_execution": {"device": "CPU"}})[0]
        self.assertEqual(config["device"], "CPU")
        self.assertEqual(config["visual_execution"]["device"], "GPU")
        self.assertEqual(config["audio_execution"]["device"], "CPU")
        self.assertEqual(config["native_modalities"], ["document", "image", "video", "audio"])
        normalize_config(config)

    def test_inactive_invalid_and_legacy_socket_rejected(self):
        for flags in ((False, False), (1, False), (True, None)):
            with self.assertRaisesRegex(ValueError, "index_images|true or false"):
                self.rag_modalities.LLMVisualRagConfig.execute(
                    "clip", index_images=flags[0], index_videos=flags[1])
        with self.assertRaisesRegex(ValueError, "Use visual_rag"):
            self.rag.LLMRagConfigV3.execute(image_rag={"visual_model": "clip"})
        with self.assertRaisesRegex(ValueError, "Connect at least one"):
            self.rag.LLMRagConfigV3.execute()

    def test_legacy_device_profile_conflicts_are_actionable(self):
        with self.assertRaisesRegex(ValueError, "execution settings conflict"):
            self.rag.LLMRagConfigV2.execute(
                image_rag={"visual_model": "clip", "visual_execution": {"device": "CPU"}},
                video_rag={"visual_model": "clip", "visual_execution": {"device": "GPU"}})

    def test_runtime_receives_modality_device_and_profile(self):
        for visual, audio in (("CPU", "GPU"), ("GPU", "CPU")):
            engine = Mock()
            engine.registry.lookup.side_effect = lambda model: ModelProfile(
                model, "multimodal", "clap" if model == "audio" else "clip", 512)
            configured = _ConfiguredMediaEngine(engine, {
                "visual_execution": {"device": visual, "execution_profile": "visual-profile"},
                "audio_execution": {"device": audio},
            })
            for model, device, options in (
                ("visual", visual, {"execution_profile": "visual-profile"}),
                ("audio", audio, {}),
            ):
                configured.embed(model, "text", ["query"], device="GPU")
                self.assertEqual(engine.embed.call_args.kwargs["device"], device)
                self.assertEqual(engine.embed.call_args.kwargs["config"], options)
            self.assertIs(configured.runtime, engine.runtime)

    def test_device_does_not_invalidate_representation_and_precision_rejected(self):
        config = {"visual_model": "clip", "native_modalities": ["image"]}
        cpu = dict(config, visual_execution={"device": "CPU"})
        gpu = dict(config, visual_execution={"device": "GPU", "execution_profile": "approved"})
        self.assertEqual(index_config_identity(cpu), index_config_identity(gpu))
        for execution in ({"device": "cuda:0"}, {"device": "CPU", "precision": "fp16"}):
            with self.assertRaisesRegex(ValueError, "visual_execution"):
                normalize_config(dict(config, visual_execution=execution))


if __name__ == "__main__":
    unittest.main()
