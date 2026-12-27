"""Exercise installed host validation/filtering without importing its running server."""
import ast
import asyncio
import importlib
import importlib.util
import inspect
import math
import json
import os
import sys
import threading
import traceback
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
HOST = Path(os.environ.get("COMFYUI_TEST_ROOT", str(Path.home() / "ComfyUI")))


@unittest.skipUnless((HOST / "execution.py").is_file(), "installed ComfyUI source unavailable")
class HostFileCompatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(HOST))
        from comfy_api.latest import _io, io
        from comfy_api.internal import (_ComfyNodeInternal, first_real_override, is_class,
                                        make_locked_method_func)
        from comfy_execution.utils import CurrentNodeContext
        from comfy_execution.graph import get_input_info
        from comfy_execution.graph_utils import ExecutionBlocker, is_link
        from comfy_execution.validation import validate_node_input

        package = ModuleType("file_host_fixture")
        package.__path__ = [str(ROOT)]
        node_package = ModuleType("file_host_fixture.nodes")
        node_package.__path__ = [str(ROOT / "nodes")]
        management = ModuleType("comfy.model_management")
        management.processing_interrupted = lambda: False
        management.throw_exception_if_processing_interrupted = lambda: None
        cls.modules = patch.dict(sys.modules, {
            "file_host_fixture": package,
            "file_host_fixture.nodes": node_package,
            "comfy.model_management": management,
        })
        cls.modules.start()
        try:
            cls.loader = importlib.import_module("file_host_fixture.nodes.rag").LoadDocuments
            cls.generate = importlib.import_module("file_host_fixture.nodes.generate").LLMGenerate
            cls.rag_config = importlib.import_module("file_host_fixture.nodes.rag").LLMRagConfig
            cls.loader.GET_SCHEMA()
            cls.generate.GET_SCHEMA()
            cls.io = io
            tree = ast.parse((HOST / "execution.py").read_text(encoding="utf-8"))
            functions = [node for node in tree.body
                         if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                         and node.name in ("get_input_data", "validate_inputs",
                                           "_async_map_node_over_list", "resolve_map_node_over_list_results")]
            namespace = {
                "_io": _io, "io": io, "_ComfyNodeInternal": _ComfyNodeInternal,
                "first_real_override": first_real_override, "get_input_info": get_input_info,
                "ExecutionBlocker": ExecutionBlocker, "is_link": is_link,
                "validate_node_input": validate_node_input, "inspect": inspect,
                "sys": sys, "traceback": traceback,
                "asyncio": asyncio, "is_class": is_class, "make_locked_method_func": make_locked_method_func,
                "CurrentNodeContext": CurrentNodeContext,
                "nodes": SimpleNamespace(NODE_CLASS_MAPPINGS={
                    "LLMLoadDocuments": cls.loader, "LLMGenerate": cls.generate}),
            }
            exec(compile(ast.Module(body=functions, type_ignores=[]),
                         str(HOST / "execution.py"), "exec"), namespace)
            cls.host = namespace
        except Exception:
            cls.modules.stop()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.modules.stop()
        sys.path.remove(str(HOST))

    def test_loader_exposes_only_current_path(self):
        self.assertEqual([field.id for field in self.loader.define_schema().inputs], ["file_path"])
        prompt = {"1": {"class_type": "LLMLoadDocuments", "inputs": {"file_path": "a.txt"}}}
        result = asyncio.run(self.host["validate_inputs"]("p", prompt, "1", {}))
        self.assertTrue(result[0], result)
        values, _, _ = self.host["get_input_data"](prompt["1"]["inputs"], self.loader, "1")
        self.assertEqual(values["file_path"], ["a.txt"])
        self.assertEqual(self.loader.execute(file_path="a.txt").result[0], {"file_path": "a.txt"})
        with self.assertRaises(TypeError):
            self.loader.execute(document_path="a.txt")

    def test_legacy_media_sources_remains_registered_and_deprecated(self):
        module = importlib.import_module("file_host_fixture.nodes.rag")
        schema = module.LLMMediaSources.GET_SCHEMA()
        self.assertEqual(schema.node_id, "LLMMediaSources")
        self.assertTrue(schema.is_deprecated)
        self.assertEqual([entry.id for entry in schema.inputs], ["source_path", "annotation"])

    def test_compact_rag_schema_and_execution_keep_legacy_separate(self):
        module = importlib.import_module("file_host_fixture.nodes.rag")
        legacy = self.rag_config.GET_SCHEMA()
        compact = module.LLMRagConfigV2.GET_SCHEMA()
        self.assertEqual(legacy.node_id, "LLMRagConfig")
        self.assertTrue(legacy.is_deprecated)
        self.assertTrue(compact.is_deprecated)
        current = module.LLMRagConfigV3.GET_SCHEMA()
        self.assertFalse(current.is_deprecated)
        self.assertEqual([field.id for field in current.inputs][:6], [
            "document_rag", "visual_rag", "audio_rag", "top_k", "retrieval", "persistence"])
        self.assertEqual([field.id for field in compact.inputs], [
            "document_rag", "image_rag", "video_rag", "audio_rag", "top_k",
            "retrieval", "persistence", "candidate_count", "context_bytes", "neighbor_count",
            "context_tokens", "media_limit", "lexical_candidates", "semantic_candidates",
            "rerank_candidates",
        ])
        self.assertTrue({"embedding_model", "device", "verification", "media_sources"}
                        <= {field.id for field in legacy.inputs})
        with self.assertRaisesRegex(ValueError, "Connect at least one"):
            module.LLMRagConfigV2.execute()
        image = {"visual_model": "clip"}
        result = module.LLMRagConfigV2.execute(image_rag=image, top_k=3).result[0]
        self.assertEqual(result["native_modalities"], ["image"])
        self.assertEqual(result["embedding_model_path"], "")
        self.assertEqual(result["top_k"], 3)
        config = {"chunk_size": 900, "chunk_overlap": 100,
                  "embedding_model_path": "fixture-local", "device": "CPU"}
        result = module.LLMRagConfigV2.execute(document_rag=config).result[0]
        self.assertEqual(result["native_modalities"], ["document"])
        self.assertEqual(result["chunk_size"], 900)

    def test_compact_rag_api_link_validation_and_resolution(self):
        module = importlib.import_module("file_host_fixture.nodes.rag")
        modalities = importlib.import_module("file_host_fixture.nodes.rag_modalities")
        classes = {"LLMRagConfigV2": module.LLMRagConfigV2,
                   "LLMImageRagConfig": modalities.LLMImageRagConfig}
        for cls in classes.values():
            cls.GET_SCHEMA()
        prompt = {
            "1": {"class_type": "LLMImageRagConfig", "inputs": {"visual_model": "clip"}},
            "2": {"class_type": "LLMRagConfigV2", "inputs": {
                "image_rag": ["1", 0], "top_k": 3}},
        }
        with patch.dict(self.host["nodes"].NODE_CLASS_MAPPINGS, classes):
            validation = asyncio.run(self.host["validate_inputs"]("p", prompt, "2", {}))
            self.assertTrue(validation[0], validation)
            cache = SimpleNamespace(get_cache=lambda node, _: SimpleNamespace(
                outputs=[({"visual_model": "clip"},)]))
            values, _, _ = self.host["get_input_data"](
                prompt["2"]["inputs"], module.LLMRagConfigV2, "2", execution_list=cache)
        self.assertEqual(values["image_rag"], ({"visual_model": "clip"},))
        self.assertEqual(module.LLMRagConfigV2.execute(
            image_rag=values["image_rag"][0], top_k=values["top_k"][0]
        ).result[0]["native_modalities"], ["image"])

    def test_historical_audio_prompt_keeps_its_registered_schema(self):
        modalities = importlib.import_module("file_host_fixture.nodes.rag_modalities")
        legacy = modalities.LLMAudioRagConfig
        schema = legacy.GET_SCHEMA()
        self.assertTrue(schema.is_deprecated)
        self.assertEqual([field.id for field in schema.inputs], ["audio_model"])
        classes = {"LLMAudioRagConfig": legacy}
        prompt = {"1": {"class_type": "LLMAudioRagConfig",
                        "inputs": {"audio_model": "trusted-custom-clap"}}}
        with patch.dict(self.host["nodes"].NODE_CLASS_MAPPINGS, classes):
            result = asyncio.run(self.host["validate_inputs"]("legacy", prompt, "1", {}))
            self.assertTrue(result[0], result)
            values, _, _ = self.host["get_input_data"](prompt["1"]["inputs"], legacy, "1")
            self.assertEqual(values["audio_model"], ["trusted-custom-clap"])
        self.assertEqual(legacy.execute("trusted-custom-clap").result[0],
                         {"audio_model": "trusted-custom-clap"})
        for node in (modalities.LLMImageRagConfig, modalities.LLMVideoRagConfig):
            self.assertTrue(node.GET_SCHEMA().is_deprecated)

    def test_new_retrieval_api_workflows_validate_with_installed_host(self):
        rag_module = importlib.import_module("file_host_fixture.nodes.rag")
        agent_module = importlib.import_module("file_host_fixture.nodes.agent_config")
        modalities = importlib.import_module("file_host_fixture.nodes.rag_modalities")
        model_config = importlib.import_module("file_host_fixture.nodes.config")
        video_config = importlib.import_module("file_host_fixture.nodes.video_config")
        classes = {"LLMMediaSources": rag_module.LLMMediaSources,
                    "LLMRagConfig": self.rag_config,
                    "LLMRagConfigV2": rag_module.LLMRagConfigV2,
                    "LLMRagConfigV3": rag_module.LLMRagConfigV3,
                   "LLMAgentConfig": agent_module.LLMAgentConfig,
                   "LLMModelConfig": model_config.LLMModelConfig,
                   "LLMVideoConfig": video_config.LLMVideoConfig,
                   **{name: getattr(modalities, name) for name in (
                       "LLMDocumentRagConfig", "LLMImageRagConfig",
                        "LLMVideoRagConfig", "LLMAudioRagConfig", "LLMAudioRagConfigV2",
                        "LLMVisualRagConfig")}}
        for cls in classes.values():
            cls.GET_SCHEMA()
        with patch.dict(self.host["nodes"].NODE_CLASS_MAPPINGS, classes):
            for name in ("mixed-media-rag.json", "persistent-rag.json",
                         "modular-document-rag.json", "video-audio-rag.json"):
                with self.subTest(recipe=name):
                    prompt = json.loads((ROOT / "examples/api" / name).read_text(encoding="utf-8"))["prompt"]
                    # Provider model options depend on private live connection
                    # state; only this existing provider node is prevalidated.
                    validated = {key: (True, [], key) for key, node in prompt.items()
                                 if node["class_type"] in ("LLMProvider", "LoadVideo")}
                    class Provider:
                        RETURN_TYPES = ("LLM_PROVIDER",)
                    class Video:
                        RETURN_TYPES = ("VIDEO",)
                    for node in prompt.values():
                        node_class = classes.get(node["class_type"])
                        inputs = node["inputs"]
                        if node_class is not None and any(
                                name in inputs for name in ("embedding_model", "retrieval", "persistence")):
                            values, _, _ = self.host["get_input_data"](inputs, node_class, "fixture")
                            for field in ("embedding_model", "retrieval", "persistence"):
                                if field in inputs:
                                    self.assertIn(field, values, "Use flattened host DynamicCombo inputs: " + name)
                    target = next(key for key, node in prompt.items() if node["class_type"] == "LLMGenerate")
                    with patch.dict(self.host["nodes"].NODE_CLASS_MAPPINGS,
                                    {"LLMProvider": Provider, "LoadVideo": Video}):
                        result = asyncio.run(self.host["validate_inputs"]("recipe", prompt, target, validated))
                    self.assertTrue(result[0], (result, validated))

    def test_rag_optional_policy_and_stage_controls_serialize_with_host_schema(self):
        rag_module = importlib.import_module("file_host_fixture.nodes.rag")
        settings = importlib.import_module("file_host_fixture.services.retrieval.settings")
        trusted = settings._validate_settings({})
        trusted["verification"] = {"profiles": {"fixture": {
            "resource_policy": "operator_isolated", "max_context": 8192,
            "model": {"base_url": "http://fixture.invalid/v1", "model": "fixture"},
            "model_config": {"max_output_tokens": 512}}}}
        with patch.object(rag_module.rag, "resolve_model", return_value="fixture-local"), \
                patch.object(settings, "load_settings", return_value=trusted):
            legacy = self.rag_config.execute({"embedding_model": "fixture"}, device="CPU").result[0]
            self.assertNotIn("verification", legacy)
            self.assertNotIn("lexical_candidates", legacy)
            selected = self.rag_config.execute(
                {"embedding_model": "fixture"}, device="CPU",
                retrieval={"retrieval": "hybrid_rerank", "reranking_device": "GPU",
                           "reranking_precision": "bf16", "reranking_instruction": "Find completed work"},
                lexical_candidates=12, semantic_candidates=16, rerank_candidates=8,
                verification={"verification": "profile", "profile": "fixture",
                              "evidence_policy": "strict", "evidence_selection": "support_or_contradict"}
            ).result[0]
        reloaded = json.loads(json.dumps(selected))
        self.assertEqual(reloaded["verification"]["evidence_policy"], "strict")
        self.assertEqual(reloaded["verification"]["accepted_classes"], ["supporting", "contradictory"])
        self.assertEqual(reloaded["device"], "CPU")
        self.assertEqual(reloaded["retrieval"]["reranking_device"], "GPU")
        self.assertEqual((reloaded["lexical_candidates"], reloaded["semantic_candidates"],
                          reloaded["rerank_candidates"]), (12, 16, 8))
        self.assertEqual([field.id for field in self.rag_config.define_schema().inputs][:3],
                         ["embedding_model", "top_k", "device"])

    def test_generate_file_link_is_host_typed_and_resolved(self):
        class Model:
            RETURN_TYPES = ("LLM_PROVIDER",)
        self.host["nodes"].NODE_CLASS_MAPPINGS["Model"] = Model
        # Prevalidated source nodes keep this fixture independent of host execution.
        for socket in ("files",):
            prompt = {
                "1": {"class_type": "LLMLoadDocuments", "inputs": {"file_path": "a.txt"}},
                "2": {"class_type": "Model", "inputs": {}},
                "3": {"class_type": "LLMGenerate", "inputs": {
                    "model": ["2", 0], "system_prompt": "", "prompt": "q", "seed": -1,
                    "reasoning_effort": "default",
                    "output_format": "text", "json_schema": "", "json_enforcement": "auto",
                    "json_retries": 1, "memory": False, "sessions": "", socket: ["1", 0]}},
            }
            validated = {"1": (True, [], "1"), "2": (True, [], "2")}
            result = asyncio.run(self.host["validate_inputs"]("p", prompt, "3", validated))
            self.assertTrue(result[0], result)
            cache = SimpleNamespace(get_cache=lambda node, _: SimpleNamespace(
                outputs=[({"file_path": "a.txt"},)]))
            values, _, _ = self.host["get_input_data"](prompt["3"]["inputs"], self.generate, "3",
                                                        execution_list=cache)
            self.assertEqual(values[socket][0]["file_path"], "a.txt")
            prompt["3"]["inputs"][socket] = ["2", 0]
            result = asyncio.run(self.host["validate_inputs"](
                "p", prompt, "3", {"1": (True, [], "1"), "2": (True, [], "2")}))
            self.assertFalse(result[0], result)
            self.assertTrue(any(e["type"] == "return_type_mismatch" for e in result[1]))

    def test_host_awaits_fingerprints_and_filesystem_work_is_off_loop(self):
        documents = importlib.import_module("file_host_fixture.services.documents")
        loop_thread = threading.get_ident()
        worker_threads = []

        def fingerprint(*args):
            worker_threads.append(threading.get_ident())
            return ("fingerprint",)

        async def exercise():
            cases = [
                (self.loader, {"file_path": ["a.txt"]}),
                (self.generate, {"files": [{"file_path": "a.txt"}], "seed": [1]}),
                (self.generate, {"files": [{"file_path": "a.txt"}], "seed": [1],
                              "agent_config": [{"rag_config": {"embedding_model_path": "model"}}]}),
                (self.rag_config, {"embedding_model": [{"embedding_model": documents.DIRECT_MODEL,
                                                        "embedding_model_path": "model"}]}),
            ]
            for node, inputs in cases:
                results = await self.host["_async_map_node_over_list"](
                    "p", "1", node, inputs, "fingerprint_inputs")
                values = await self.host["resolve_map_node_over_list_results"](results)
                self.assertEqual(len(values), 1)
                self.assertFalse(inspect.isawaitable(values[0]))
                if node is self.generate:
                    self.assertTrue(math.isnan(values[0]))

        native_media = importlib.import_module("file_host_fixture.services.retrieval.native_media")
        with patch.object(native_media, "file_sources_fingerprint", side_effect=fingerprint), \
             patch.object(documents, "model_fingerprint", side_effect=fingerprint):
            asyncio.run(exercise())
        self.assertEqual(len(worker_threads), 2)
        self.assertTrue(all(thread != loop_thread for thread in worker_threads))
