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

    def test_new_retrieval_api_workflows_validate_with_installed_host(self):
        rag_module = importlib.import_module("file_host_fixture.nodes.rag")
        agent_module = importlib.import_module("file_host_fixture.nodes.agent_config")
        classes = {"LLMMediaSources": rag_module.LLMMediaSources,
                   "LLMRagConfig": self.rag_config,
                   "LLMAgentConfig": agent_module.LLMAgentConfig}
        for cls in classes.values():
            cls.GET_SCHEMA()
        with patch.dict(self.host["nodes"].NODE_CLASS_MAPPINGS, classes):
            for name in ("mixed-media-rag.json", "persistent-rag.json"):
                with self.subTest(recipe=name):
                    prompt = json.loads((ROOT / "examples/api" / name).read_text(encoding="utf-8"))["prompt"]
                    # Provider model options depend on private live connection
                    # state; only this existing provider node is prevalidated.
                    validated = {"4": (True, [], "4")}
                    class Provider:
                        RETURN_TYPES = ("LLM_PROVIDER",)
                    with patch.dict(self.host["nodes"].NODE_CLASS_MAPPINGS, {"LLMProvider": Provider}):
                        result = asyncio.run(self.host["validate_inputs"]("recipe", prompt, "5", validated))
                    self.assertTrue(result[0], result)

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

        with patch.object(documents, "document_fingerprint", side_effect=fingerprint), \
             patch.object(documents, "model_fingerprint", side_effect=fingerprint):
            asyncio.run(exercise())
        self.assertEqual(len(worker_threads), 2)
        self.assertTrue(all(thread != loop_thread for thread in worker_threads))
