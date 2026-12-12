"""Exercise installed host validation/filtering without importing its running server."""
import ast
import asyncio
import importlib
import importlib.util
import inspect
import math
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

    def test_loader_legacy_and_canonical_pass_validation_and_filtering(self):
        for name in ("file_path", "document_path"):
            with self.subTest(name=name):
                prompt = {"1": {"class_type": "LLMLoadDocuments", "inputs": {name: "a.txt"}}}
                result = asyncio.run(self.host["validate_inputs"]("p", prompt, "1", {}))
                self.assertTrue(result[0], result)
                values, _, _ = self.host["get_input_data"](prompt["1"]["inputs"], self.loader, "1")
                self.assertEqual(values[name], ["a.txt"])
                self.assertEqual(self.loader.execute(**{name: values[name][0]}).result[0],
                                 {"file_path": "a.txt"})
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.loader.execute(file_path="a", document_path="b")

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
                    "reasoning_effort": "default", "image_labels": True,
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
