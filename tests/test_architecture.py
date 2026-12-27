"""Compatibility imports and explicit registration boundaries."""
import ast
import importlib
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class CurrentImports(unittest.TestCase):
    def test_retired_module_paths_are_absent(self):
        for old, new in (
            ("providers.agent", "core.agent.engine"),
            ("providers.context", "core.context"),
            ("providers.memory", "core.memory"),
            ("providers.stats", "core.stats"),
            ("providers.credstore", "core.security.credstore"),
            ("providers.rag", "services.documents"),
            ("providers.windows_asyncio", "services.platform"),
            ("providers.workflow", "core.workflow.workflow"),
            ("providers.workflow_context", "core.workflow.context"),
            ("providers.workflow_frontend", "core.workflow.frontend"),
            ("providers.workflow_profiles", "core.workflow.profiles"),
            ("providers.webfetch", "services.webfetch"),
            ("providers.websearch", "services.websearch"),
            ("providers.extract", "services.extract"),
        ):
            with self.subTest(old=old):
                self.assertIsNone(importlib.util.find_spec(old))
                self.assertIsNotNone(importlib.util.find_spec(new))

    def test_profile_resources_have_not_moved(self):
        from core.workflow.profiles import _MANIFEST
        self.assertEqual(_MANIFEST, ROOT / "resources" / "workflow_profiles" / "manifest.json")
        self.assertTrue(_MANIFEST.is_file())

    def test_http_paths_and_methods_are_preserved(self):
        tree = ast.parse((ROOT / "api" / "routes.py").read_text(encoding="utf-8"))
        routes = []
        for function in tree.body:
            if not isinstance(function, ast.AsyncFunctionDef):
                continue
            for decorator in function.decorator_list:
                if (isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Attribute)
                        and decorator.func.attr in ("get", "post")):
                    routes.append((decorator.func.attr, ast.literal_eval(decorator.args[0])))
        self.assertEqual(routes, [
            ("post", "/llmclient/sessions"),
            ("post", "/llmclient/sessions/delete"),
            ("get", "/llmclient/embedding-models"),
            ("post", "/llmclient/embedding-models/download"),
            ("post", "/llmclient/test"),
            ("post", "/llmclient/unload-options"),
            ("post", "/llmclient/reasoning-options"),
            ("get", "/llmclient/secrets/status"),
            ("post", "/llmclient/secrets/llm"),
            ("post", "/llmclient/secrets/search"),
        ])


class CanonicalImports(unittest.TestCase):
    def test_runtime_does_not_import_compatibility_aliases(self):
        aliases = {"agent", "context", "credstore", "extract", "memory", "rag", "stats",
                   "webfetch", "websearch", "windows_asyncio", "workflow", "workflow_context",
                   "workflow_frontend", "workflow_profiles"}
        violations = []
        for folder in ("api", "core", "nodes", "services", "tools", "providers"):
            for file in (ROOT / folder).rglob("*.py"):
                for statement in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                    if isinstance(statement, ast.ImportFrom):
                        parts = (statement.module or "").split(".")
                        if "providers" in parts:
                            index = parts.index("providers")
                            imported = parts[index+1:index+2] or [a.name for a in statement.names]
                            if aliases.intersection(imported):
                                violations.append((str(file.relative_to(ROOT)), statement.lineno))
                    elif isinstance(statement, ast.Import):
                        for alias in statement.names:
                            parts = alias.name.split(".")
                            if "providers" in parts and aliases.intersection(parts[parts.index("providers")+1:]):
                                violations.append((str(file.relative_to(ROOT)), statement.lineno))
        self.assertEqual(violations, [])


class ProviderModuleBoundaries(unittest.TestCase):
    def test_facade_preserves_state_and_error_identity(self):
        from providers import client, state, errors, accounting, transport
        from providers.adapters import vllm, llamacpp, strata
        for name, owner in (
            ("_native_instances", state), ("_native_results", state),
            ("ContextOverflowError", errors), ("UnsupportedJSONError", errors),
            ("normalize_usage", accounting), ("resolve_key", transport),
            ("_vllm_sleep_levels", vllm), ("_router_states", llamacpp),
            ("_strata_count_body", strata),
        ):
            self.assertIs(getattr(client, name), getattr(owner, name))

    def test_provider_components_do_not_depend_on_facade(self):
        for file in (ROOT / "providers").rglob("*.py"):
            if file.name == "client.py":
                continue
            for stmt in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                if isinstance(stmt, ast.ImportFrom):
                    self.assertNotEqual((stmt.module or "").split(".")[-1], "client", str(file))
                    if stmt.level or stmt.module == "providers":
                        self.assertNotIn("client", [name.name for name in stmt.names], str(file))
                elif isinstance(stmt, ast.Import):
                    self.assertFalse(any(name.name.endswith("providers.client") for name in stmt.names), str(file))


class WorkflowModuleBoundaries(unittest.TestCase):
    def test_facade_reuses_graph_contracts_and_shared_protocol_parser(self):
        from core.workflow import workflow, schemas, graph, traversal, reporting, configured
        from core import protocol
        from core.agent import engine
        from core.workflow import context
        self.assertIs(workflow.safe_filename, schemas.safe_filename)
        self.assertIs(workflow.MODEL_NODES, schemas.MODEL_NODES)
        self.assertIs(workflow.WorkflowInspection._walk, traversal._walk)
        self.assertIs(workflow.WorkflowInspection._inspect, reporting._inspect)
        self.assertIs(workflow.WorkflowInspection.inspect, configured.inspect)
        self.assertIs(engine.parse_react, protocol.parse_react)
        self.assertIs(context.parse_react, protocol.parse_react)
        raw = {"1": {"class_type": "LLMGenerate", "inputs": {"prompt": "SECRET"}}}
        first = graph.sanitize_graph(raw, None, {})
        second = graph.sanitize_graph(raw, None, {})
        self.assertEqual(first.nodes, second.nodes)
        self.assertIsNot(first.nodes, second.nodes)
        self.assertNotIn("SECRET", repr(first))
        raw["1"]["class_type"] = "Other"
        self.assertEqual(first.nodes["1"]["class_type"], "LLMGenerate")

    def test_helpers_do_not_import_inspection_or_agent_engine(self):
        folder = ROOT / "core" / "workflow"
        for name in ("schemas", "graph", "frontend", "traversal", "reporting", "configured"):
            source = ast.parse((folder / (name + ".py")).read_text(encoding="utf-8"))
            for stmt in ast.walk(source):
                if isinstance(stmt, ast.ImportFrom):
                    self.assertNotEqual(stmt.module, "workflow", name)
                    self.assertNotIn("WorkflowInspection", [alias.name for alias in stmt.names], name)
        source = ast.parse((folder / "context.py").read_text(encoding="utf-8"))
        for stmt in ast.walk(source):
            if isinstance(stmt, ast.ImportFrom):
                self.assertNotIn("agent", (stmt.module or "").split("."))


class ExplicitNodeRegistry(unittest.TestCase):
    def load_registry(self):
        groups = {
            "agent_config": ["LLMAgentConfig"],
            "generate": ["LLMGenerate"], "config": ["LLMModelConfig"],
            "context": ["LLMContextManagement"], "extract": ["LLMPatternExtract", "LLMTypedPatternExtract", "LLMExtractOutput"],
            "free_models": ["ComfyFreeModels"], "provider": ["LLMProvider"],
            "rag": ["LoadDocuments", "LLMRagConfig", "LLMMediaSources", "LLMRagConfigV2", "LLMRagConfigV3"], "unload": ["LLMUnload"],
            "text_preview": ["LLMTextPreview"],
            "debug_config": ["LLMDebugConfig"],
            "video_config": ["LLMVideoConfig"],
            "image_config": ["LLMImageConfig"],
            "audio_config": ["LLMAudioConfig"],
            "rag_modalities": ["LLMDocumentRagConfig", "LLMImageRagConfig",
                               "LLMVideoRagConfig", "LLMAudioRagConfig", "LLMVisualRagConfig", "LLMAudioRagConfigV2"],
        }
        modules = {}
        for module_name, names in groups.items():
            module = ModuleType("registry_test." + module_name)
            for name in names:
                cls = type(name, (), {
                    "define_schema": classmethod(lambda cls: SimpleNamespace(node_id=cls.__name__)),
                })
                setattr(module, name, cls)
            # An imported node-shaped class must not be implicitly registered.
            module.Unrelated = type("Unrelated", (), {})
            modules[module.__name__] = module
        spec = importlib.util.spec_from_file_location("registry_test.registry", ROOT / "nodes" / "registry.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(module)
        return module

    def test_public_nodes_in_historical_order(self):
        module = self.load_registry()
        self.assertEqual([cls.__name__ for cls in module.node_list()], [
            "LLMProvider", "LLMModelConfig", "LLMContextManagement", "LLMGenerate",
            "LLMAgentConfig", "LoadDocuments", "LLMRagConfig",
            "LLMPatternExtract", "LLMTypedPatternExtract", "LLMUnload", "ComfyFreeModels", "LLMTextPreview",
            "LLMDebugConfig",
            "LLMVideoConfig",
            "LLMImageConfig",
            "LLMExtractOutput",
            "LLMMediaSources",
            "LLMDocumentRagConfig", "LLMImageRagConfig", "LLMVideoRagConfig", "LLMAudioRagConfig",
            "LLMAudioConfig",
            "LLMRagConfigV2",
            "LLMVisualRagConfig", "LLMRagConfigV3", "LLMAudioRagConfigV2",
        ])
        result = module.node_list()
        result.clear()
        self.assertEqual(len(module.node_list()), 26)

    def test_duplicate_or_invalid_ids_rejected(self):
        module = self.load_registry()
        first = module.NODE_CLASSES[0]
        with self.assertRaisesRegex(ValueError, "Duplicate node ID"):
            module.validate_nodes([first, first])
        invalid = SimpleNamespace(define_schema=lambda: SimpleNamespace(node_id=""))
        with self.assertRaisesRegex(ValueError, "nonempty"):
            module.validate_nodes([invalid])


if __name__ == "__main__":
    unittest.main()
