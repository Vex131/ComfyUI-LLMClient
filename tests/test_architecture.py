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


class CompatibilityImports(unittest.TestCase):
    def test_old_imports_are_same_module_not_parallel_state(self):
        for old, new in (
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
                self.assertIs(importlib.import_module(old), importlib.import_module(new))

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


class ExplicitNodeRegistry(unittest.TestCase):
    def load_registry(self):
        groups = {
            "agent_config": ["LLMAgentConfig"],
            "generate": ["LLMGenerate"], "config": ["LLMModelConfig"],
            "context": ["LLMContextManagement"], "extract": ["LLMPatternExtract", "LLMTypedPatternExtract"],
            "free_models": ["ComfyFreeModels"], "provider": ["LLMProvider"],
            "rag": ["LoadDocuments", "LLMRagConfig"], "unload": ["LLMUnload"],
            "text_preview": ["LLMTextPreview"],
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
        ])
        result = module.node_list()
        result.clear()
        self.assertEqual(len(module.node_list()), 12)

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
