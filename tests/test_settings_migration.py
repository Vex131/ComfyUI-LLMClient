import importlib.util
import math
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from providers import workflow_context


class SettingsMigrationTests(unittest.TestCase):
    def test_agent_config_schema_and_legacy_precedence(self):
        def field(name, **kwargs):
            return SimpleNamespace(name=name, **kwargs)

        io = SimpleNamespace(ComfyNode=object, Schema=lambda **kw: SimpleNamespace(**kw),
                             String=SimpleNamespace(Input=field), Combo=SimpleNamespace(Input=field),
                             Boolean=SimpleNamespace(Input=field), Int=SimpleNamespace(Input=field),
                             Custom=lambda _: SimpleNamespace(Output=field), NodeOutput=lambda *v: v,
                             Hidden=SimpleNamespace(unique_id="UNIQUE_ID", prompt="PROMPT"))
        names = ("migration_test", "migration_test.nodes", "migration_test.nodes.rag",
                 "migration_test.providers", "comfy_api", "comfy_api.latest")
        modules = {name: ModuleType(name) for name in names}
        modules["migration_test.nodes.rag"].LLMRagConfigType = SimpleNamespace(Input=field)
        modules["migration_test.providers"].workflow_context = workflow_context
        modules["comfy_api.latest"].io = io
        spec = importlib.util.spec_from_file_location(
            "migration_test.nodes.agent_config", Path(__file__).resolve().parents[1] / "nodes" / "agent_config.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(module)
            node = module.LLMAgentConfig
            fields = node.define_schema().inputs
            names = [f.name for f in fields]
            self.assertNotIn("json_hint", names)
            self.assertNotIn("schema_enforcement", names)
            self.assertNotIn("schema_retries", names)
            self.assertEqual(next(f for f in fields if f.name == "output_format").options, ["text", "json"])
            self.assertEqual(next(f for f in fields if f.name == "json_schema").default, "")
            self.assertEqual(next(f for f in fields if f.name == "json_enforcement").default, "auto")
            self.assertEqual(next(f for f in fields if f.name == "json_retries").default, 1)
            start = names.index("assets_tool")
            self.assertEqual(names[start:start + 4],
                             ["assets_tool", "inspect_workflow_tool", "web_tool", "allow_local_web"])
            inspect_switch = next(f for f in fields if f.name == "inspect_workflow_tool")
            self.assertNotEqual(getattr(inspect_switch, "display_name", None), "inspect workflow")
            self.assertNotIn("target_model", names)
            self.assertNotIn("workflow_context", names)
            registration = next(f for f in fields if f.name == "tool_registration")
            self.assertEqual(names[names.index("tool_mode") - 1], "tool_registration")
            self.assertEqual(registration.options, ["dynamic", "static", "discovery"])
            self.assertEqual(registration.default, "dynamic")
            self.assertTrue(registration.optional)
            self.assertTrue(registration.advanced)
            self.assertIn("Current execution permissions are enforced separately", registration.tooltip)
            self.assertIn("additional model calls", registration.tooltip)
            self.assertIn("No guaranteed KV reuse", registration.tooltip)
            switch = next(f for f in fields if f.name == "include_workflow_context")
            self.assertFalse(switch.default)
            self.assertTrue(switch.advanced)
            args = ("prompt", "text", True, True, "auto", 18)
            self.assertEqual(node.execute(*args)[0]["tool_registration"], "dynamic")
            config = node.execute(*args)[0]
            self.assertEqual((config["json_schema"], config["json_enforcement"], config["json_retries"]),
                             ("", "auto", 1))
            self.assertFalse({"json_hint", "schema_enforcement", "schema_retries"} & config.keys())
            old_api_inputs = dict(system_prompt="prompt", output_format="text",
                                  assets_tool=True, web_tool=True, tool_mode="auto", max_iterations=18)
            self.assertNotIn("tool_registration", old_api_inputs)
            self.assertEqual(node.execute(**old_api_inputs)[0]["tool_registration"], "dynamic")
            for strategy in ("dynamic", "static", "discovery"):
                with self.subTest(strategy=strategy):
                    self.assertEqual(node.execute(*args, tool_registration=strategy)[0]["tool_registration"], strategy)
            for invalid in ("unknown", "", None, False, 42, [], {}, ["static"]):
                with self.subTest(invalid=invalid):
                    self.assertEqual(node.execute(*args, tool_registration=invalid)[0]["tool_registration"], "dynamic")
            old = node.execute(*args, workflow_tool=True, workflow_context="auto", target_model="old")[0]
            self.assertTrue(old["inspect_workflow_tool"])
            self.assertTrue(old["include_workflow_context"])
            self.assertNotIn("target_model", old)
            new = node.execute(*args, workflow_tool=True, workflow_context="auto",
                               inspect_workflow_tool=False, include_workflow_context=False)[0]
            self.assertFalse(new["inspect_workflow_tool"])
            self.assertFalse(new["include_workflow_context"])
            for mode in ("manual", "disabled"):
                self.assertFalse(node.execute(*args, workflow_context=mode)[0]["include_workflow_context"])
            node.hidden = SimpleNamespace(unique_id="7", prompt={
                "7": {"inputs": {"workflow_tool": True, "workflow_context": "auto",
                                  "target_model": "never forwarded", "unrelated": "never read"}},
                "8": {"inputs": {"workflow_context": "manual"}}})
            legacy = node.execute(*args)[0]
            self.assertTrue(legacy["inspect_workflow_tool"])
            self.assertTrue(legacy["include_workflow_context"])
            self.assertNotIn("target_model", legacy)
            canonical = node.execute(*args, inspect_workflow_tool=False, include_workflow_context=False)[0]
            self.assertFalse(canonical["inspect_workflow_tool"])
            self.assertFalse(canonical["include_workflow_context"])
            self.assertTrue(math.isnan(node.fingerprint_inputs()))
            self.assertFalse(node.fingerprint_inputs(inspect_workflow_tool=False, include_workflow_context=False))
            self.assertTrue(math.isnan(node.fingerprint_inputs(workflow_tool=True, workflow_context="disabled")))

    def test_legacy_extraction_accepts_only_local_typed_constants(self):
        hidden = SimpleNamespace(unique_id=1, prompt={
            "1": {"inputs": {"workflow_tool": [2, 0], "workflow_context": ["3", 0], "other": True}},
            "2": {"inputs": {"workflow_tool": True, "workflow_context": "auto"}}})
        self.assertEqual(workflow_context.legacy_settings_for(hidden), {})
        hidden.prompt["1"]["inputs"] = {"workflow_tool": 1, "workflow_context": "other"}
        self.assertEqual(workflow_context.legacy_settings_for(hidden), {})
        self.assertEqual(workflow_context.legacy_settings_for(None), {})


class ChatLegacySettingsTests(unittest.IsolatedAsyncioTestCase):
    async def test_hidden_alias_and_canonical_precedence(self):
        from test_timeouts import load_nodes
        from unittest.mock import AsyncMock

        node = load_nodes()["chat"].LLMChat
        node.hidden = SimpleNamespace(unique_id="7", prompt={"7": {"inputs": {
            "workflow_context": "auto", "target_model": "never forwarded"}}})
        with patch.object(node, "_execute", new_callable=AsyncMock, return_value=("ok",)) as execute:
            await node.execute({"base_url": "http://localhost", "model": "m"}, "system", "prompt")
            self.assertIs(execute.call_args.args[-1], True)
            await node.execute({"base_url": "http://localhost", "model": "m"}, "system", "prompt",
                               include_workflow_context=False)
            self.assertIs(execute.call_args.args[-1], False)
            await node.execute({"base_url": "http://localhost", "model": "m"}, "system", "prompt",
                               workflow_context="manual")
            self.assertIs(execute.call_args.args[-1], False)
        self.assertTrue(math.isnan(await node.fingerprint_inputs()))
        self.assertFalse(await node.fingerprint_inputs(include_workflow_context=False))
        self.assertTrue(math.isnan(await node.fingerprint_inputs(workflow_context="auto")))


if __name__ == "__main__":
    unittest.main()
