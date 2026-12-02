import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp

from providers import client, memory
from core.agent import engine, policy
from tests.test_timeouts import load_nodes


class GenerateTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.nodes = load_nodes()
        self.node = self.nodes["generate"].LLMGenerate
        self.model = {"base_url": "http://localhost", "model": "test"}

    def test_schema_and_canonical_ownership(self):
        fields = {item.name: item for item in self.node.define_schema().inputs}
        self.assertEqual([o.name for o in self.node.define_schema().outputs],
                         ["output", "reasoning", "session", "stats"])
        for name in ("system_prompt", "prompt", "json_schema"):
            self.assertTrue(fields[name].multiline)
            self.assertEqual(fields[name].default, "")
        self.assertTrue(fields["seed"].control_after_generate)
        self.assertEqual(fields["json_enforcement"].options, ["auto", "native", "local"])
        config = {f.name for f in self.nodes["config"].LLMModelConfig.define_schema().inputs}
        self.assertEqual(config, {"temperature", "top_p", "top_k", "max_output_tokens", "timeout_seconds"})
        self.assertEqual(fields["reasoning_effort"].default, "default")
        self.assertTrue(fields["image_labels"].default)
        self.assertFalse(getattr(fields["image_labels"], "optional", False))
        self.assertEqual(list(fields)[:4], ["model", "model_config", "agent_config", "context_management"])
        for name in ("system_prompt", "prompt"):
            self.assertTrue(fields[name].socketless)
            self.assertTrue(fields[name + "_input"].force_input)
            self.assertTrue(fields[name + "_input"].optional)
        self.assertFalse({"max_context", "max_tokens"} & config)
        management = {f.name for f in self.nodes["context"].LLMContextManagement.define_schema().inputs}
        self.assertEqual(management, {"max_context", "auto_compaction", "buffer",
                                      "keep_recent_tokens", "include_workflow_context"})

    async def test_moved_fields_shared_by_direct_and_agent(self):
        for config in (None, {}):
            target = self.nodes["chat"] if config is None else self.nodes["agent"]
            with patch.object(target, "run", new_callable=AsyncMock, return_value=("ok", "", "", "")) as run:
                await self.node.execute(self.model, agent_config=config, reasoning_effort="high", image_labels=False)
                args = run.call_args.args
                sampling = args[4] if config is None else args[3]
                self.assertEqual(sampling["reasoning_effort"], "high")
                self.assertFalse(sampling["image_labels"])
                await self.node.execute(self.model, agent_config=config)
                args = run.call_args.args
                sampling = args[4] if config is None else args[3]
                self.assertNotIn("reasoning_effort", client.build_chat_payload("m", [], sampling))
                self.assertTrue(sampling["image_labels"])

    async def test_connected_prompts_override_local_drafts_in_both_modes(self):
        for cfg in (None, {}):
            target = self.nodes["chat"] if cfg is None else self.nodes["agent"]
            with patch.object(target, "run", new_callable=AsyncMock, return_value=("ok", "", "", "")) as run:
                await self.node.execute(self.model, agent_config=cfg, system_prompt="draft system", prompt="draft user",
                                        system_prompt_input="", prompt_input="connected user")
                args = run.call_args.args
                if cfg is None:
                    self.assertEqual(args[1:3], ("", "connected user"))
                else:
                    self.assertEqual(args[1], "connected user")
                    self.assertEqual(args[2]["system_prompt"], "")

    async def test_direct_has_no_registry_or_agent_loop(self):
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None), \
             patch.object(client, "chat_stream", new_callable=AsyncMock, return_value=("answer", "thought")), \
             patch.object(engine, "run_loop", new_callable=AsyncMock) as loop, \
             patch.object(self.nodes["agent"], "ToolRegistry", side_effect=AssertionError("registry")):
            output = await self.node.execute(self.model, prompt="hello")
        self.assertEqual(output[:2], ("answer", "thought"))
        self.assertEqual([m["role"] for m in json.loads(output[2])], ["user", "assistant"])
        loop.assert_not_awaited()

    async def test_saved_session_switch_projects_history_and_invalidates_state(self):
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        captured = []

        async def agent_loop(_session, _base, _key, _model, messages, **kwargs):
            captured.append(list(messages))
            result = list(messages) + [
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call1", "type": "function",
                     "function": {"name": "web_fetch", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call1", "content": "result-data"},
                {"role": "assistant", "content": "agent answer"}]
            return {"messages": result, "final": "agent answer", "reasoning": ""}

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(memory, "session_directory", return_value=Path(temp)), \
             patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None), \
             patch.object(client, "chat_stream", new_callable=AsyncMock,
                          return_value=("direct answer", "")) as stream, \
             patch.object(engine, "run_loop", side_effect=agent_loop):
            identifier = memory.new_session()
            agent_cfg = {"tool_registration": "static", "assets_tool": False, "web_tool": True}
            first = await self.node.execute(self.model, prompt="agent question",
                                            agent_config=agent_cfg, memory=True, sessions=identifier)
            self.assertEqual(json.loads(first[2])[-1]["content"], "agent answer")
            path = memory._session_path("generate", identifier)
            entry = json.loads(path.read_text(encoding="utf-8"))
            entry["context_checkpoint"] = {"sentinel": True}
            entry["context_usage_anchor"] = {"sentinel": True}
            path.write_text(json.dumps(entry), encoding="utf-8")
            result = await self.node.execute(self.model, prompt="direct question",
                                             memory=True, sessions=identifier)
            sent = stream.call_args.args[3]["messages"]
            serialized = json.dumps(sent)
            self.assertIn("result-data", serialized)
            self.assertNotIn("tool_calls\":", serialized)
            self.assertNotIn("Application tool permission policy", serialized)
            self.assertEqual(json.loads(result[2])[-1]["content"], "direct answer")
            stored = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("context_checkpoint", stored)
            self.assertTrue(any("tool_calls" in item for item in stored["messages"]))
            await self.node.execute(self.model, prompt="back", agent_config=agent_cfg,
                                    memory=True, sessions=identifier)
            self.assertTrue(any("tool_calls" in item for item in captured[-1]))
            self.assertEqual(sum(policy.MARKER in item for item in captured[-1]), 1)

    async def test_invalid_agent_config_rejected(self):
        with self.assertRaisesRegex(ValueError, "Agent Config"):
            await self.node.execute(self.model, agent_config=[])

    async def test_saved_json_tool_history_remains_meaningful_in_direct_mode(self):
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        history = [
            {"role": "user", "content": "find it"},
            {"role": "assistant", "content": '{"tool":"web_fetch","args":{"url":"https://example.org"}}'},
            {"role": "user", "content": 'TOOL_RESULT(web_fetch): {"content":"json evidence"}'},
            {"role": "assistant", "content": '{"final":"found"}'},
            policy.event(["web_fetch"])]
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(memory, "session_directory", return_value=Path(temp)), \
             patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None), \
             patch.object(client, "chat_stream", new_callable=AsyncMock,
                          return_value=("answer", "")) as stream:
            identifier = memory.new_session()
            async with memory.conversation("generate", identifier) as entry:
                memory.append(entry, history)
            await self.node.execute(self.model, prompt="next", memory=True, sessions=identifier)
            outbound = json.dumps(stream.call_args.args[3]["messages"])
            self.assertIn("json evidence", outbound)
            self.assertIn("web_fetch", outbound)
            self.assertNotIn("Application tool permission policy", outbound)
            async with memory.conversation("generate", identifier) as entry:
                self.assertEqual(entry["messages"][:len(history)], history)

    async def test_native_inspection_history_keeps_historical_guidance_in_direct_mode(self):
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        for name, arguments in (("inspect_workflow", "{}"), ("execute_tool",
                                '{"name":"inspect_workflow","arguments":{}}')):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp, \
                 patch.object(memory, "session_directory", return_value=Path(temp)), \
                 patch.object(aiohttp, "ClientSession", return_value=session), \
                 patch.object(client, "resolve_key", return_value=""), \
                 patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None), \
                 patch.object(client, "chat_stream", new_callable=AsyncMock,
                              return_value=("answer", "")) as stream:
                identifier = memory.new_session()
                async with memory.conversation("generate", identifier) as entry:
                    memory.append(entry, [
                        {"role": "assistant", "content": "", "tool_calls": [
                            {"id": "call", "type": "function", "function": {
                                "name": name, "arguments": arguments}}]},
                        {"role": "tool", "tool_call_id": "call", "content": "old workflow"}])
                await self.node.execute(self.model, prompt="next", memory=True, sessions=identifier)
                sent = stream.call_args.args[3]["messages"]
                self.assertIn("historical, not evidence", sent[0]["content"])
                self.assertIn("old workflow", json.dumps(sent))

    def test_permission_changes_preserve_outer_signature_but_mode_does_not(self):
        prep = self.nodes["preparation"]
        sampling, management = prep.settings(None, None)
        def signature(agent_config, system="system", fmt="text"):
            return prep.signature(self.model, sampling, management, agent_config,
                                  system, fmt, "", "auto", 1)
        for strategy in ("static", "discovery"):
            enabled = {"tool_registration": strategy, "web_tool": True}
            disabled = {"tool_registration": strategy, "web_tool": False}
            self.assertEqual(signature(enabled), signature(disabled))
            self.assertNotEqual(signature(enabled), signature(None))
            self.assertNotEqual(signature(enabled), signature(enabled, system="different"))
            self.assertNotEqual(signature(enabled), signature(enabled, fmt="json"))

    def test_text_signature_ignores_inactive_json_settings(self):
        prep = self.nodes["preparation"]
        sampling, management = prep.settings(None, None)
        def signature(fmt, schema="", enforcement="auto", retries=1, model=None, system="system", agent=None):
            return prep.signature(model or self.model, sampling, management, agent, system,
                                  fmt, schema, enforcement, retries)
        baseline = signature("text")
        self.assertEqual(baseline, signature("text", "not valid JSON", "invalid", 999))
        self.assertNotEqual(baseline, signature("json"))
        self.assertNotEqual(baseline, signature("text", system="different"))
        self.assertNotEqual(baseline, signature("text", model={"base_url": "x", "model": "other"}))
        self.assertNotEqual(baseline, signature("text", agent={}))
        json_baseline = signature("json")
        self.assertNotEqual(json_baseline, signature("json", '{"type":"object"}'))
        self.assertNotEqual(json_baseline, signature("json", enforcement="local"))
        self.assertNotEqual(json_baseline, signature("json", retries=2))

    async def test_generate_preserves_agent_checkpoint_for_permission_changes(self):
        for strategy in ("static", "discovery"):
            with self.subTest(strategy=strategy), tempfile.TemporaryDirectory() as temp, \
                 patch.object(memory, "session_directory", return_value=Path(temp)):
                identifier = memory.new_session()
                seen = []

                async def fake_agent(*args, **kwargs):
                    entry = args[8]
                    seen.append(dict(entry))
                    entry["context_checkpoint"] = {"summary": "compatible"}
                    entry["context_usage_anchor"] = {"tokens": 123}
                    return ("ok", "", "[]", "stats")

                with patch.object(self.nodes["agent"], "run", side_effect=fake_agent):
                    await self.node.execute(self.model, agent_config={
                        "tool_registration": strategy, "web_tool": True},
                        memory=True, sessions=identifier)
                    await self.node.execute(self.model, agent_config={
                        "tool_registration": strategy, "web_tool": False},
                        memory=True, sessions=identifier)
                self.assertEqual(seen[1]["context_checkpoint"], {"summary": "compatible"})
                self.assertEqual(seen[1]["context_usage_anchor"], {"tokens": 123})
