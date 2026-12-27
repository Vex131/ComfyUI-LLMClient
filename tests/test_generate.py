import json
import math
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp

from providers import client

from core import memory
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
        self.assertEqual(config, {"temperature", "top_p", "top_k", "max_output_tokens", "timeout_seconds",
                                  "image_config", "video_config", "audio_config",
                                  "temperature_use_provider_default", "top_p_use_provider_default",
                                  "top_k_use_provider_default",
                                  "min_p_use_provider_default", "min_p",
                                  "repetition_penalty_use_provider_default", "repetition_penalty",
                                  "frequency_penalty_use_provider_default", "frequency_penalty",
                                  "presence_penalty_use_provider_default", "presence_penalty"})
        self.assertEqual(fields["reasoning_effort"].default, "default")
        self.assertNotIn("image_labels", fields)
        self.assertEqual(list(fields)[:4], ["model", "model_config", "agent_config", "context_management"])
        for name in ("system_prompt", "prompt"):
            self.assertTrue(fields[name].socketless)
            self.assertTrue(fields[name + "_input"].force_input)
            self.assertTrue(fields[name + "_input"].optional)
        self.assertTrue(fields["session"].force_input)
        self.assertTrue(fields["session"].optional)
        self.assertIn("session output to continue its conversation", fields["session"].tooltip)
        self.assertIn("including prior media", fields["session"].tooltip)
        self.assertIn("Memory controls whether this turn is also saved", fields["session"].tooltip)
        self.assertFalse({"max_context", "max_tokens"} & config)
        management = {f.name for f in self.nodes["context"].LLMContextManagement.define_schema().inputs}
        self.assertEqual(management, {"max_context", "auto_compaction", "buffer",
                                      "keep_recent_tokens", "include_workflow_context"})

    async def test_generate_fingerprint_never_reuses_session_snapshots(self):
        for memory_enabled in (False, True):
            for seed in (-1, 42):
                with self.subTest(memory=memory_enabled, seed=seed):
                    self.assertTrue(math.isnan(await self.node.fingerprint_inputs(
                        memory=memory_enabled, seed=seed)))

    async def test_inherited_persistent_identity_and_transient_turns(self):
        async def fake_run(*args, **kwargs):
            prompt, entry = args[2], args[8]
            entry["messages"].extend([{"role": "user", "content": prompt},
                                      {"role": "assistant", "content": "answer"}])
            entry.setdefault("runs", []).append({"model": "test"})
            return ("answer", "", "unused", "stats")

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(memory, "session_directory", return_value=Path(temp)), \
             patch.object(self.nodes["chat"], "run", side_effect=fake_run):
            owner = memory.new_session()
            other = memory.new_session()
            first = await self.node.execute(self.model, prompt="first", memory=True, sessions=owner)
            off = await self.node.execute(self.model, prompt="off", session=first[2])
            third = await self.node.execute(self.model, prompt="third", memory=True,
                                            sessions=other, session=off[2])
            disk = json.loads(memory._session_path("generate", owner).read_text(encoding="utf-8"))
            self.assertEqual([m["content"] for m in disk["messages"] if m["role"] == "user"],
                              ["first", "off", "third"])
            self.assertFalse(memory._session_path("generate", other).exists())
            history = json.loads(third[2])["entry"]["messages"]
            self.assertEqual([m["content"] for m in history if m["role"] == "user"],
                             ["first", "off", "third"])
            with self.assertRaisesRegex(ValueError, "stale"):
                await self.node.execute(self.model, prompt="stale", memory=True, session=first[2])

    async def test_temporary_promotion_and_tampering(self):
        async def fake_run(*args, **kwargs):
            entry = args[8]
            entry["messages"].append({"role": "user", "content": args[2]})
            return ("ok", "", "", "")

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(memory, "session_directory", return_value=Path(temp)), \
             patch.object(self.nodes["chat"], "run", side_effect=fake_run):
            identifier = memory.new_session()
            await self.node.execute(self.model, prompt="saved", memory=True, sessions=identifier)
            temporary = await self.node.execute(self.model, prompt="temporary")
            promoted = await self.node.execute(self.model, prompt="current", memory=True,
                                               sessions=identifier, session=temporary[2])
            messages = json.loads(promoted[2])["entry"]["messages"]
            self.assertEqual([m["content"] for m in messages], ["saved", "temporary", "current"])
            forged = json.loads(promoted[2])
            forged["provenance"]["identifier"] = memory.new_session()
            with self.assertRaisesRegex(ValueError, "authentication"):
                await self.node.execute(self.model, session=json.dumps(forged))
            with self.assertRaisesRegex(ValueError, "Legacy transcript"):
                await self.node.execute(self.model, session="[]")

    async def test_failed_turn_does_not_commit_and_disconnected_off_touches_no_storage(self):
        async def fail(*args, **kwargs):
            args[8]["messages"].append({"role": "user", "content": "uncommitted"})
            raise RuntimeError("failed")

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(memory, "session_directory", return_value=Path(temp)), \
             patch.object(self.nodes["chat"], "run", side_effect=fail):
            identifier = memory.new_session()
            with self.assertRaisesRegex(RuntimeError, "failed"):
                await self.node.execute(self.model, memory=True, sessions=identifier)
            self.assertFalse(memory._session_path("generate", identifier).exists())
        with patch.object(memory, "session_directory", side_effect=AssertionError("filesystem")), \
             patch.object(self.nodes["chat"], "run", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                await self.node.execute(self.model)

    async def test_oversize_and_restart_signature_rejected_before_inference(self):
        from core import session_transport
        async def fake_run(*args, **kwargs):
            return ("ok", "", "", "")

        with patch.object(self.nodes["chat"], "run", side_effect=fake_run) as run:
            root = await self.node.execute(self.model)
            with patch.object(session_transport, "_KEY", b"another process"):
                with self.assertRaisesRegex(ValueError, "server restarted"):
                    await self.node.execute(self.model, session=root[2])
            with patch("core.session_media.media_resources.available_memory", return_value=1):
                with self.assertRaisesRegex(ValueError, "resource exhaustion"):
                    await self.node.execute(self.model, session=root[2])
            self.assertEqual(run.await_count, 1)

    async def test_oversized_output_does_not_commit(self):
        async def fake_run(*args, **kwargs):
            args[8]["messages"].append({"role": "user", "content": "x" * 4096})
            return ("ok", "", "", "")
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(memory, "session_directory", return_value=Path(temp)), \
             patch("core.session_media.media_resources.available_memory", return_value=2048), \
             patch.object(self.nodes["chat"], "run", side_effect=fake_run):
            identifier = memory.new_session()
            with self.assertRaisesRegex(ValueError, "resource exhaustion"):
                await self.node.execute(self.model, memory=True, sessions=identifier)
            self.assertFalse(memory._session_path("generate", identifier).exists())

    async def test_competing_persistent_branches_fail_before_inference(self):
        calls = []
        async def fake_run(*args, **kwargs):
            calls.append(args[2])
            args[8]["messages"].append({"role": "user", "content": args[2]})
            await asyncio.sleep(0)
            return ("ok", "", "", "")

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(memory, "session_directory", return_value=Path(temp)), \
             patch.object(self.nodes["chat"], "run", side_effect=fake_run):
            identifier = memory.new_session()
            root = await self.node.execute(self.model, prompt="root", memory=True, sessions=identifier)
            results = await asyncio.gather(*[
                self.node.execute(self.model, prompt=prompt, memory=True, session=root[2])
                for prompt in ("branch1", "branch2")], return_exceptions=True)
            self.assertEqual(sum(isinstance(r, ValueError) and "stale" in str(r) for r in results), 1)
            self.assertEqual(len(calls), 2)

    async def test_external_change_and_deleted_session_are_not_resurrected(self):
        async def fake_run(*args, **kwargs):
            return ("ok", "", "", "")
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(memory, "session_directory", return_value=Path(temp)), \
             patch.object(self.nodes["chat"], "run", side_effect=fake_run) as run:
            identifier = memory.new_session()
            root = await self.node.execute(self.model, memory=True, sessions=identifier)
            async with memory.conversation("generate", identifier) as stored:
                stored["messages"].append({"role": "user", "content": "external"})
            with self.assertRaisesRegex(ValueError, "stale"):
                await self.node.execute(self.model, memory=True, session=root[2])
            await memory.delete_session("generate", identifier, identifier)
            with self.assertRaisesRegex(ValueError, "deleted"):
                await self.node.execute(self.model, memory=True, session=root[2])
            self.assertEqual(run.await_count, 1)

    async def test_mixed_modes_long_chain_and_checkpoint_exclusion(self):
        async def direct_run(*args, **kwargs):
            entry = args[8]
            entry["messages"].append({"role": "user", "content": args[2]})
            entry["context_checkpoint"] = {"summary": args[2]}
            entry["context_usage_anchor"] = {"tokens": 123}
            return ("ok", "", "", "direct stats")
        async def agent_run(*args, **kwargs):
            entry = args[8]
            entry["messages"].append({"role": "user", "content": args[1]})
            entry["context_checkpoint"] = {"summary": args[1]}
            entry["context_usage_anchor"] = {"tokens": 123}
            return ("ok", "", "", "agent stats")

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(memory, "session_directory", return_value=Path(temp)), \
             patch.object(self.nodes["chat"], "run", side_effect=direct_run), \
             patch.object(self.nodes["agent"], "run", side_effect=agent_run):
            identifier = memory.new_session()
            session = None
            for i in range(20):
                enabled = i % 3 == 2
                result = await self.node.execute(self.model, prompt=str(i), memory=enabled,
                                                 sessions=identifier, session=session,
                                                 agent_config={} if i % 2 else None)
                self.assertEqual(result[3], "agent stats" if i % 2 else "direct stats")
                session = result[2]
            entry = json.loads(session)["entry"]
            self.assertEqual([m["content"] for m in entry["messages"]], [str(i) for i in range(20)])
            disk = json.loads(memory._session_path("generate", identifier).read_text(encoding="utf-8"))
            self.assertEqual([m["content"] for m in disk["messages"]],
                              [str(i) for i in range(18)])
            self.assertNotIn("context_checkpoint", disk)
            self.assertNotIn("context_usage_anchor", disk)

    async def test_cancelled_turn_does_not_commit(self):
        async def cancel(*args, **kwargs):
            args[8]["messages"].append({"role": "user", "content": "cancelled"})
            raise asyncio.CancelledError()
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(memory, "session_directory", return_value=Path(temp)), \
             patch.object(self.nodes["chat"], "run", side_effect=cancel):
            identifier = memory.new_session()
            with self.assertRaises(asyncio.CancelledError):
                await self.node.execute(self.model, memory=True, sessions=identifier)
            self.assertFalse(memory._session_path("generate", identifier).exists())

    async def test_invalid_structured_output_preserves_existing_file(self):
        http = MagicMock()
        http.__aenter__ = AsyncMock(return_value=http)
        http.__aexit__ = AsyncMock(return_value=False)
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(memory, "session_directory", return_value=Path(temp)), \
             patch.object(aiohttp, "ClientSession", return_value=http), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None), \
             patch.object(client, "chat_stream", new_callable=AsyncMock, return_value=("invalid", "")):
            identifier = memory.new_session()
            async with memory.conversation("generate", identifier) as stored:
                stored["messages"].append({"role": "user", "content": "existing"})
            path = memory._session_path("generate", identifier)
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "validation failed"):
                await self.node.execute(self.model, prompt="new", output_format="json",
                                        json_enforcement="local", json_retries=0,
                                        memory=True, sessions=identifier)
            self.assertEqual(path.read_bytes(), before)

    async def test_runtime_metadata_is_not_exported(self):
        async def fake_run(*args, **kwargs):
            entry = args[8]
            entry["api_key"] = "private-runtime-key"
            entry["messages"].append({
                "role": "assistant", "content": "safe", "credentials": "private-runtime-key",
                "tool_calls": [{"id": "1", "type": "function", "private": "private-runtime-key",
                                "function": {"name": "search", "arguments": "{}",
                                             "token": "private-runtime-key"}}]})
            entry["context_usage_anchor"] = {"tokens": 1, "secret": "private-runtime-key"}
            return ("ok", "", "", "")
        with patch.object(self.nodes["chat"], "run", side_effect=fake_run):
            output = await self.node.execute(self.model)
        self.assertNotIn("private-runtime-key", output[2])

    async def test_inherited_native_tools_are_projected_only_for_direct_request(self):
        http = MagicMock()
        http.__aenter__ = AsyncMock(return_value=http)
        http.__aexit__ = AsyncMock(return_value=False)
        histories = []
        async def agent_loop(_session, _base, _key, _model, messages, **kwargs):
            histories.append(list(messages))
            if len(histories) == 1:
                suffix = [
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c1", "type": "function",
                         "function": {"name": "web_fetch", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "tool evidence"},
                    {"role": "assistant", "content": "agent answer"},
                ]
            else:
                suffix = [{"role": "assistant", "content": "again"}]
            return {"messages": list(messages) + suffix, "final": "agent answer", "reasoning": ""}
        with patch.object(aiohttp, "ClientSession", return_value=http), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None), \
             patch.object(client, "chat_stream", new_callable=AsyncMock,
                          return_value=("direct answer", "")) as stream, \
             patch.object(engine, "run_loop", side_effect=agent_loop):
            first = await self.node.execute(self.model, prompt="agent question", system_prompt="old system",
                                            agent_config={"web_tool": True})
            second = await self.node.execute(self.model, prompt="direct question",
                                             system_prompt="new system", session=first[2])
            request = stream.call_args.args[3]["messages"]
            self.assertEqual(request[0]["content"], "new system")
            self.assertNotIn("old system", json.dumps(request))
            self.assertIn("tool evidence", json.dumps(request))
            self.assertFalse(any("tool_calls" in m for m in request))
            self.assertTrue(any("tool_calls" in m for m in json.loads(second[2])["entry"]["messages"]))
            await self.node.execute(self.model, prompt="agent again", session=second[2],
                                    agent_config={"web_tool": False})
            self.assertTrue(any("tool_calls" in m for m in histories[-1]))
            self.assertIn("tool evidence", json.dumps(histories[-1]))

    async def test_inherited_tool_history_does_not_authorize_revoked_tool(self):
        http = MagicMock()
        http.__aenter__ = AsyncMock(return_value=http)
        http.__aexit__ = AsyncMock(return_value=False)
        sent = []
        calls = [
            ("", "", [{"id": "a", "name": "web_fetch", "arguments": '{"url":"https://example.org"}'}]),
            ("first answer", "", []),
            ("", "", [{"id": "b", "name": "web_fetch", "arguments": '{"url":"https://example.org"}'}]),
            ("second answer", "", []),
        ]
        async def chat_turn(_session, _base, _key, payload, **kwargs):
            sent.append(payload)
            return calls.pop(0)
        fetch = AsyncMock(return_value="historical fetched content")
        with patch.object(aiohttp, "ClientSession", return_value=http), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None), \
             patch.object(engine, "chat_turn", side_effect=chat_turn), \
             patch.object(self.nodes["agent"].webfetch, "fetch_text", fetch):
            first = await self.node.execute(self.model, prompt="first", agent_config={
                "tool_mode": "native", "tool_registration": "static",
                "web_tool": True, "assets_tool": False})
            second = await self.node.execute(self.model, prompt="second", session=first[2], agent_config={
                "tool_mode": "native", "tool_registration": "static",
                "web_tool": False, "assets_tool": False})
        self.assertEqual(fetch.await_count, 1)
        self.assertTrue(any(item.get("function", {}).get("name") == "web_fetch"
                            for item in sent[0].get("tools", [])))
        policies = [m["content"] for m in sent[2]["messages"]
                    if str(m.get("content", "")).startswith("Application tool permission policy")]
        self.assertTrue(policies)
        self.assertNotIn('"web_fetch"', policies[-1])
        self.assertIn("historical fetched content", json.dumps(sent[2]["messages"]))
        messages = json.loads(second[2])["entry"]["messages"]
        denied = [m for m in messages if m.get("role") == "tool" and m.get("tool_call_id") == "b"]
        self.assertEqual(len(denied), 1)
        self.assertEqual(json.loads(denied[0]["content"])["status"], "disabled")

    async def test_moved_fields_shared_by_direct_and_agent(self):
        for config in (None, {}):
            target = self.nodes["chat"] if config is None else self.nodes["agent"]
            with patch.object(target, "run", new_callable=AsyncMock, return_value=("ok", "", "", "")) as run:
                image_config = {"max_megapixels": 0, "image_labels": False, "include_metadata": False}
                await self.node.execute(self.model, agent_config=config, reasoning_effort="high",
                                        model_config={"image_config": image_config})
                args = run.call_args.args
                sampling = args[4] if config is None else args[3]
                self.assertEqual(sampling["reasoning_effort"], "high")
                self.assertEqual(sampling["image_config"], image_config)
                self.assertNotIn("image_labels", sampling)
                await self.node.execute(self.model, agent_config=config)
                args = run.call_args.args
                sampling = args[4] if config is None else args[3]
                self.assertNotIn("reasoning_effort", client.build_chat_payload("m", [], sampling))
                self.assertNotIn("image_labels", sampling)
                self.assertNotIn("image_config", sampling)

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
        self.assertEqual([m["role"] for m in json.loads(output[2])["entry"]["messages"]], ["user", "assistant"])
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
            self.assertEqual(json.loads(first[2])["entry"]["messages"][-1]["content"], "agent answer")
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
            self.assertEqual(json.loads(result[2])["entry"]["messages"][-1]["content"], "direct answer")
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
                    entry["context_checkpoint"] = {"end": 1, "summary": "compatible", "pinned": []}
                    entry["context_usage_anchor"] = {"tokens": 123}
                    return ("ok", "", "[]", "stats")

                with patch.object(self.nodes["agent"], "run", side_effect=fake_agent):
                    await self.node.execute(self.model, agent_config={
                        "tool_registration": strategy, "web_tool": True},
                        memory=True, sessions=identifier)
                    await self.node.execute(self.model, agent_config={
                        "tool_registration": strategy, "web_tool": False},
                        memory=True, sessions=identifier)
                self.assertEqual(seen[1]["context_checkpoint"],
                                 {"end": 1, "summary": "compatible", "pinned": []})
                self.assertEqual(seen[1]["context_usage_anchor"], {"tokens": 123})
