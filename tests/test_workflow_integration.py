from tests import tool_dispatch_fixture
"""Captured provider requests use actual nodes and tool loop with stubbed host IO."""
import asyncio
import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from providers import client

from core.agent import engine as agent

from core import memory
from core.workflow import context as wc
from core.context import Compactor
from tests.test_timeouts import load_nodes
from tests.test_workflow_frontend import fixture as frontend_fixture
from tests.test_workflow_frontend import lora_fixture
from tests import test_workflow_frontend as workflow_fixtures


def graph(filename="flux1-dev.safetensors"):
    return {
        "1": {"class_type": "LLMAgent", "inputs": {"prompt": "secret private prompt"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": ["1", 0], "clip": ["4", 1]}},
        "3": {"class_type": "KSampler", "inputs": {
            "positive": ["2", 0], "model": ["4", 0], "steps": 20, "cfg": 7.0}},
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": filename}},
        "9": {"class_type": "PrivateNode", "inputs": {"api_key": "sk-PRIVATE",
              "headers": "Bearer SECRET", "path": "C:\\private\\doc.txt",
              "text": "UNRELATED PRIVATE PROMPT", "image": "data:image/png;base64,SECRET"}},
    }


class WorkflowIntegration(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.nodes = load_nodes()
        self.model = {"base_url": "http://localhost", "model": "llm-not-image"}
        self.captured = []

    async def turn(self, session, base, key, payload, **kwargs):
        self.captured.append(payload)
        if len(self.captured) == 1:
            return "", "", [{"id": "inspect", "name": "inspect_workflow", "arguments": "{}"}]
        result = next(msg["content"] for msg in payload["messages"] if msg.get("role") == "tool")
        return json.loads(result)["status"], "", []

    async def test_native_tool_and_privacy(self):
        node = self.nodes["agent"].LLMAgent
        node.hidden = SimpleNamespace(prompt=graph(), unique_id="1", dynprompt=None)
        with patch.object(client, "resolve_key", return_value=""), \
                patch.object(agent, "chat_turn", side_effect=self.turn):
            result = await node.execute(self.model, "which target?", agent_config={
                "assets_tool": False, "web_tool": False, "workflow_tool": True})
        self.assertEqual(len(self.captured), 2)
        self.assertIn(result[0], ("resolved", "partial"))
        captured = json.dumps(self.captured)
        for secret in ("sk-PRIVATE", "Bearer SECRET", "private\\\\doc", "UNRELATED PRIVATE",
                       "secret private prompt", "data:image/png"):
            self.assertNotIn(secret, captured)
        self.assertIn("flux1-dev", captured)
        self.assertNotIn("get_model_details", captured)
        self.assertNotIn(wc.WORKFLOW_SYSTEM, result[2])

    async def test_json_and_auto_fallback(self):
        for mode in ("json", "auto"):
            with self.subTest(mode=mode):
                self.captured = []
                node = self.nodes["agent"].LLMAgent
                node.hidden = SimpleNamespace(prompt=graph(), unique_id="1", dynprompt=None)
                async def react(session, base, key, payload, **kwargs):
                    self.captured.append(payload)
                    if "tools" in payload:
                        raise RuntimeError("tools unsupported")
                    if any(str(m.get("content", "")).startswith("TOOL_RESULT(inspect_workflow)")
                           for m in payload["messages"]):
                        return '{"final":"based on inspection"}', "", []
                    return '{"tool":"inspect_workflow","args":{"section":"models"}}', "", []
                with patch.object(client, "resolve_key", return_value=""), \
                        patch.object(agent, "chat_turn", side_effect=react):
                    result = await node.execute(self.model, "target?", agent_config={
                        "assets_tool": False, "web_tool": False, "workflow_tool": True,
                        "tool_mode": mode})
                self.assertEqual(result[0], "based on inspection")
                self.assertIn("flux1-dev", json.dumps(self.captured))

    async def test_disabled_does_not_inspect_or_force_tools(self):
        node = self.nodes["agent"].LLMAgent
        with patch.object(wc, "inspection_for", side_effect=AssertionError("must not inspect")), \
                patch.object(client, "resolve_key", return_value=""), \
                patch.object(agent, "chat_turn", return_value=("general answer", "", [])) as turn:
            await node.execute(self.model, "general task", agent_config={
                "assets_tool": False, "web_tool": False})
        payload = turn.call_args.args[3]
        self.assertNotIn("tools", payload)
        self.assertNotIn("workflow context", json.dumps(payload))

    async def test_tool_only_initial_prefix_is_independent_of_workflow(self):
        node = self.nodes["agent"].LLMAgent
        requests = []
        async def capture(session, base, key, payload, **kwargs):
            requests.append(payload)
            return "answer", "", []
        with patch.object(client, "resolve_key", return_value=""), \
                patch.object(agent, "chat_turn", side_effect=capture):
            for filename in ("flux1-dev.safetensors", "other-model.safetensors"):
                node.hidden = SimpleNamespace(prompt=graph(filename), unique_id="1", dynprompt=None)
                await node.execute(self.model, "task", agent_config={
                    "assets_tool": False, "web_tool": False, "workflow_tool": True})
        self.assertEqual(requests[0]["messages"], requests[1]["messages"])
        self.assertEqual(requests[0]["tools"], requests[1]["tools"])
        self.assertNotIn("<workflow_context>", json.dumps(requests))

    async def test_automatic_context_ignores_seed(self):
        node = self.nodes["chat"].LLMChat
        requests = []
        async def capture(session, base, key, payload, *args, **kwargs):
            requests.append(payload)
            return "answer", ""
        with patch.object(client, "resolve_key", return_value=""), \
                patch.object(client, "chat_stream", side_effect=capture):
            for seed in (3, 4):
                submitted = graph()
                submitted["3"]["inputs"]["seed"] = seed
                node.hidden = SimpleNamespace(prompt=submitted, unique_id="1", dynprompt=None)
                await node.execute(self.model, "rules", "task", workflow_context="auto")
        self.assertEqual(requests[0]["messages"], requests[1]["messages"])
        self.assertEqual(requests[0]["messages"][-1]["content"], "task")
        self.assertEqual(sum(m["role"] == "system" for m in requests[0]["messages"]), 1)

    async def test_invalid_native_arguments_and_failure_recovery(self):
        node = self.nodes["agent"].LLMAgent
        node.hidden = SimpleNamespace(prompt=graph(), unique_id="1", dynprompt=None)
        for arguments in ('{"section":"raw_graph"}', "{broken", "[]"):
            captured = []
            async def invalid(session, base, key, payload, captured=captured, arguments=arguments, **kwargs):
                captured.append(payload)
                if len(captured) == 1:
                    return "", "", [{"id": "bad", "name": "inspect_workflow", "arguments": arguments}]
                result = json.loads(next(msg["content"] for msg in payload["messages"]
                                         if msg.get("role") == "tool"))
                self.assertEqual(result["status"], "invalid_request")
                return '{"answer":"recovered"}', "", []
            with patch.object(client, "resolve_key", return_value=""), \
                    patch.object(agent, "chat_turn", side_effect=invalid):
                result = await node.execute(self.model, "answer", agent_config={
                    "assets_tool": False, "web_tool": False, "workflow_tool": True,
                    "output_format": "json"})
            self.assertEqual(json.loads(result[0])["answer"], "recovered")
        self.assertIn("single valid JSON value", captured[0]["messages"][0]["content"])

    async def test_missing_graph_and_inspection_exception_are_recoverable(self):
        node = self.nodes["agent"].LLMAgent
        node.hidden = None
        captured = []
        async def turn(session, base, key, payload, **kwargs):
            captured.append(payload)
            if len(captured) == 1:
                return "", "", [{"id": "a", "name": "inspect_workflow", "arguments": "{}"}]
            result = json.loads(next(msg["content"] for msg in payload["messages"]
                                     if msg.get("role") == "tool"))
            self.assertEqual(result["status"], "unavailable")
            return "unknown; can still answer", "", []
        with patch.object(client, "resolve_key", return_value=""), \
                patch.object(agent, "chat_turn", side_effect=turn):
            result = await node.execute(self.model, "answer", agent_config={
                "assets_tool": False, "web_tool": False, "workflow_tool": True})
        self.assertEqual(result[0], "unknown; can still answer")

    async def test_explicit_node_inspection_cannot_expose_custom_widget_secrets(self):
        node = self.nodes["agent"].LLMAgent
        submitted = graph()
        submitted["9"]["inputs"].update(seed="api_token_secret",
                                        model_name="private_account_identifier")
        node.hidden = SimpleNamespace(prompt=submitted, unique_id="1", dynprompt=None)
        captured = []
        async def inspect_node(session, base, key, payload, **kwargs):
            captured.append(payload)
            if len(captured) == 1:
                return "", "", [{"id": "node", "name": "inspect_workflow", "arguments": json.dumps({
                    "section": "node", "scope": "workflow", "node_id": "9"})}]
            return "structural information only", "", []
        with patch.object(client, "resolve_key", return_value=""), \
                patch.object(agent, "chat_turn", side_effect=inspect_node):
            await node.execute(self.model, "inspect structural node metadata", agent_config={
                "assets_tool": False, "web_tool": False, "workflow_tool": True})
        sent = json.dumps(captured)
        for secret in ("api_token_secret", "private_account_identifier", "sk-PRIVATE",
                       "UNRELATED PRIVATE PROMPT"):
            self.assertNotIn(secret, sent)

    async def test_chat_auto_manual_disabled_preserves_prompt(self):
        node = self.nodes["chat"].LLMChat
        for mode in ("disabled", "auto", "manual"):
            node.hidden = SimpleNamespace(prompt=graph(), unique_id="1", dynprompt=None)
            with patch.object(client, "resolve_key", return_value=""), \
                    patch.object(client, "chat_stream", new_callable=AsyncMock,
                                 return_value=("answer", "")) as stream:
                await node.execute(self.model, "MY ORIGINAL RULES", "write prompt",
                                   workflow_context=mode, target_model="MOSS-Image SFT")
            payload = stream.call_args.args[3]
            self.assertTrue(payload["messages"][0]["content"].startswith("MY ORIGINAL RULES"))
            self.assertNotIn("tools", payload)
            text = json.dumps(payload)
            self.assertEqual("<workflow_context>" in text, mode == "auto")
            self.assertEqual(sum(m["role"] == "system" for m in payload["messages"]), 1)
            self.assertEqual(payload["messages"][-1]["content"], "write prompt")
            self.assertNotIn("sk-PRIVATE", text)

    async def test_execution_context_not_persisted_and_model_switch(self):
        node = self.nodes["chat"].LLMChat
        identifier = memory.new_session()
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(memory, "session_directory", return_value=Path(directory)), \
                patch.object(client, "resolve_key", return_value=""), \
                patch.object(client, "chat_stream", new_callable=AsyncMock,
                             return_value=("answer", "")) as stream:
            for name in ("flux1-dev.safetensors", "other-model.safetensors"):
                node.hidden = SimpleNamespace(prompt=graph(name), unique_id="1", dynprompt=None)
                await node.execute(self.model, "rules", "prompt", memory=True,
                                   sessions=identifier, workflow_context="auto", seed=7)
            payload = stream.call_args.args[3]
            self.assertIn("other-model", json.dumps(payload))
            self.assertNotIn("flux1-dev", json.dumps(payload))
            stored = memory._session_path("chat", identifier).read_text()
            self.assertNotIn("<workflow_context>", stored)
            self.assertNotIn("prompting_profile", stored)

    async def test_compaction_reserves_transient_context_without_summarizing_it(self):
        transient = wc.RequestContext("THIS EXECUTION ONLY")
        compactor = Compactor({"buffer": "40%", "keep_recent_tokens": 200},
                             {"max_context": 6000, "max_output_tokens": 100})
        old_budget = compactor.budget
        transient.reserve(compactor)
        self.assertLess(compactor.budget, old_budget)
        messages = [{"role": "system", "content": "rules"}]
        for i in range(4):
            messages += [{"role": "user", "content": str(i) + "x" * 600},
                         {"role": "assistant", "content": "y" * 300}]
        messages += [{"role": "user", "content": "current"}]
        async def summarize(view, allowance, tools):
            self.assertNotIn("THIS EXECUTION ONLY", json.dumps(view))
            return "historical summary"
        view = transient.attach(await compactor.prepare(messages, summarize))
        self.assertEqual(json.dumps(view).count("THIS EXECUTION ONLY"), 1)
        self.assertNotIn("THIS EXECUTION ONLY", json.dumps(compactor.checkpoint))

    async def test_parallel_executions_are_isolated(self):
        node = self.nodes["chat"].LLMChat
        # The real V3 host provides separate class clones; model that contract here.
        a, b = type("A", (node,), {}), type("B", (node,), {})
        a.hidden = SimpleNamespace(prompt=graph("a.safetensors"), unique_id="1", dynprompt=None)
        b.hidden = SimpleNamespace(prompt=graph("b.safetensors"), unique_id="1", dynprompt=None)
        requests = []
        async def capture(session, base, key, payload, *args, **kwargs):
            requests.append(json.dumps(payload))
            await asyncio.sleep(0)
            return "answer", ""
        with patch.object(client, "resolve_key", return_value=""), \
                patch.object(client, "chat_stream", side_effect=capture):
            await asyncio.gather(a.execute(self.model, "", "a", workflow_context="auto"),
                                 b.execute(self.model, "", "b", workflow_context="auto"))
        self.assertEqual(sum("a.safetensors" in req for req in requests), 1)
        self.assertEqual(sum("b.safetensors" in req for req in requests), 1)

    async def test_memory_preserves_native_history_and_refreshes_current_inspection(self):
        node = self.nodes["agent"].LLMAgent
        identifier = memory.new_session()
        captured = []
        async def capture(session, base, key, payload, **kwargs):
            captured.append(json.loads(json.dumps(payload)))
            if payload["messages"][-1]["role"] == "user":
                return "", "", [{"id": "fresh-" + str(len(captured)),
                                 "name": "inspect_workflow", "arguments": "{}"}]
            return "current target inspected", "", []
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(memory, "session_directory", return_value=Path(directory)), \
                patch.object(client, "resolve_key", return_value=""), \
                patch.object(agent, "chat_turn", side_effect=capture):
            for name in ("flux1-dev.safetensors", "moss_image_sft_bf16.safetensors"):
                node.hidden = SimpleNamespace(prompt=graph(name), unique_id="1", dynprompt=None)
                await node.execute(self.model, "current target?", memory=True,
                                   sessions=identifier, agent_config={
                                       "assets_tool": False, "web_tool": False,
                                       "inspect_workflow_tool": True})
            stored = json.loads(memory._session_path("agent", identifier).read_text())
        self.assertEqual(len(captured), 4)
        prefix = captured[1]["messages"]
        self.assertEqual(captured[2]["messages"][:len(prefix)], prefix)
        self.assertIn("earlier executions", captured[2]["messages"][0]["content"])
        results = [json.loads(msg["content"]) for msg in captured[-1]["messages"]
                   if msg["role"] == "tool"]
        self.assertEqual(len(results), 2)
        self.assertEqual(results[-1]["target_models"][0]["filename"], "moss_image_sft_bf16.safetensors")
        self.assertNotIn("<workflow_context>", json.dumps(stored))

    async def test_canonical_opt_out_overrides_legacy_agent_settings(self):
        node = self.nodes["agent"].LLMAgent
        with patch.object(wc, "inspection_for", side_effect=AssertionError("must not inspect")), \
                patch.object(client, "resolve_key", return_value=""), \
                patch.object(agent, "chat_turn", return_value=("answer", "", [])) as turn:
            await node.execute(self.model, "task", agent_config={
                "assets_tool": False, "web_tool": False,
                "inspect_workflow_tool": False, "workflow_tool": True,
                "include_workflow_context": False, "workflow_context": "auto"})
        payload = turn.call_args.args[3]
        self.assertNotIn("tools", payload)
        self.assertNotIn("<workflow_context>", json.dumps(payload))

    async def test_canonical_awareness_combinations(self):
        node = self.nodes["agent"].LLMAgent
        node.hidden = SimpleNamespace(prompt=graph(), unique_id="1", dynprompt=None)
        for tool in (False, True):
            for automatic in (False, True):
                with self.subTest(tool=tool, automatic=automatic), \
                        patch.object(client, "resolve_key", return_value=""), \
                        patch.object(agent, "chat_turn", return_value=("answer", "", [])) as turn:
                    cfg = {"system_prompt": "KEEP ORIGINAL", "assets_tool": False,
                           "web_tool": False, "inspect_workflow_tool": tool,
                           "include_workflow_context": automatic}
                    await node.execute(self.model, "KEEP USER TASK", agent_config=cfg)
                    payload = turn.call_args.args[3]
                    self.assertEqual("tools" in payload, tool)
                    self.assertEqual("<workflow_context>" in json.dumps(payload), automatic)
                    self.assertEqual(sum(m["role"] == "system" for m in payload["messages"]), 1)
                    self.assertEqual(next(m["content"] for m in payload["messages"]
                                          if m["role"] == "user"), "KEEP USER TASK")
                    self.assertEqual(cfg["system_prompt"], "KEEP ORIGINAL")

    async def test_context_not_duplicated_during_native_tool_iterations(self):
        node = self.nodes["agent"].LLMAgent
        node.hidden = SimpleNamespace(prompt=graph(), unique_id="1", dynprompt=None)
        requests = []
        async def capture(session, base, key, payload, **kwargs):
            requests.append(json.loads(json.dumps(payload)))
            if len(requests) == 1:
                return "", "", [{"id": "fresh", "name": "inspect_workflow", "arguments": "{}"}]
            return "answer", "", []
        with patch.object(client, "resolve_key", return_value=""), \
                patch.object(agent, "chat_turn", side_effect=capture):
            result = await node.execute(self.model, "task", agent_config={
                "assets_tool": False, "web_tool": False,
                "inspect_workflow_tool": True, "include_workflow_context": True})
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0]["messages"], requests[1]["messages"][:2])
        self.assertEqual(requests[0]["tools"], requests[1]["tools"])
        for request in requests:
            self.assertEqual(json.dumps(request).count("<workflow_context>"), 1)
            self.assertEqual(sum(m["role"] == "system" for m in request["messages"]), 1)
        self.assertNotIn("<workflow_context>", result[2])

    async def test_frontend_capture_privacy_and_snapshot_isolation(self):
        node = self.nodes["agent"].LLMAgent
        snapshot = frontend_fixture({3: 4, 4: 4, 5: 4})
        snapshot["nodes"][0]["type"] = "LLMAgent"
        secrets = ("sk-PRIVATE-KEY", "PRIVATE PROMPT", "C:/private/document.txt",
                   "data:image/png;base64,PRIVATE", "MALICIOUS TITLE", "PRIVATE NOTES")
        snapshot["nodes"][0].update(
            title=secrets[4], properties={"api_key": secrets[0]},
            widgets_values={"prompt": secrets[1], "document_path": secrets[2],
                            "image": secrets[3]}, extra={"notes": secrets[5]})
        node.hidden = SimpleNamespace(prompt={"1": {"class_type": "LLMAgent", "inputs": {}}},
                                      unique_id="1", dynprompt=None,
                                      extra_pnginfo={"workflow": snapshot})
        requests = []
        async def capture(session, base, key, payload, **kwargs):
            requests.append(copy.deepcopy(payload))
            if len(requests) == 1:
                # Mutation of the submitted metadata cannot alter this execution's view.
                snapshot["nodes"][3]["widgets_values"] = ["changed.safetensors"]
                return "", "", [{"id": "fresh", "name": "inspect_workflow",
                                 "arguments": '{"section":"node","node_id":"5"}'}]
            return "answer", "", []
        with patch.object(client, "resolve_key", return_value=""), \
                patch.object(agent, "chat_turn", side_effect=capture):
            await node.execute(self.model, "task", agent_config={
                "assets_tool": False, "web_tool": False, "inspect_workflow_tool": True})
        wire = json.dumps(requests)
        for secret in secrets:
            self.assertNotIn(secret, wire)
        self.assertIn("KSampler", wire)
        self.assertNotIn("changed.safetensors", wire)
        self.assertNotIn("unrelated.safetensors", wire)
        view = json.loads(requests[-1]["messages"][-1]["content"])
        self.assertEqual(view["nodes"][0]["branch_status"], "bypassed")
        self.assertEqual(view["nodes"][0]["source"], "configured")
        self.assertIs(view["nodes"][0]["will_execute"], False)

    async def test_captured_lora_context_preserves_branch_relationships(self):
        node = self.nodes["chat"].LLMChat
        captured = []
        async def capture(session, base, key, payload, *args, **kwargs):
            captured.append(copy.deepcopy(payload))
            return "answer", ""
        with patch.object(client, "resolve_key", return_value=""), \
                patch.object(client, "chat_stream", side_effect=capture):
            for modes in ((0,), (4,), (2,), (0, 4, 2)):
                prompt = workflow_fixtures.FrontendTests.active_graph() if modes[0] == 0 else {
                    "1": {"class_type": "LLMChat", "inputs": {}}}
                if modes[0] == 0:
                    prompt["7"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
                        "model": ["4", 0], "lora_name": "shared.safetensors", "strength_model": 0.8}}
                    prompt["5"]["inputs"]["model"] = ["7", 0]
                workflow = lora_fixture(modes)
                for equivalent in (False, True):
                    if equivalent:
                        workflow["nodes"].reverse()
                        workflow["links"].reverse()
                        next(n for n in workflow["nodes"] if n["id"] == 5)["widgets_values"] = {
                            "seed": 987654321, "steps": 12345, "cfg": 10}
                    node.hidden = SimpleNamespace(prompt=prompt, unique_id="1", dynprompt=None,
                                                  extra_pnginfo={"workflow": workflow})
                    await node.execute(self.model, "rules", "task", include_workflow_context=True)
                self.assertEqual(captured[-1]["messages"], captured[-2]["messages"])
        expected = [[("execution", "active")], [("configured", "bypassed")],
                    [("configured", "muted")],
                    [("execution", "active"), ("configured", "bypassed"), ("configured", "muted")]]
        for request, relationships in zip(captured[::2], expected):
            messages = request["messages"]
            self.assertEqual([m["role"] for m in messages], ["system", "user"])
            self.assertEqual(messages[-1]["content"], "task")
            text = messages[0]["content"].split("<workflow_context>\n")[1].split("\n</workflow_context>")[0]
            self.assertLessEqual(len(text) + len("<workflow_context>\n\n</workflow_context>"), wc.MAX_CONTEXT_CHARS)
            compact = json.loads(text)
            self.assertEqual([(r["source"], r["branch_status"]) for r in compact["loras"]], relationships)
            self.assertTrue(all(r["filename"] == "shared.safetensors" for r in compact["loras"]))
            self.assertNotIn("987654321", text)
            self.assertNotIn('"settings"', text)

    async def test_automatic_frontend_context_semantic_stability(self):
        node = self.nodes["chat"].LLMChat
        original = frontend_fixture({3: 4, 4: 4, 5: 4})
        original["nodes"][3]["widgets_values"] = ["moss_image_sft_bf16.safetensors"]
        equivalent = copy.deepcopy(original)
        for configured in equivalent["nodes"]:
            configured.update(pos=[99, 42], size=[800, 700], title="irrelevant canvas title")
        equivalent["nodes"][4]["widgets_values"] = {"seed": 9234, "steps": 31, "cfg": 9}
        equivalent["nodes"].reverse()
        equivalent["links"].reverse()
        changed = copy.deepcopy(equivalent)
        next(n for n in changed["nodes"] if n["id"] == 4)["widgets_values"] = ["flux1-dev.safetensors"]
        captured = []
        async def capture(session, base, key, payload, *args, **kwargs):
            captured.append(copy.deepcopy(payload))
            return "answer", ""
        with patch.object(client, "resolve_key", return_value=""), \
                patch.object(client, "chat_stream", side_effect=capture):
            for snapshot in (original, equivalent, changed):
                node.hidden = SimpleNamespace(prompt={"1": {"class_type": "LLMChat", "inputs": {}}},
                                              unique_id="1", dynprompt=None,
                                              extra_pnginfo={"workflow": snapshot})
                await node.execute(self.model, "rules", "task", include_workflow_context=True)
        self.assertEqual(captured[0]["messages"], captured[1]["messages"])
        self.assertNotEqual(captured[1]["messages"][0]["content"], captured[2]["messages"][0]["content"])
        self.assertIn("MOSS-Image", captured[0]["messages"][0]["content"])
        self.assertNotIn("9234", captured[1]["messages"][0]["content"])


class ContextHelpers(unittest.TestCase):
    def test_lora_context_deduplication_sorting_and_budget(self):
        records = [{"name": ("lora_" + str(i)).ljust(190, "x") + ".bin",
                    "source": "configured", "branch_status": "bypassed"} for i in range(40)]
        records += [{"name": "shared.bin", "source": "execution", "branch_status": "active"}] * 2
        summary = {"status": "resolved", "loras": records,
                   "target_models": [{"filename": ("model_" + str(i)).ljust(200, "x")}
                                     for i in range(8)],
                   "prompting_profiles": [{"name": str(i), "guidance": ["x" * 300] * 2}
                                         for i in range(4)]}
        view = SimpleNamespace(inspect=lambda: summary)
        text = wc.automatic_context(view, True)
        self.assertLessEqual(len(text), wc.MAX_CONTEXT_CHARS)
        compact = json.loads(text.split("\n")[1])
        self.assertTrue(compact["truncated"])
        self.assertEqual(sum(r["filename"] == "shared.bin" for r in compact["loras"]), 1)
        self.assertEqual(compact["loras"][0]["branch_status"], "active")
        summary["loras"].reverse()
        self.assertEqual(wc.automatic_context(view, True), text)

    def test_broken_custom_schema_fails_closed_without_aborting_execution(self):
        class Broken:
            @classmethod
            def INPUT_TYPES(cls):
                raise RuntimeError("SECRET LOCAL PATH")
        hidden = SimpleNamespace(prompt={"1": {"class_type": "Broken", "inputs": {}}},
                                 unique_id="1", dynprompt=None)
        with patch.dict(sys.modules, {"nodes": SimpleNamespace(NODE_CLASS_MAPPINGS={"Broken": Broken})}):
            result = wc.inspection_for(hidden).inspect()
        self.assertEqual(result["status"], "unavailable")
        self.assertNotIn("SECRET", json.dumps(result))

    def test_chat_without_system_prompt_keeps_execution_instructions_before_user(self):
        user = {"role": "user", "content": "my task"}
        view = wc.RequestContext("CURRENT FACTS").attach([user])
        self.assertEqual(view[0]["role"], "system")
        self.assertEqual(view[-1], user)
        self.assertIn("CURRENT FACTS", view[0]["content"])
        self.assertEqual(len(view), 2)

    def test_historical_results_preserved_as_complete_exchanges(self):
        messages = [
            {"role": "assistant", "tool_calls": [
                {"id": "a", "function": {"name": "inspect_workflow"}},
                {"id": "b", "function": {"name": "web_search"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "old model"},
            {"role": "tool", "tool_call_id": "b", "content": "web evidence"},
            {"role": "assistant", "content": '{"tool":"inspect_workflow","args":{}}'},
            {"role": "user", "content": "TOOL_RESULT(inspect_workflow): old profile"},
        ]
        filtered = wc.historical_messages(messages)
        self.assertEqual(filtered, messages)
        self.assertIsNot(filtered, messages)
        self.assertEqual(len(filtered[0]["tool_calls"]), 2)
        self.assertEqual(len(messages[0]["tool_calls"]), 2)

    def test_legacy_filtered_checkpoints_are_invalidated_once(self):
        checkpoint = {"end": 3, "summary": "old"}
        self.assertIsNone(wc.checkpoint_for({"context_checkpoint": checkpoint}))
        self.assertEqual(wc.checkpoint_for({"context_checkpoint": checkpoint,
                                          "workflow_history_version": 2}), checkpoint)

    def test_canonical_setting_precedence(self):
        self.assertFalse(wc.include_context(False))
        self.assertTrue(wc.include_context(True))
        self.assertFalse(wc.include_context(None))
        self.assertFalse(wc.include_context("manual"))
        self.assertFalse(wc.tool_enabled({"inspect_workflow_tool": False, "workflow_tool": True}))
        self.assertFalse(wc.tool_enabled({"workflow_tool": True}))

    def test_opt_in_cache_fallback_preserves_disabled_memory(self):
        self.assertIs(wc.cache_fingerprint(False), False)
        self.assertTrue(math.isnan(wc.cache_fingerprint(False, True)))
        self.assertTrue(math.isnan(wc.cache_fingerprint(False, tool=True)))
        self.assertIs(wc.cache_fingerprint(memory.fingerprint(True, 7)), False)
        self.assertTrue(math.isnan(wc.cache_fingerprint(memory.fingerprint(True, -1))))


class WorkflowWireBudget(unittest.IsolatedAsyncioTestCase):
    async def test_wire_serialization_matches_engine_size_accounting(self):
        result = {"schema_version": 1, "status": "resolved",
                  "models": [{"id": str(i), "filename": "model.safetensors"} for i in range(40)]}
        serialized = await tool_dispatch_fixture.call_tool({"inspect_workflow": lambda args, session: result},
                                            "inspect_workflow", {}, None)
        self.assertEqual(serialized, json.dumps(result, separators=(",", ":")))
        self.assertEqual(json.loads(serialized), result)
