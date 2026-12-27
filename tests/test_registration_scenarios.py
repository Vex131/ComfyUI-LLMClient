"""Persistent agent scenarios exercised through the actual HTTP provider boundary."""
import asyncio
import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from aiohttp import web

from providers import client
from tests.test_agent import _with_server, delta_response, tool_call_chunks
from tests.test_timeouts import load_nodes


class RegistrationScenarios(unittest.TestCase):
    def setUp(self):
        from tests.file_fixture import document_path
        self.document_path = document_path(self)

    def test_discovery_direct_regular_call_is_not_exposed(self):
        requests = []

        async def handler(request):
            requests.append(await request.json())
            if len(requests) == 1:
                return delta_response(tool_call_chunks("web_search", '{"query":"x"}'))
            return delta_response([{"content": "done"}])

        async def run(session, base):
            module = load_nodes()["agent"]
            module.websearch.search = MagicMock(return_value="found")
            with patch.object(client, "resolve_key", return_value=""):
                await module.LLMAgent.execute(
                    {"base_url": base, "model": "m"}, "question",
                    agent_config={"tool_registration": "discovery", "tool_mode": "native",
                                  "assets_tool": False, "web_tool": True})
            self.assertEqual(json.loads(requests[-1]["messages"][-1]["content"])["status"],
                             "not_exposed")
            module.websearch.search.assert_not_called()

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        asyncio.run(_with_server(app, run))

    def test_discovery_inspection_is_historical(self):
        from core.workflow.context import has_historical_inspection
        self.assertTrue(has_historical_inspection([
            {"role": "assistant", "tool_calls": [{"id": "x", "function": {
                "name": "execute_tool", "arguments":
                    '{"name":"inspect_workflow","arguments":{}}'}}]},
            {"role": "tool", "tool_call_id": "x", "content": "{}"}]))

    def test_history_detection_requires_valid_discovery_exchanges(self):
        from core.workflow.context import has_historical_inspection
        for name in ("inspect_workflow", "execute_tool"):
            args = {} if name == "inspect_workflow" else {"name": "inspect_workflow", "arguments": {}}
            text = json.dumps({"tool": name, "args": args})
            pair = [{"role": "assistant", "content": text},
                    {"role": "user", "content": "TOOL_RESULT({}): {{}}".format(name)}]
            self.assertTrue(has_historical_inspection(pair))
            self.assertFalse(has_historical_inspection(pair[:1]))
        for args in ('{bad', '{"name":"inspect_workflow"}',
                     '{"name":"web_search","arguments":{}}', '[]'):
            pair = [{"role": "assistant", "tool_calls": [{"id": "x", "function": {
                        "name": "execute_tool", "arguments": args}}]},
                    {"role": "tool", "tool_call_id": "x", "content": "{}"}]
            self.assertFalse(has_historical_inspection(pair))
        self.assertFalse(has_historical_inspection([
            {"role": "assistant", "content": '{"tool":"execute_tool","args":{"name":"inspect_workflow","arguments":{}}}'},
            {"role": "user", "content": "TOOL_RESULT(other): {}"}]))

    def test_history_detection_uses_react_parser_semantics(self):
        from core.workflow.context import has_historical_inspection
        for name, args in (("inspect_workflow", {}),
                           ("execute_tool", {"name": "inspect_workflow", "arguments": {}})):
            obj = json.dumps({"tool": name, "args": args})
            result = {"role": "user", "content": "TOOL_RESULT({}): {{}}".format(name)}
            for content in ("```json\n" + obj + "\n```", "I will check. " + obj + " next."):
                pair = [{"role": "assistant", "content": content}, result]
                self.assertTrue(has_historical_inspection(pair), content)
                self.assertFalse(has_historical_inspection(pair[:1]))
                self.assertFalse(has_historical_inspection(
                    pair[:1] + [{"role": "user", "content": "TOOL_RESULT(other): {}"}]))
            for content in ('{"final":"done"} ' + obj,
                            '{"tool":"web_search","args":{}} ' + obj,
                            '{"final":"done","tool":"inspect_workflow","args":{}}',
                            '```json\n{"tool":"web_search","args":{}}\n```\n' + obj,
                            "broken {not json"):
                self.assertFalse(has_historical_inspection(
                    [{"role": "assistant", "content": content}, result]), content)

    def test_public_surface_enforced_across_protocols_and_strategies(self):
        state = {}
        requests = []

        async def handler(request):
            body = await request.json()
            requests.append(copy.deepcopy(body))
            if state["mode"] == "auto" and body.get("tools"):
                return web.Response(status=400, text="tools not supported")
            if state["step"] == 0:
                state["step"] += 1
                if state["mode"] == "native":
                    return delta_response(tool_call_chunks(state["name"], json.dumps(state["args"])))
                return delta_response([{"content": json.dumps(
                    {"tool": state["name"], "args": state["args"]})}])
            return delta_response([{"content": "done" if state["mode"] == "native"
                                    else '{"final":"done"}'}])

        async def run(session, base):
            module = load_nodes()["agent"]
            module.websearch.search = MagicMock(return_value="found")
            with patch.object(client, "resolve_key", return_value=""):
                for strategy in ("dynamic", "static", "discovery"):
                    for mode in ("native", "json", "auto"):
                        for name, args, status in (
                                ("web_search", {"query": "x"}, "ok" if strategy != "discovery" else "not_exposed"),
                                ("execute_tool", {"name": "web_search", "arguments": {"query": "x"}},
                                 "ok" if strategy == "discovery" else "not_exposed"),
                                ("execute_tool", {"name": "execute_tool", "arguments": {}},
                                 "invalid_arguments" if strategy == "discovery" else "not_exposed"),
                                ("unregistered_secret", {}, "not_exposed")):
                            state.update(mode=mode, name=name, args=args, step=0)
                            await module.LLMAgent.execute(
                                {"base_url": base, "model": "m"}, "question",
                                agent_config={"tool_registration": strategy, "tool_mode": mode,
                                              "assets_tool": False, "web_tool": True})
                            content = requests[-1]["messages"][-1]["content"]
                            if mode != "native":
                                content = content.split(": ", 1)[1]
                            if status == "ok":
                                self.assertEqual(content, "found")
                            else:
                                self.assertEqual(json.loads(content)["status"], status)
            self.assertEqual(module.websearch.search.call_count, 9)

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        asyncio.run(_with_server(app, run))

    def test_invalid_native_json_and_react_arguments_never_execute(self):
        requests = []
        state = {"mode": "native", "turn": 0}

        async def handler(request):
            requests.append(await request.json())
            first = state["turn"] == 0
            state["turn"] += 1
            if state["mode"] == "native":
                return (delta_response(tool_call_chunks("web_search", "{broken")) if first
                        else delta_response([{"content": "done"}]))
            return delta_response([{"content": (
                '{"tool":"web_search","args":[]}' if first else '{"final":"done"}')}])

        async def run(session, base):
            module = load_nodes()["agent"]
            module.websearch.search = MagicMock(return_value="must not execute")
            with patch.object(client, "resolve_key", return_value=""):
                for mode in ("native", "json"):
                    state.update(mode=mode, turn=0)
                    before = len(requests)
                    await module.LLMAgent.execute(
                        {"base_url": base, "model": "m"}, "question",
                        agent_config={"tool_registration": "static", "tool_mode": mode,
                                      "assets_tool": False, "web_tool": True})
                    result_message = requests[before + 1]["messages"][-1]
                    result = (result_message["content"] if mode == "native" else
                              result_message["content"].split(": ", 1)[1])
                    self.assertEqual(json.loads(result)["status"], "invalid_arguments")
            module.websearch.search.assert_not_called()

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        asyncio.run(_with_server(app, run))

    def test_discovery_lists_only_current_tools_and_denies_stale_details_and_execution(self):
        requests, state = [], {"actions": []}
        inspection = SimpleNamespace(inspect=MagicMock(return_value={"status": "ok"}))

        async def handler(request):
            body = await request.json()
            requests.append(copy.deepcopy(body))
            if state["actions"]:
                name, args = state["actions"].pop(0)
                return delta_response(tool_call_chunks(name, json.dumps(args)))
            return delta_response([{"content": "answer"}])

        async def run(session, base):
            module = load_nodes()["agent"]
            entry = {"messages": [], "runs": []}
            result_sets = []
            with patch.object(client, "resolve_key", return_value=""), \
                    patch.object(module.wc, "inspection_for", return_value=inspection):
                for enabled in (False, True, False):
                    actions = [
                        ("list_available_tools", {}),
                        ("get_tool_details", {"name": "inspect_workflow"}),
                        ("execute_tool", {"name": "inspect_workflow", "arguments": {}}),
                    ]
                    state["actions"] = list(actions)
                    before = len(requests)
                    await module.LLMAgent._execute(
                        {"base_url": base, "model": "m"}, "question",
                        {"tool_registration": "discovery", "tool_mode": "native",
                         "assets_tool": False, "web_tool": False,
                         "inspect_workflow_tool": enabled},
                        None, "medium", -1, None, "auto", entry, None)
                    result_sets.append([
                        json.loads(next(m["content"] for m in reversed(r["messages"])
                                        if m.get("role") == "tool"))
                        for r in requests[before + 1:before + 4]])
            return result_sets

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        disabled, enabled, revoked = asyncio.run(_with_server(app, run))
        self.assertEqual(disabled[0]["tools"], [])
        self.assertEqual(revoked[0]["tools"], [])
        self.assertEqual(disabled[1]["status"], "unknown")
        self.assertEqual(revoked[1]["status"], "unknown")
        self.assertEqual(disabled[2]["status"], "disabled")
        self.assertEqual(revoked[2]["status"], "disabled")
        self.assertEqual(enabled[0]["status"], "ok")
        self.assertEqual([tool["name"] for tool in enabled[0]["tools"]], ["inspect_workflow"])
        self.assertEqual(set(enabled[0]["tools"][0]), {"name", "description", "group"})
        self.assertEqual(enabled[1]["tool"]["name"], "inspect_workflow")
        self.assertEqual(enabled[2]["status"], "ok")
        self.assertEqual(inspection.inspect.call_count, 1)

    def test_real_compaction_after_policy_change_preserves_denial_and_exchanges(self):
        requests = []

        async def handler(request):
            body = await request.json()
            requests.append(copy.deepcopy(body))
            last = body["messages"][-1]
            if "Summarize the earlier conversation" in str(last.get("content", "")):
                return delta_response([{"content": "Earlier turns summarized."}])
            if last.get("role") == "tool":
                return delta_response([{"content": "y" * 10000}])
            return delta_response(tool_call_chunks("web_search", '{"query":"x"}'))

        async def run(session, base):
            module = load_nodes()["agent"]
            module.websearch.search = MagicMock(return_value="found")
            entry = {"messages": [], "runs": []}
            with patch.object(client, "resolve_key", return_value=""):
                for i in range(7):
                    await module.LLMAgent._execute(
                        {"base_url": base, "model": "m"}, "x" * 6000,
                        {"tool_registration": "static", "tool_mode": "native",
                         "assets_tool": False, "web_tool": i < 6},
                        {"max_context": 45000, "max_output_tokens": 1000},
                        "medium", -1, None, "auto", entry, None,
                        {"enabled": True, "buffer": "45%", "keep_recent_tokens": 100}
                        if i == 6 else None)
            return entry

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        entry = asyncio.run(_with_server(app, run))
        summaries = [r for r in requests if any("Summarize the earlier conversation"
                     in str(m.get("content", "")) for m in r["messages"])]
        self.assertTrue(summaries, "the actual Compactor must produce a summary")
        self.assertIsNotNone(entry.get("context_checkpoint"))
        final_request = requests[-1]
        result = json.loads(next(m["content"] for m in reversed(final_request["messages"])
                                 if m.get("role") == "tool"))
        self.assertEqual(result["status"], "disabled")
        policy_texts = [m["content"] for m in final_request["messages"]
                        if "supersedes earlier policies" in str(m.get("content", ""))]
        self.assertTrue(policy_texts)
        self.assertNotIn("web_search", policy_texts[-1])
        for request in requests:
            pending = set()
            for message in request["messages"]:
                if message.get("role") == "assistant":
                    pending.update(c["id"] for c in message.get("tool_calls", []))
                if message.get("role") == "tool":
                    self.assertIn(message.get("tool_call_id"), pending)
                    pending.remove(message["tool_call_id"])
            self.assertFalse(pending)

    def test_saved_session_checkpoint_survives_permission_and_dependency_changes(self):
        requests = []
        state = {"seed": True, "attack": False, "strategy": "static"}

        async def handler(request):
            body = await request.json()
            requests.append(copy.deepcopy(body))
            last = body["messages"][-1]
            if "Summarize the earlier conversation" in str(last.get("content", "")):
                return delta_response([{"content": "Persistent checkpoint summary."}])
            if last.get("role") == "tool":
                return delta_response([{"content": "y" * 7200 if state["seed"] else "done"}])
            if state["seed"] or state["attack"]:
                name = "execute_tool" if state["strategy"] == "discovery" else "web_search"
                args = ({"name": "web_search", "arguments": {"query": "x"}}
                        if name == "execute_tool" else {"query": "x"})
                return delta_response(tool_call_chunks(name, json.dumps(args)))
            return delta_response([{"content": "done"}])

        async def run(session, base):
            module = load_nodes()["agent"]
            module.websearch.search = MagicMock(return_value="found")
            index = SimpleNamespace(search=MagicMock(return_value="passage"))
            with tempfile.TemporaryDirectory() as directory, \
                    patch.object(module.conversation_memory, "session_directory", return_value=Path(directory)), \
                    patch.object(module.rag, "load_index", return_value=index), \
                    patch.object(client, "resolve_key", return_value=""):
                for strategy in ("static", "discovery"):
                    state.update(seed=True, attack=False, strategy=strategy)
                    identifier = module.conversation_memory.new_session()
                    path = module.conversation_memory._session_path("agent", identifier)
                    cfg = {"tool_registration": strategy, "tool_mode": "native",
                           "assets_tool": False, "web_tool": True,
                           "rag_config": {"embedding_model_path": "model", "top_k": 2}}
                    common = {"model": {"base_url": base, "model": "m"},
                              "agent_config": cfg, "memory": True, "sessions": identifier}
                    for _ in range(9):
                        await module.LLMAgent.execute(prompt="x" * 4400, **common)
                    await module.LLMAgent.execute(
                        prompt="x" * 4400, model_config={"max_context": 45000, "max_output_tokens": 1000},
                        context_management={"enabled": True, "buffer": "45%", "keep_recent_tokens": 100},
                        **common)
                    saved = json.loads(path.read_text(encoding="utf-8"))
                    checkpoint = copy.deepcopy(saved["context_checkpoint"])
                    self.assertIsNotNone(checkpoint)
                    self.assertEqual(checkpoint["summary"], "Persistent checkpoint summary.")
                    summary_count = sum("Summarize the earlier conversation" in str(r["messages"][-1].get("content", ""))
                                        for r in requests)
                    state["seed"] = False
                    saved["context_usage_anchor"] = {"count": 1, "tokens": 1, "digest": "old"}
                    path.write_text(json.dumps(saved), encoding="utf-8")
                    for web_enabled, connected, local in (
                            (False, False, False), (True, True, True),
                            (True, True, True), (False, False, False)):
                        previous = saved["messages"]
                        cfg.update(web_tool=web_enabled, allow_local_web=local)
                        state["attack"] = not web_enabled
                        before = len(requests)
                        original_compactor = module.context.Compactor
                        captured = []

                        def capture_permission(*args, **kwargs):
                            captured.append((args[2], args[3]))
                            return original_compactor(*args, **kwargs)

                        with patch.object(module.context, "Compactor", side_effect=capture_permission):
                            await module.LLMAgent.execute(
                                prompt="next", model_config={"max_context": 45000, "max_output_tokens": 1000},
                                context_management={"enabled": True, "buffer": "45%", "keep_recent_tokens": 100},
                                documents={"file_path": self.document_path} if connected else None, **common)
                        self.assertEqual(captured[0][0], checkpoint)
                        if not web_enabled:
                            self.assertIsNone(captured[0][1])
                        saved = json.loads(path.read_text(encoding="utf-8"))
                        self.assertEqual(saved["messages"][:len(previous)], previous)
                        self.assertEqual(saved["context_checkpoint"], checkpoint)
                        turn = requests[before:]
                        self.assertTrue(all(any("Persistent checkpoint summary." in str(m.get("content", ""))
                                                for m in r["messages"]) for r in turn))
                        policies = [m["content"] for m in turn[0]["messages"]
                                    if "supersedes earlier policies" in str(m.get("content", ""))]
                        self.assertTrue(policies)
                        self.assertEqual('"allow_local_web":true' in policies[-1], local)
                        self.assertEqual('"web_search"' in policies[-1], web_enabled)
                        self.assertEqual('"search_documents"' in policies[-1], connected)
                        if not web_enabled:
                            self.assertEqual(json.loads(turn[-1]["messages"][-1]["content"])["status"],
                                             "disabled")
                    self.assertEqual(summary_count, sum(
                        "Summarize the earlier conversation" in str(r["messages"][-1].get("content", ""))
                        for r in requests))
                    original_compactor = module.context.Compactor
                    for change in ({"tool_mode": "json"},
                                   {"tool_registration": "static" if strategy == "discovery" else "discovery"},
                                   {"system_prompt": "Changed system"}):
                        cfg.update(change)
                        seen = []

                        def capture(*args, **kwargs):
                            seen.append(args[2])
                            return original_compactor(*args, **kwargs)

                        # Keep the mock provider in native mode when testing only construction.
                        # Return a valid final for either protocol.
                        state["attack"] = False
                        with patch.object(module.context, "Compactor", side_effect=capture):
                            await module.LLMAgent.execute(
                                prompt="switch", model_config={"max_context": 90000, "max_output_tokens": 1000},
                                context_management={"enabled": True, "buffer": "15%", "keep_recent_tokens": 100},
                                **common)
                        self.assertEqual(seen, [None])
                    legacy = json.loads(path.read_text(encoding="utf-8"))
                    legacy.pop("agent_representation_signature", None)
                    legacy["agent_policy_signature"] = "old-format"
                    path.write_text(json.dumps(legacy), encoding="utf-8")
                    seen = []
                    with patch.object(module.context, "Compactor", side_effect=capture):
                        await module.LLMAgent.execute(
                            prompt="legacy", model_config={"max_context": 90000, "max_output_tokens": 1000},
                            context_management={"enabled": True, "buffer": "15%", "keep_recent_tokens": 100},
                            **common)
                    self.assertEqual(seen, [None])

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        asyncio.run(_with_server(app, run))

    def test_discovery_history_restores_workflow_guidance_after_switch(self):
        requests, state = [], {"step": 0, "mode": "native"}
        inspection = SimpleNamespace(inspect=MagicMock(return_value={"status": "ok"}))

        async def handler(request):
            body = await request.json()
            requests.append(copy.deepcopy(body))
            if state["step"] == 0:
                state["step"] = 1
                args = {"name": "inspect_workflow", "arguments": {}}
                if state["mode"] == "native":
                    return delta_response(tool_call_chunks("execute_tool", json.dumps(args)))
                content = json.dumps({"tool": "execute_tool", "args": args})
                if state["format"] == "fenced":
                    content = "```json\n" + content + "\n```"
                elif state["format"] == "embedded":
                    content = "Checking workflow: " + content + " now."
                return delta_response([{"content": content}])
            return delta_response([{"content": "done" if state["mode"] == "native"
                                    else '{"final":"done"}'}])

        async def run(session, base):
            module = load_nodes()["agent"]
            with patch.object(client, "resolve_key", return_value=""), \
                    patch.object(module.wc, "inspection_for", return_value=inspection):
                for mode, format_name in (("native", "plain"), ("json", "plain"),
                                          ("json", "fenced"), ("json", "embedded")):
                    for target in ("dynamic", "static"):
                        state.update(step=0, mode=mode, format=format_name)
                        entry = {"messages": [], "runs": []}
                        await module.LLMAgent._execute(
                            {"base_url": base, "model": "m"}, "question",
                            {"tool_registration": "discovery", "tool_mode": mode,
                             "assets_tool": False, "web_tool": False, "inspect_workflow_tool": True},
                            None, "medium", -1, None, "auto", entry, None)
                        previous = copy.deepcopy(entry["messages"])
                        self.assertTrue(any(str(m.get("content", "")).startswith(
                            "TOOL_RESULT(execute_tool):") for m in previous) if mode == "json"
                            else any(m.get("role") == "tool" for m in previous))
                        await module.LLMAgent._execute(
                            {"base_url": base, "model": "m"}, "continue",
                            {"tool_registration": target, "tool_mode": mode,
                             "assets_tool": False, "web_tool": False, "inspect_workflow_tool": False},
                            None, "medium", -1, None, "auto", entry, None)
                        self.assertEqual(entry["messages"][:len(previous)], previous)
                        if target == "dynamic":
                            self.assertIn(module.wc.CONTEXT_SYSTEM, requests[-1]["messages"][0]["content"])
                        else:
                            self.assertNotIn("When authorized and relevant", requests[-1]["messages"][0]["content"])
                        self.assertNotIn(module.wc.CONTEXT_SYSTEM, json.dumps(entry))

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        asyncio.run(_with_server(app, run))

    def test_strategy_protocol_switches_and_fallback_do_not_persist_protocol(self):
        requests, state = [], {"step": 0}

        async def handler(request):
            body = await request.json()
            requests.append(copy.deepcopy(body))
            step = state["step"]
            state["step"] += 1
            if state["mode"] == "auto" and step == 0:
                return web.Response(status=400, text="tools not supported")
            if state["mode"] != "native":
                if ("tools" in body or any(m.get("role") == "tool" or "tool_calls" in m
                                           for m in body["messages"])):
                    return web.Response(status=400, text="native tool history not supported")
                self.assertTrue(all(m["role"] in ("system", "user", "assistant")
                                    for m in body["messages"]))
            first = step == (1 if state["mode"] == "auto" else 0)
            name = "execute_tool" if state["strategy"] == "discovery" else "web_search"
            args = ({"name": "web_search", "arguments": {"query": "x"}}
                    if name == "execute_tool" else {"query": "x"})
            if state["mode"] == "native":
                return (delta_response(tool_call_chunks(name, json.dumps(args))) if first
                        else delta_response([{"content": "done"}]))
            return delta_response([{"content": json.dumps(
                {"tool": name, "args": args} if first else {"final": "done"})}])

        async def run(session, base):
            module = load_nodes()["agent"]
            module.websearch.search = MagicMock(return_value="found")
            entry = {"messages": [], "runs": []}
            with patch.object(client, "resolve_key", return_value=""):
                for strategy, mode in (("dynamic", "native"), ("static", "json"),
                                       ("discovery", "auto")):
                    previous = copy.deepcopy(entry["messages"])
                    state.update(step=0, strategy=strategy, mode=mode)
                    output = await module.LLMAgent._execute(
                        {"base_url": base, "model": "m"}, "question",
                        {"tool_registration": strategy, "tool_mode": mode,
                         "assets_tool": False, "web_tool": mode == "native"},
                        None, "medium", -1, None, "auto", entry, None)
                    self.assertEqual(output[0], "done")
                    self.assertEqual(entry["messages"][:len(previous)], previous)
                    if mode != "native":
                        result_message = requests[-1]["messages"][-1]["content"]
                        self.assertEqual(json.loads(result_message.split(": ", 1)[1])["status"], "disabled")
            self.assertEqual(module.websearch.search.call_count, 1)
            return entry

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        entry = asyncio.run(_with_server(app, run))
        self.assertNotIn("Native tool-calling is not available", json.dumps(entry))
        for request in requests:
            self.assertEqual(sum(m["role"] == "system" for m in request["messages"]), 1)
            self.assertLessEqual(json.dumps(request["messages"]).count(
                "Native tool-calling is not available"), 1)

    def test_auto_without_schemas_projects_saved_native_history(self):
        requests = []
        state = {"auto": False}

        async def handler(request):
            body = await request.json()
            requests.append(copy.deepcopy(body))
            if state["auto"]:
                if ("tools" in body or any(m.get("role") == "tool" or "tool_calls" in m
                                           for m in body["messages"])):
                    return web.Response(status=400, text="native tool history not supported")
                return delta_response([{"content": "plain final"}])
            if body["messages"][-1].get("role") == "tool":
                return delta_response([{"content": "native final"}])
            return delta_response(tool_call_chunks("web_search", '{"query":"x"}'))

        async def run(session, base):
            module = load_nodes()["agent"]
            module.websearch.search = MagicMock(return_value="found")
            entry = {"messages": [], "runs": []}
            with patch.object(client, "resolve_key", return_value=""):
                config = {"tool_registration": "dynamic", "tool_mode": "native",
                          "assets_tool": False, "web_tool": True}
                await module.LLMAgent._execute(
                    {"base_url": base, "model": "m"}, "question", config,
                    None, "medium", -1, None, "auto", entry, None)
                previous = copy.deepcopy(entry["messages"])
                self.assertTrue(any(m.get("tool_calls") for m in previous))
                self.assertTrue(any(m.get("role") == "tool" for m in previous))
                state["auto"] = True
                config.update(tool_mode="auto", web_tool=False)
                output = await module.LLMAgent._execute(
                    {"base_url": base, "model": "m"}, "continue", config,
                    None, "medium", -1, None, "auto", entry, None)
                self.assertEqual(output[0], "plain final")
                self.assertEqual(entry["messages"][:len(previous)], previous)
                self.assertTrue(all(m["role"] in ("system", "user", "assistant")
                                    for m in requests[-1]["messages"]))
                self.assertNotIn("Application record: historical", json.dumps(entry))
                self.assertNotIn("Native tool-calling is not available", json.dumps(entry))

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        asyncio.run(_with_server(app, run))

    def test_json_projection_budget_excludes_checkpointed_native_history(self):
        requests = []

        async def handler(request):
            requests.append(await request.json())
            return delta_response([{"content": '{"final":"done"}'}])

        async def run(session, base):
            module = load_nodes()["agent"]
            old = [{"role": "user", "content": "Earlier question"}]
            for i in range(1000):
                call_id = "call-{}".format(i)
                old.extend([
                    {"role": "assistant", "content": None, "tool_calls": [
                        {"id": call_id, "type": "function", "function": {
                            "name": "web_search", "arguments": '{"query":"x"}'}}]},
                    {"role": "tool", "tool_call_id": call_id, "content": "found"},
                ])
            checkpoint = {"end": len(old), "summary": "Earlier work", "pinned": []}
            entry = {"messages": copy.deepcopy(old), "runs": [],
                     "context_checkpoint": copy.deepcopy(checkpoint)}
            with patch.object(client, "resolve_key", return_value=""):
                for _ in range(2):
                    output = await module.LLMAgent._execute(
                        {"base_url": base, "model": "m"}, "continue",
                        {"tool_registration": "dynamic", "tool_mode": "json",
                         "assets_tool": False, "web_tool": True},
                        {"max_context": 16000, "max_output_tokens": 1000},
                        "medium", -1, None, "auto", entry, None,
                        {"enabled": True, "buffer": "15%", "keep_recent_tokens": 100})
                    self.assertEqual(output[0], "done")
                    self.assertEqual(entry["messages"][:len(old)], old)
                    self.assertEqual(entry["context_checkpoint"], checkpoint)
            self.assertEqual(len(requests), 2)
            for request in requests:
                self.assertTrue(any("Earlier work" in str(m.get("content", ""))
                                    for m in request["messages"]))
                self.assertFalse(any(m.get("role") == "tool" or "tool_calls" in m
                                     for m in request["messages"]))

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        asyncio.run(_with_server(app, run))

    def test_json_compaction_projects_native_history_in_summary_and_request(self):
        requests = []
        state = {"json": False}

        async def handler(request):
            body = await request.json()
            requests.append(copy.deepcopy(body))
            if state["json"]:
                if ("tools" in body or any(m.get("role") == "tool" or "tool_calls" in m
                                           for m in body["messages"])):
                    return web.Response(status=400, text="native tool history not supported")
                if "Summarize the earlier conversation" in str(body["messages"][-1].get("content", "")):
                    return delta_response([{"content": "Earlier turns summarized."}])
                return delta_response([{"content": '{"final":"done"}'}])
            if body["messages"][-1].get("role") == "tool":
                return delta_response([{"content": "y" * 10000}])
            return delta_response(tool_call_chunks("web_search", '{"query":"x"}'))

        async def run(session, base):
            module = load_nodes()["agent"]
            module.websearch.search = MagicMock(return_value="found")
            entry = {"messages": [], "runs": []}
            with patch.object(client, "resolve_key", return_value=""):
                for i in range(7):
                    if i == 6:
                        state["json"] = True
                        previous = copy.deepcopy(entry["messages"])
                    output = await module.LLMAgent._execute(
                        {"base_url": base, "model": "m"}, "x" * 6000,
                        {"tool_registration": "static", "tool_mode": "json" if i == 6 else "native",
                         "assets_tool": False, "web_tool": True},
                        {"max_context": 45000, "max_output_tokens": 1000},
                        "medium", -1, None, "auto", entry, None,
                        {"enabled": True, "buffer": "45%", "keep_recent_tokens": 100}
                        if i == 6 else None)
                self.assertEqual(output[0], "done")
                self.assertEqual(entry["messages"][:len(previous)], previous)
                self.assertIsNotNone(entry.get("context_checkpoint"))
            return entry

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        entry = asyncio.run(_with_server(app, run))
        self.assertTrue(any("Summarize the earlier conversation" in str(r["messages"][-1].get("content", ""))
                            for r in requests))
        self.assertNotIn("Application record: historical", json.dumps(entry))

    def test_document_connection_changes_do_not_leak_configuration(self):
        requests, calls = [], []
        index = SimpleNamespace(search=MagicMock(return_value="public passage"))
        state = {"turn": 0, "strategy": "static"}

        async def handler(request):
            requests.append(await request.json())
            first = state["turn"] % 2 == 0
            state["turn"] += 1
            if first:
                name = "execute_tool" if state["strategy"] == "discovery" else "search_documents"
                args = ({"name": "search_documents", "arguments": {"query": "question"}}
                        if name == "execute_tool" else {"query": "question"})
                return delta_response(tool_call_chunks(name, json.dumps(args)))
            return delta_response([{"content": "answer"}])

        async def run(session, base):
            module = load_nodes()["agent"]
            with patch.object(client, "resolve_key", return_value=""), \
                    patch.object(module.rag, "load_index", return_value=index):
                for strategy in ("static", "discovery"):
                    state["strategy"] = strategy
                    entry = {"messages": [], "runs": []}
                    for connected in (False, True, False):
                        before = len(requests)
                        await module.LLMAgent._execute(
                            {"base_url": base, "model": "m"}, "question",
                            {"tool_registration": strategy, "tool_mode": "native",
                             "assets_tool": False, "web_tool": False,
                             "rag_config": {"embedding_model_path": "PRIVATE-EMBEDDING-PATH",
                                            "top_k": 2}},
                            None, "medium", -1, None, "auto", entry,
                            {"file_path": self.document_path} if connected else None)
                        response = requests[before + 1]
                        calls.append(next(m["content"] for m in reversed(response["messages"])
                                          if m.get("role") == "tool"))
        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        asyncio.run(_with_server(app, run))
        self.assertEqual(index.search.call_count, 2)
        for group, status in ((calls[:3], "not_exposed"), (calls[3:], "unavailable")):
            self.assertEqual(json.loads(group[0])["status"], status)
            self.assertEqual(group[1], "public passage")
            self.assertEqual(json.loads(group[2])["status"], status)
        self.assertNotIn("PRIVATE-DOCUMENT-PATH", json.dumps(requests))
        self.assertNotIn("PRIVATE-EMBEDDING-PATH", json.dumps(requests))

    def test_persistent_inspection_permission_changes_keep_prefix(self):
        requests = []
        inspection = SimpleNamespace(inspect=MagicMock(return_value={"status": "ok"}))
        turn = 0

        async def handler(request):
            nonlocal turn
            requests.append(await request.json())
            turn += 1
            if turn % 2:
                return delta_response(tool_call_chunks("inspect_workflow", "{}"))
            return delta_response([{"content": "answer"}])

        async def run(session, base):
            module = load_nodes()["agent"]
            entry = {"messages": [], "runs": []}
            with patch.object(client, "resolve_key", return_value=""), \
                    patch.object(module.wc, "inspection_for", return_value=inspection):
                for enabled in (False, True, False):
                    await module.LLMAgent._execute(
                        {"base_url": base, "model": "m"}, "question",
                        {"tool_registration": "static", "tool_mode": "native",
                         "assets_tool": False, "web_tool": False,
                         "inspect_workflow_tool": enabled},
                        None, "medium", -1, None, "auto", entry, None)
            return entry

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        entry = asyncio.run(_with_server(app, run))
        self.assertEqual(inspection.inspect.call_count, 1)
        self.assertEqual(len({json.dumps(r["tools"], sort_keys=True) for r in requests}), 1)
        self.assertEqual(len({r["messages"][0]["content"] for r in requests}), 1)
        self.assertEqual(requests[2]["messages"][:len(requests[1]["messages"])],
                         requests[1]["messages"])
        self.assertEqual(requests[4]["messages"][:len(requests[3]["messages"])],
                         requests[3]["messages"])
        results = [json.loads(next(m["content"] for m in reversed(request["messages"])
                                   if m.get("role") == "tool"))
                   for request in requests[1::2]]
        self.assertEqual([item["status"] for item in results], ["disabled", "ok", "disabled"])
        self.assertEqual(sum("_llmclient_tool_policy" in item for item in entry["messages"]), 3)
        self.assertNotIn("_llmclient_tool_policy", json.dumps(requests))


if __name__ == "__main__":
    unittest.main()
