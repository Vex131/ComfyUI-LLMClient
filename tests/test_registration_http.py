"""Exercise real provider HTTP requests for tool registration strategies."""
import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp import web

from providers import client
from tests.test_agent import _with_server, delta_response, tool_call_chunks
from tests.test_timeouts import load_nodes


class RegistrationHTTPTests(unittest.TestCase):
    def test_compacted_requests_restore_policy_and_preserve_permission_changed_checkpoint(self):
        requests, checkpoints = [], []

        class Compactor:
            def __init__(self, config, sampling, checkpoint, anchor, model_key):
                checkpoints.append(checkpoint)
                self.checkpoint = {"end": 1, "summary": "prior"}
                self.anchor = None
                self.budget = 100000

            async def prepare(self, messages, summarize, tools):
                return [messages[0], {"role": "user", "content": "prior summary"}, messages[-1]]

        async def handler(request):
            requests.append(await request.json())
            return delta_response([{"content": "answer"}])

        async def run(session, base):
            module = load_nodes()["agent"]
            entry = {"messages": [], "runs": []}
            with patch.object(client, "resolve_key", return_value=""), \
                    patch.object(module.context, "Compactor", Compactor):
                for enabled in (False, False, True):
                    await module.LLMAgent._execute(
                        {"base_url": base, "model": "m"}, "hello",
                        {"tool_registration": "static", "tool_mode": "native",
                         "assets_tool": enabled, "web_tool": enabled},
                         {"max_context": 100000, "max_output_tokens": 1000},
                         "medium", -1, None, "auto", entry, None, {"enabled": True})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        asyncio.run(_with_server(app, run))
        self.assertEqual(checkpoints, [None, {"end": 1, "summary": "prior"},
                                       {"end": 1, "summary": "prior"}])
        for request in requests:
            self.assertEqual(sum("supersedes earlier policies" in str(m.get("content", ""))
                                 for m in request["messages"]), 1)
            self.assertNotIn("_llmclient_tool_policy", json.dumps(request))
        self.assertIn("web_search", requests[-1]["messages"][-2]["content"])

    def test_nine_combinations_dispatch_and_auto_fallback_over_http(self):
        async def run_case(session, base, node, state, strategy, mode, enabled):
            state.update(strategy=strategy, mode=mode, turn=0, requests=[])
            result = await node.execute({"base_url": base, "model": "m"}, "find",
                                        agent_config={"tool_registration": strategy, "tool_mode": mode,
                                                      "assets_tool": True, "web_tool": enabled})
            self.assertEqual(result[0], "done")
            self.assertGreaterEqual(len(state["requests"]), 2)
            self.assertNotIn("_llmclient_tool_policy", json.dumps(state["requests"]))
            messages = state["requests"][-1]["messages"]
            tool_result = next(
                m["content"] if m.get("role") == "tool" else m["content"].split(": ", 1)[1]
                for m in reversed(messages)
                if m.get("role") == "tool" or
                (m.get("role") == "user" and str(m.get("content", "")).startswith("TOOL_RESULT(")))
            if enabled:
                self.assertEqual(tool_result, "result")
            else:
                self.assertEqual(json.loads(tool_result)["status"],
                                 "not_exposed" if strategy == "dynamic" else "disabled")

        state = {}

        async def handler(request):
            body = await request.json()
            state["requests"].append(body)
            turn = state["turn"]
            state["turn"] += 1
            mode, strategy = state["mode"], state["strategy"]
            if mode == "auto" and turn == 0:
                return web.Response(status=400, text="tools not supported")
            first = turn == (1 if mode == "auto" else 0)
            name = "execute_tool" if strategy == "discovery" else "web_search"
            args = ({"name": "web_search", "arguments": {"query": "hello"}}
                    if strategy == "discovery" else {"query": "hello"})
            if mode == "native":
                return (delta_response(tool_call_chunks(name, json.dumps(args))) if first
                        else delta_response([{"content": "done"}]))
            text = json.dumps({"tool": name, "args": args} if first else {"final": "done"})
            return delta_response([{"content": text}])

        async def run(session, base):
            node_module = load_nodes()["agent"]
            node_module.websearch.search = AsyncMock(return_value="result")
            with patch.object(client, "resolve_key", return_value=""):
                for strategy in ("dynamic", "static", "discovery"):
                    for mode in ("native", "json", "auto"):
                        for enabled in (True, False):
                            await run_case(session, base, node_module.LLMAgent, state, strategy, mode, enabled)
            self.assertEqual(node_module.websearch.search.await_count, 9)

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        asyncio.run(_with_server(app, run))

    def test_policy_events_append_only_across_persistent_turns(self):
        requests = []

        async def handler(request):
            requests.append(await request.json())
            return delta_response([{"content": "answer"}])

        async def run(session, base):
            node = load_nodes()["agent"].LLMAgent
            entry = {"messages": [], "runs": []}
            with patch.object(client, "resolve_key", return_value=""):
                for enabled in (False, False, True, False):
                    await node._execute({"base_url": base, "model": "m"}, "hello",
                                        {"tool_registration": "static", "tool_mode": "native",
                                         "assets_tool": enabled, "web_tool": enabled},
                                        None, "medium", -1, None, "auto", entry, None)
            return entry

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        entry = asyncio.run(_with_server(app, run))
        self.assertEqual(len(requests), 4)
        self.assertEqual(len({r["messages"][0]["content"] for r in requests}), 1)
        self.assertEqual([sum("supersedes earlier policies" in str(m.get("content", ""))
                              for m in r["messages"]) for r in requests], [1, 1, 2, 3])
        self.assertEqual(sum("_llmclient_tool_policy" in m for m in entry["messages"]), 3)
        self.assertNotIn("_llmclient_tool_policy", json.dumps(requests))
        self.assertEqual(requests[1]["messages"][1:4], requests[2]["messages"][1:4])

    def test_nine_combinations_and_stable_catalogs(self):
        requests = []

        async def handler(request):
            body = await request.json()
            requests.append(body)
            text = '{"final":"ok"}' if "Native tool-calling is not available" in json.dumps(
                body["messages"]) else "ok"
            return delta_response([{"content": text}])

        async def run(session, base):
            node = load_nodes()["agent"].LLMAgent
            with patch.object(client, "resolve_key", return_value=""):
                for strategy in ("dynamic", "static", "discovery"):
                    for mode in ("native", "json", "auto"):
                        for enabled in (False, True):
                            await node.execute({"base_url": base, "model": "m"}, "hello",
                                               agent_config={"tool_registration": strategy,
                                                             "tool_mode": mode,
                                                             "assets_tool": enabled,
                                                             "web_tool": enabled})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        asyncio.run(_with_server(app, run))
        self.assertEqual(len(requests), 18)
        for strategy_index, strategy in enumerate(("dynamic", "static", "discovery")):
            for mode_index, mode in enumerate(("native", "json", "auto")):
                off, on = requests[strategy_index * 6 + mode_index * 2:
                                   strategy_index * 6 + mode_index * 2 + 2]
                self.assertNotIn("_llmclient_tool_policy", json.dumps([off, on]))
                if strategy != "dynamic":
                    self.assertEqual(off["messages"][0], on["messages"][0])
                    self.assertIn("supersedes earlier policies", json.dumps(off["messages"]))
                    self.assertNotEqual(off["messages"][1], on["messages"][1])
                    if mode != "json":
                        self.assertEqual(off["tools"], on["tools"])
                        self.assertEqual(len(off["tools"]), 6 if strategy == "static" else 3)
                if mode == "json":
                    self.assertNotIn("tools", on)


if __name__ == "__main__":
    unittest.main()
