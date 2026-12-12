import json
import asyncio
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer
from core import continuation, session_transport, execution_events, stats, memory
from providers import client
from tests.test_timeouts import load_nodes


class ContinuationTests(unittest.IsolatedAsyncioTestCase):
    async def test_generate_inherits_bounded_advisory_boundary_and_strict_rejects(self):
        nodes = load_nodes()
        node = nodes["generate"].LLMGenerate
        model = {"base_url": "http://localhost", "model": "model"}

        async def direct(*args, **kwargs):
            entry = args[8]
            messages = [{"role": "system", "content": args[1]}] + list(entry["messages"])
            messages.append({"role": "user", "content": args[2]})
            continuation.observe("http://localhost/v1/chat/completions", "secret-key",
                                 {"model": "model", "messages": messages, "temperature": args[4].get("temperature")},
                                 123)
            entry["messages"].extend([messages[-1], {"role": "assistant", "content": "answer"}])
            return ("answer", "", "", "stats")

        with patch.object(nodes["chat"], "run", side_effect=direct):
            first = await node.execute(model, system_prompt="system", prompt="first")
            second = await node.execute(model, system_prompt="system", prompt="next", session=first[2],
                                        model_config={"temperature": 0.7})
            self.assertIn("unverified (structural_prefix_matches_eviction_unknown)", second[3])
            branch = await node.execute(model, system_prompt="different", prompt="next", session=first[2])
            self.assertIn("invalidated (structural_prefix_changed)", branch[3])
            live = json.loads(first[2])["entry"]["live_continuation"]
            self.assertTrue(continuation.valid(live))
            self.assertNotIn("secret-key", json.dumps(live))
            self.assertNotIn("first", json.dumps(live))
            self.assertLess(len(json.dumps(live)), 512)
            with self.assertRaisesRegex(ValueError, "atomic fail-on-miss"):
                await node.execute(model, cache_policy="require")

    def test_configuration_epoch_and_multirequest_are_conservative(self):
        first = continuation.Scope(None, "prefer")
        payload = {"model": "m", "messages": [{"role": "user", "content": "x"}],
                   "tools": [{"name": "a"}]}
        first.observe("url", "key", payload, 1)
        live = first.finish({"role": "assistant", "content": "y"}, direct=True)
        next_payload = dict(payload, messages=payload["messages"] + [
            {"role": "assistant", "content": "y"}, {"role": "user", "content": "z"}])
        for change, reason in ((dict(next_payload, tools=[{"name": "b"}]), "request_configuration_changed"),
                               (next_payload, "discovery_epoch_changed_or_unknown")):
            scope = continuation.Scope(live, "prefer")
            scope.observe("url", "key", change, 2 if change is next_payload else 1)
            self.assertEqual(scope.reason, reason)
        first.observe("url", "key", payload, 1)
        self.assertIsNone(first.finish({"role": "assistant", "content": "y"}, direct=True))
        self.assertIsNone(continuation.Scope(live, "disabled").finish({}, direct=True))

    def test_actual_wire_prefix_matrix_and_bounded_scope(self):
        message = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:one"}}]}
        payload = {"model": "m", "messages": [message], "tools": [{"name": "t"}],
                   "response_format": {"type": "json_object"}, "reasoning_effort": "low"}
        first = continuation.Scope(None, "prefer")
        first.observe("url", "key", payload, 7)
        assistant = {"role": "assistant", "content": "ok", "reasoning_content": "thought",
                     "tool_calls": [{"id": "call-one"}]}
        live = first.finish(assistant, direct=True)
        base = dict(payload, messages=[message, assistant, {"role": "user", "content": "next"}])
        changes = [
            (dict(base, model="other"), "request_configuration_changed"),
            (dict(base, tools=[{"name": "other"}]), "request_configuration_changed"),
            (dict(base, response_format={"type": "text"}), "request_configuration_changed"),
            (dict(base, reasoning_effort="high"), "request_configuration_changed"),
            (dict(base, messages=[dict(message, content=[{"type": "image_url", "image_url": {"url": "data:two"}}]),
                                  assistant]), "structural_prefix_changed"),
            (dict(base, messages=[message, dict(assistant, tool_calls=[{"id": "different"}])]),
             "structural_prefix_changed"),
        ]
        for changed, reason in changes:
            scope = continuation.Scope(live, "prefer")
            scope.observe("url", "key", changed, 7)
            self.assertEqual((scope.status, scope.reason), ("invalidated", reason))
            scope.observe("url", "key", base, 7)
            self.assertEqual((scope.status, scope.reason), ("invalidated", reason))
        for url, key, mode in (("other", "key", "direct"), ("url", "other", "direct"),
                               ("url", "key", "agent")):
            scope = continuation.Scope(live, "prefer", mode)
            scope.observe(url, key, base, 7)
            self.assertEqual(scope.status, "invalidated")
        scope = continuation.Scope(live, "prefer")
        scope.observe("url", "key", dict(base, temperature=.5, seed=42, max_tokens=3), 7)
        self.assertEqual(scope.status, "unverified")
        self.assertNotIn(message, scope.__dict__.values())
        for _ in range(20):
            scope.observe("url", "key", base, 7)
        self.assertEqual(scope.request_count, 2)
        self.assertIsNone(scope.boundary)
        unknown = continuation.Scope(None, "prefer")
        unknown.observe("url", "key", payload, None)
        unknown_live = unknown.finish(assistant, direct=True)
        again = continuation.Scope(unknown_live, "prefer")
        again.observe("url", "key", base, None)
        self.assertEqual((again.status, again.reason), ("unavailable", "discovery_epoch_unknown"))

    async def test_failure_and_agent_do_not_export_unsafe_boundary(self):
        nodes = load_nodes()
        node = nodes["generate"].LLMGenerate
        model = {"base_url": "http://localhost", "model": "m"}
        async def agent(*args, **kwargs):
            entry = args[8]
            continuation.observe("url", "key", {"model": "m", "messages": [
                {"role": "user", "content": args[1]}]}, 1)
            entry["messages"].extend([{"role": "user", "content": args[1]},
                                      {"role": "assistant", "content": "ok"}])
            return ("ok", "", "", "stats")
        with patch.object(nodes["agent"], "run", side_effect=agent):
            output = await node.execute(model, prompt="test", agent_config={})
            self.assertNotIn("live_continuation", json.loads(output[2])["entry"])
            self.assertIn("agent_boundary_unverified", output[3])
        async def failed(*args, **kwargs):
            continuation.observe("url", "key", {"messages": [{"role": "user", "content": "secret"}]}, 1)
            raise RuntimeError("interrupted")
        with patch.object(nodes["chat"], "run", side_effect=failed):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                await node.execute(model)
        self.assertIsNone(continuation._current.get())
        async def compacted(*args, **kwargs):
            entry = args[8]
            continuation.observe("url", "key", {"messages": [{"role": "user", "content": "summary"}]}, 1)
            continuation.observe("url", "key", {"messages": [{"role": "user", "content": "test"}]}, 1)
            entry["messages"].extend([{"role": "user", "content": "test"},
                                      {"role": "assistant", "content": "ok"}])
            return ("ok", "", "", "stats")
        with patch.object(nodes["chat"], "run", side_effect=compacted):
            output = await node.execute(model)
            self.assertNotIn("live_continuation", json.loads(output[2])["entry"])
            self.assertIn("multiple_request_boundary", output[3])

    def test_session_rejects_malformed_live_fields(self):
        entry = session_transport.empty()
        entry["live_continuation"] = {"secret": "no"}
        encoded = session_transport.pack(entry, {"persistent": False, "turns": [], "omitted": False})
        with self.assertRaisesRegex(ValueError, "Invalid session envelope"):
            session_transport.unpack(encoded)

    async def test_real_generate_stream_unload_and_persistent_exclusion(self):
        nodes = load_nodes()
        calls = []
        cache_tokens = {"value": 4}
        async def respond(request):
            calls.append(await request.json())
            body = ('data: {"choices":[{"delta":{"content":"answer"}}]}\n\n'
                    'data: {"choices":[],"usage":{"prompt_tokens":10,'
                    '"prompt_tokens_details":{"cached_tokens":%d},"completion_tokens":1}}\n\n'
                    % cache_tokens["value"] +
                    'data: [DONE]\n\n')
            return web.Response(text=body, content_type="text/event-stream")
        app = web.Application()
        app.router.add_post("/v1/chat/completions", respond)
        async with TestServer(app) as server:
            base = str(server.make_url("/v1"))
            key = client._instance_key(base, "key")
            client._native_instances[key] = {"generation": 100, "expires": time.monotonic() + 300}
            model = {"base_url": base, "model": "m"}
            try:
                with tempfile.TemporaryDirectory() as directory, \
                     patch.object(memory, "session_directory", return_value=Path(directory)), \
                     patch.object(client, "count_chat", new=AsyncMock(return_value=None)), \
                     patch.object(client, "resolve_key", return_value="key"), \
                     patch.object(client, "ensure_vllm_awake", new=AsyncMock()), \
                     patch.object(client.lifecycle, "unload_command", new=AsyncMock(return_value="ok")):
                    first = await nodes["generate"].LLMGenerate.execute(
                        model, system_prompt="rules", prompt="first", memory=True)
                    async def send(*args):
                        pass
                    reporter = execution_events.Reporter(
                        SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send), "sid", "p", "n")
                    token = execution_events._current.set(reporter)
                    try:
                        second = await nodes["generate"].LLMGenerate.execute(
                            model, system_prompt="rules", prompt="second", session=first[2], memory=True,
                            model_config={"temperature": .3})
                        self.assertIn("partial (provider_reported_current_request_cache_tokens)", second[3])
                        self.assertEqual((reporter.data["cache_status"], reporter.data["cached_input_tokens"],
                                          reporter.data["new_input_tokens"]), ("partial", 4, 6))
                    finally:
                        execution_events._current.reset(token)
                    disk = json.loads(next(Path(directory).rglob("*.json")).read_text(encoding="utf-8"))
                    self.assertNotIn("live_continuation", disk)
                    self.assertEqual(calls[1]["messages"][:2], calls[0]["messages"])
                    for cached, expected in ((0, "miss"), (10, "reused")):
                        cache_tokens["value"] = cached
                        branch = await nodes["generate"].LLMGenerate.execute(
                            model, system_prompt="rules", prompt="branch", session=first[2])
                        self.assertIn(expected + " (provider_reported_current_request_cache_tokens)", branch[3])
                    cache_tokens["value"] = 4
                    await client.unload_command(None, base, "key", "strata", "release_all", "m")
                    self.assertNotIn(key, client._native_instances)
                    client._native_instances[key] = {"generation": 101, "expires": time.monotonic() + 300}
                    token = execution_events._current.set(reporter)
                    try:
                        third = await nodes["generate"].LLMGenerate.execute(
                            model, system_prompt="rules", prompt="third", session=second[2])
                        self.assertEqual((reporter.data["cache_status"], reporter.data["cache_reason"],
                                          reporter.data["cached_input_tokens"], reporter.data["new_input_tokens"]),
                                         ("invalidated", "discovery_epoch_changed_or_unknown", 4, 6))
                    finally:
                        execution_events._current.reset(token)
                    self.assertIn("invalidated (discovery_epoch_changed_or_unknown)", third[3])
                    self.assertIn("Cache Read: 4", third[3])
            finally:
                client._native_instances.pop(key, None)

    async def test_reported_cache_accounting_is_not_inferred(self):
        async def send(*args):
            pass
        reporter = execution_events.Reporter(
            SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send), "sid", "p", "n")
        token = execution_events._current.set(reporter)
        try:
            run = stats.RunStats()
            request = run.start({"messages": []})
            reporter.request_start(estimate=100)
            run.chunk(request, {"usage": {"prompt_tokens": 100}})
            self.assertIsNone(reporter.data["cached_input_tokens"])
            self.assertIsNone(reporter.data["new_input_tokens"])
            self.assertIsNone(reporter.data["cache_hit_percent"])
            run.chunk(request, {"usage": {"prompt_tokens_details": {"cached_tokens": 30}}})
            self.assertEqual((reporter.data["cached_input_tokens"], reporter.data["new_input_tokens"],
                              reporter.data["cache_hit_percent"]), (30, 70, 30))
            run.chunk(request, {"usage": {"prompt_tokens_details": {"cache_write_tokens": 25}}})
            self.assertEqual(reporter.data["new_input_tokens"], 70,
                             "Cache writes are evaluated input, not already cached reads.")
            run.chunk(request, {"usage": {"prompt_tokens_details": {"cached_tokens": 200}}})
            self.assertIsNone(reporter.data["cached_input_tokens"])
            self.assertIsNone(reporter.data["new_input_tokens"])
            self.assertIsNone(reporter.data["cache_hit_percent"])
            run.chunk(request, {"usage": {"prompt_tokens_details": {"cached_tokens": 30}}})
            reporter.cache_status("invalidated", "structural_prefix_changed")
            self.assertEqual(reporter.data["cache_status"], "invalidated")
            run.chunk(request, {"timings": {"prompt_ms": 42.5},
                                "choices": [{"delta": {"content": "x"}}]})
            run.finish(request)
            self.assertEqual(reporter.data["prompt_processing_ms"], 42.5)
            self.assertGreaterEqual(reporter.data["time_to_first_token_ms"], 0)
            self.assertEqual(reporter.data["measured_input_tokens"], 100)
            self.assertEqual(reporter.data["cache_status"], "invalidated")
            self.assertEqual(reporter.data["cached_input_tokens"], 30)
            reporter.request_start(estimate=50)
            self.assertIsNone(reporter.data["cached_input_tokens"])
            self.assertIsNone(reporter.data["prompt_processing_ms"])
            self.assertIsNone(reporter.data["measured_input_tokens"])
            reporter.cache_timing(float("nan"), -1)
            self.assertIsNone(reporter.data["prompt_processing_ms"])
            self.assertIsNone(reporter.data["time_to_first_token_ms"])
        finally:
            execution_events._current.reset(token)

    async def test_real_repair_discards_request_only_boundary(self):
        nodes = load_nodes()
        calls = []
        async def respond(request):
            calls.append(await request.json())
            content = "not-json" if len(calls) == 1 else '{"ok":true}'
            chunk = json.dumps({"choices": [{"delta": {"content": content}}]})
            return web.Response(text="data: " + chunk + "\n\ndata: [DONE]\n\n",
                                content_type="text/event-stream")
        app = web.Application()
        app.router.add_post("/v1/chat/completions", respond)
        async with TestServer(app) as server:
            with patch.object(client, "count_chat", new=AsyncMock(return_value=None)), \
                 patch.object(client, "resolve_key", return_value=""), \
                 patch.object(client, "ensure_vllm_awake", new=AsyncMock()):
                model = {"base_url": str(server.make_url("/v1")), "model": "m"}
                output = await nodes["generate"].LLMGenerate.execute(
                    model, prompt="make JSON", output_format="json", json_enforcement="local", json_retries=1)
                self.assertEqual(len(calls), 2)
                self.assertIn("multiple_request_boundary", output[3])
                self.assertNotIn("live_continuation", json.loads(output[2])["entry"])
                self.assertEqual(json.loads(output[2])["entry"]["messages"][-1]["content"], '{"ok":true}')
