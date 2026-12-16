"""Generate acceptance at the actual outbound HTTP boundary (fixture, not KV proof)."""
import json
import time
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from core import continuation, execution_events
from providers import client
from tests.test_timeouts import load_nodes


class AutomaticSessionContinuityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.node = load_nodes()["generate"].LLMGenerate
        self.calls = []
        self.statuses = []
        original_call = execution_events.call
        def capture(method, *args, **kwargs):
            if method == "cache_status":
                self.statuses.append(args)
            return original_call(method, *args, **kwargs)
        call_patcher = patch.object(execution_events, "call", side_effect=capture)
        call_patcher.start()
        self.addCleanup(call_patcher.stop)
        self.cached = 90
        async def respond(request):
            self.calls.append(await request.json())
            chunk = {"choices": [{"delta": {"content": "answer"}}],
                     "usage": {"prompt_tokens": 100, "completion_tokens": 1,
                               "prompt_tokens_details": {"cached_tokens": self.cached}}}
            return web.Response(text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n",
                                content_type="text/event-stream")
        app = web.Application()
        app.router.add_post("/v1/chat/completions", respond)
        self.server = TestServer(app)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        self.model = {"base_url": str(self.server.make_url("/v1")), "model": "fixture"}
        for name, replacement in (
                ("count_chat", AsyncMock(return_value=None)),
                ("resolve_key", lambda _: "fixture-secret"),
                ("ensure_vllm_awake", AsyncMock())):
            patcher = patch.object(client, name, new=replacement)
            patcher.start()
            self.addCleanup(patcher.stop)
        key = client._instance_key(self.model["base_url"], "fixture-secret")
        client._native_instances[key] = {"generation": 1, "expires": time.monotonic() + 300}
        self.addCleanup(client._native_instances.pop, key, None)

    def entry(self, output):
        return json.loads(output[2])["entry"]

    async def test_monitoring_preferences_do_not_change_inherited_provider_prefix(self):
        first = await self.node.execute(self.model, system_prompt="Stable inherited instructions", prompt="root")
        expected_payload = expected_entry = None
        for live, logs in ((True, True), (True, False), (False, True), (False, False)):
            before = len(self.calls)
            output = await self.node.execute(self.model, session=first[2], prompt="same downstream turn",
                                             live_stats=live, debug=load_nodes()["debug_config"].LLMDebugConfig.execute(console_logs=logs)[0])
            entry = self.entry(output)
            if expected_payload is None:
                expected_payload, expected_entry = self.calls[-1], entry
            self.assertEqual(self.calls[-1], expected_payload)
            self.assertEqual(entry["messages"], expected_entry["messages"])
            self.assertEqual(entry["instructions"], expected_entry["instructions"])
            self.assertEqual(entry["live_continuation"], expected_entry["live_continuation"])
            self.assertEqual(len(self.calls), before + 1)
            self.assertNotIn("Cache continuity:", output[3])
            self.assertTrue(continuation.valid(entry["live_continuation"]))
            self.assertEqual(self.statuses[-1], ("partial", "provider_reported_current_request_cache_tokens"))
            self.assertIn("Cache Read: 90", output[3])

    async def test_empty_identical_replacement_socket_precedence_and_chain(self):
        independent = await self.node.execute(self.model, prompt="independent")
        self.assertEqual(self.entry(independent)["instructions"]["custom"], "")
        self.assertFalse(any(m["role"] == "system" for m in self.calls[-1]["messages"]))
        session = None
        prompts = [
            {"system_prompt": "Role A"},
            {"system_prompt": ""},
            {"system_prompt": "Role A"},
            {"system_prompt": "Role B"},
            {"system_prompt": "discarded local draft", "system_prompt_input": ""},
            {"system_prompt": "discarded local draft", "system_prompt_input": "Role C"},
            {"system_prompt": ""},
        ]
        expected = ["Role A", "Role A", "Role A", "Role B", "Role B", "Role C", "Role C"]
        for index, (options, custom) in enumerate(zip(prompts, expected)):
            with self.subTest(turn=index):
                output = await self.node.execute(self.model, prompt=f"turn {index}", session=session, **options)
                entry = self.entry(output)
                self.assertEqual(entry["instructions"]["custom"], custom)
                self.assertEqual(entry["instructions"]["effective"], custom)
                systems = [m for m in self.calls[-1]["messages"] if m["role"] == "system"]
                self.assertEqual(systems, [{"role": "system", "content": custom}])
                self.assertEqual(len(entry["messages"]), 2 * (index + 1))
                self.assertNotIn("Cache continuity:", output[3])
                self.assertTrue(continuation.valid(entry["live_continuation"]))
                if index in (3, 5):
                    self.assertEqual(self.statuses[-1], ("invalidated", "custom_system_prompt_changed"))
                elif index:
                    self.assertEqual(self.statuses[-1], ("partial", "provider_reported_current_request_cache_tokens"))
                session = output[2]
        self.assertEqual(len(self.calls), 8)  # exactly one inference per turn

    async def test_retired_policy_rejected_and_model_change_continues_once(self):
        self.assertNotIn("cache_policy", [field.name for field in self.node.define_schema().inputs])
        for policy in ("prefer", "require", "disabled"):
            with self.assertRaises(TypeError):
                await self.node.execute(self.model, cache_policy=policy)
            first = await self.node.execute(self.model, system_prompt="rules")
            self.assertTrue(continuation.valid(self.entry(first)["live_continuation"]))
            before = len(self.calls)
            output = await self.node.execute(dict(self.model, model="other"), session=first[2])
            self.assertEqual(len(self.calls) - before, 1)
            self.assertEqual(self.calls[-1]["model"], "other")
            self.assertEqual(self.entry(output)["instructions"]["custom"], "rules")
            self.assertNotIn("Cache continuity:", output[3])
            self.assertTrue(continuation.valid(self.entry(output)["live_continuation"]))
            self.assertEqual(self.statuses[-1], ("invalidated", "model_identity_changed"))

    async def test_current_modes_do_not_inherit_upstream_configuration(self):
        cfg = {"assets_tool": False, "web_tool": False, "inspect_workflow_tool": False,
               "tool_mode": "native", "max_iterations": 2}
        for first_agent, second_agent in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(modes=(first_agent, second_agent)):
                first = await self.node.execute(
                    self.model, system_prompt="custom role", agent_config=cfg if first_agent else None)
                output = await self.node.execute(self.model, session=first[2],
                                                 agent_config=cfg if second_agent else None)
                self.assertEqual(self.entry(output)["instructions"]["custom"], "custom role")
                self.assertEqual(self.calls[-1]["messages"][0]["content"], "custom role")
                self.assertNotIn("tools", self.calls[-1])
                self.assertEqual(len(self.entry(output)["messages"]), 4)
                self.assertEqual("live_continuation" in self.entry(output), not second_agent)
                self.assertNotIn("capable agent", json.dumps(self.entry(output)["instructions"]))

    async def test_missing_epoch_unknown_metrics_and_cache_miss_never_retry(self):
        first = await self.node.execute(self.model, system_prompt="rules")
        key = client._instance_key(self.model["base_url"], "fixture-secret")
        client._native_instances.pop(key)
        self.cached = 0
        before = len(self.calls)
        unknown = await self.node.execute(self.model, session=first[2])
        self.assertNotIn("Cache continuity:", unknown[3])
        self.assertTrue(continuation.valid(self.entry(unknown)["live_continuation"]))
        self.assertEqual(self.statuses[-1], ("unavailable", "discovery_epoch_unknown"))
        self.assertEqual(len(self.calls), before + 1)
        client._native_instances[key] = {"generation": 1, "expires": time.monotonic() + 300}
        missed = await self.node.execute(self.model, session=first[2])
        self.assertNotIn("Cache continuity:", missed[3])
        self.assertIn("Cache Read: 0", missed[3])
        self.assertEqual(self.statuses[-1], ("miss", "provider_reported_current_request_cache_tokens"))
        self.assertEqual(len(self.calls), before + 2)


if __name__ == "__main__":
    unittest.main()
