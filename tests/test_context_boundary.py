"""Final native-count enforcement and runtime-capacity integration."""
import copy
import json
import unittest
from unittest.mock import AsyncMock, patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from providers import client, context
from tests.test_timeouts import load_nodes
from tests.test_agent import delta_response, sse_body, tool_call_chunks
from providers.stats import RunStats


class AuthoritativeBudgetTests(unittest.TestCase):
    def test_limits_reservations_and_buffer(self):
        native = {"status": "ok", "authoritative": True, "equivalent": True, "tokens": 900}
        for output in (-1, None, 0, 100):
            context.validate_request([], None, {"max_context": 1000, "max_tokens": output},
                                     {"enabled": True, "buffer": "30%"}, native_count=native)
        for target, physical in ((1000, 2000), (2000, 1000), (-1, 1000)):
            with self.subTest(target=target, physical=physical):
                with self.assertRaises(context.ContextBudgetError):
                    context.validate_request([], None, {"max_context": target, "max_tokens": 101},
                                             native_count=native, provider_capacity=physical)
        context.validate_request([], None, {"max_context": -1}, native_count=native)

    def test_estimates_historical_and_unverified_counts_never_reject(self):
        for native in (None, {"tokens": 100000}, {"status": "ok", "tokens": 100000,
                      "equivalent": False, "authoritative": False},
                      {"status": "ok", "tokens": True, "equivalent": True, "authoritative": True}):
            context.validate_request([{"role": "user", "content": "x" * 10000}], None,
                                     {"max_context": 1}, estimator=lambda *_: 100000,
                                     native_count=native)


class BoundaryIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        client._native_instances.clear()
        client._native_results.clear()
        self.generations = []
        self.counts = []
        self.capacity = 1000
        self.tokens = lambda body: 1100 if "OLD" in json.dumps(body) and "ACTIVE" in json.dumps(body) else 100
        self.count_status = 200
        self.compatibility = False
        self.agent_tools = False
        self.usage = None
        app = web.Application()

        async def models(request):
            return web.json_response({"data": [{"id": "m"}]})

        async def props(request):
            return web.json_response({"slot_n_ctx": self.capacity, "total_n_ctx": self.capacity})

        async def count(request):
            body = await request.json()
            self.counts.append(copy.deepcopy(body))
            return web.json_response({"input_tokens": self.tokens(body)}, status=self.count_status)

        async def generate(request):
            body = await request.json()
            self.generations.append(body)
            if self.compatibility and "reasoning_effort" in body:
                return web.Response(status=400, text="unsupported reasoning_effort")
            if self.agent_tools and len(self.generations) == 1:
                return delta_response(tool_call_chunks("list_local_models", "{}", "call1"))
            if self.usage is not None:
                return web.Response(text=sse_body([{"choices": [{"delta": {"content": "done"}}]},
                                                  {"usage": self.usage}]))
            return delta_response([{"content": "short summary" if "Summarize the earlier" in json.dumps(body)
                                    else "done"}])

        app.router.add_get("/v1/models", models)
        app.router.add_get("/props", props)
        app.router.add_post("/v1/chat/completions/input_tokens", count)
        app.router.add_post("/v1/chat/completions", generate)
        self.server = TestServer(app)
        await self.server.start_server()
        self.base = str(self.server.make_url("")).rstrip("/")
        self.session = aiohttp.ClientSession()
        await client.probe(self.session, self.base, "")

    async def asyncTearDown(self):
        await self.session.close()
        await self.server.close()
        client._native_instances.clear()
        client._native_results.clear()

    async def chat(self, entry=None, management=None, sampling=None, files=None, image=None):
        module = load_nodes()["chat"]
        with patch.object(client, "resolve_key", return_value=""), \
             patch.object(module.images, "encode_batch", return_value=(
                 [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}], [])):
            return await module.LLMChat._execute(
                {"base_url": self.base, "model": "m"}, "SYSTEM", "ACTIVE", image,
                sampling or {"max_context": -1}, "enabled", "medium", -1, entry, management, files=files)

    def history(self):
        return {"messages": [{"role": "user", "content": "OLD " * 40},
                             {"role": "assistant", "content": "old answer"}], "runs": []}

    async def test_discovered_capacity_activates_proactive_compaction_and_preserves_files_images(self):
        entry = self.history()
        sampling = {"max_context": -1, "max_output_tokens": 100}
        original = dict(sampling)
        module = load_nodes()["chat"]
        with patch.object(module.documents, "extract_documents", return_value=[("file", [("", "FILE" * 100)])]):
            await self.chat(entry, {"enabled": True}, sampling, {"file_path": "x"}, [object()])
        self.assertEqual(sampling, original)
        self.assertEqual(len(self.generations), 2)
        summary, final = self.generations
        for marker in ("ACTIVE", "FILE", "data:image"):
            self.assertNotIn(marker, json.dumps(summary))
            self.assertIn(marker, json.dumps(final))
        self.assertIn("FILE" * 100, json.dumps(final))
        self.assertEqual(final["max_tokens"], 100)
        self.assertIsNotNone(entry["context_checkpoint"])

    async def test_explicit_target_controls_planning_and_physical_limit_still_applies(self):
        client._native_instances[client._instance_key(self.base, "")]["context"] = 3000
        self.tokens = lambda body: 900 if "OLD" in json.dumps(body) and "ACTIVE" in json.dumps(body) else 100
        await self.chat(self.history(), {"enabled": True}, {"max_context": 1000})
        self.assertEqual(len(self.generations), 2)
        self.generations.clear()
        await self.chat(self.history(), {"enabled": True}, {"max_context": 2000})
        self.assertEqual(len(self.generations), 1)
        client._native_instances[client._instance_key(self.base, "")]["context"] = 1000
        self.tokens = lambda _: 1100
        client._native_results.clear()
        with self.assertRaises(context.ContextBudgetError):
            await self.chat(sampling={"max_context": 2000})
        self.assertEqual(len(self.generations), 1)

    async def test_hard_overflow_disabled_and_no_eligible_history(self):
        for management, entry in ((None, self.history()), ({"enabled": False}, self.history()),
                                  ({"enabled": True}, {"messages": [], "runs": []})):
            self.tokens = lambda _: 1100
            with self.subTest(management=management):
                before = copy.deepcopy(entry)
                with self.assertRaises(context.ContextBudgetError):
                    await self.chat(entry, management)
                self.assertEqual(entry, before)
        self.assertEqual(self.generations, [])

    async def test_buffer_not_a_hard_limit_and_unknown_output_not_invented(self):
        self.tokens = lambda _: 950
        await self.chat(management={"enabled": True, "buffer": "30%"})
        self.assertNotIn("max_tokens", self.generations[-1])
        with self.assertRaises(context.ContextBudgetError):
            await self.chat(sampling={"max_output_tokens": 51})
        await self.chat(sampling={"max_output_tokens": 50})
        self.assertEqual(len(self.generations), 2)

    async def test_unknown_capacity_and_native_failure_allow_estimates(self):
        instance = client._native_instances[client._instance_key(self.base, "")]
        instance["context"] = None
        await self.chat(self.history(), {"enabled": True})
        self.assertEqual(len(self.generations), 1)
        self.count_status = 500
        self.tokens = lambda _: 100000
        client._native_results.clear()
        await self.chat(self.history(), sampling={"max_context": 1})
        self.assertEqual(len(self.generations), 2)

    async def test_discovery_before_compactor_when_image_count_is_unavailable(self):
        client._native_instances.clear()
        async def probe(session, base, key):
            client._native_instances[client._instance_key(base, key)] = {
                "profile": "strata", "context": 1000, "context_model": "m", "generation": 1,
                "expires": float("inf")}
        seen = []
        original = context.Compactor
        def compactor(config, sampling, *args):
            seen.append(sampling["max_context"])
            return original(config, sampling, *args)
        import sys
        from types import SimpleNamespace
        with patch.dict(sys.modules, {"config": SimpleNamespace(cached_entry=lambda _: {"profile": "strata"},
                                                                 cached_models=lambda _: [])}), \
             patch.object(client, "probe", side_effect=probe), patch.object(context, "Compactor", side_effect=compactor):
            await self.chat(management={"enabled": True}, image=[object()])
        self.assertEqual(seen, [1000])
        self.assertEqual(self.counts, [])
        self.assertIn("data:image", json.dumps(self.generations[-1]))

    async def test_compatibility_final_body_is_recounted_and_validated(self):
        self.compatibility = True
        self.tokens = lambda body: 100 if "reasoning_effort" in body else 1100
        payload = {"model": "m", "messages": [{"role": "user", "content": "ACTIVE"}],
                   "reasoning_effort": "medium"}
        with self.assertRaises(context.ContextBudgetError):
            await client.chat_stream(self.session, self.base, "", payload, lambda _: None)
        self.assertEqual(len(self.generations), 1)
        self.assertNotIn("reasoning_effort", self.counts[-1])

    async def test_native_failure_retains_actual_usage_and_next_measured_baseline(self):
        self.count_status = 500
        self.usage = {"prompt_tokens": 123, "completion_tokens": 8, "cached_tokens": 23}
        messages = [{"role": "user", "content": "ACTIVE"}]
        stats = RunStats(model_key="m")
        await client.chat_stream(self.session, self.base, "", {"model": "m", "messages": messages},
                                 lambda _: None, stats=stats)
        for value in ("Input:      100", "Total:      131", "Cache Rate: 18.7%"):
            self.assertIn(value, stats.render())
        self.assertIsNone(stats.requests[0]["native_count"])
        self.assertEqual(stats.last_anchor()["tokens"], 123)
        next_request = stats.start({"messages": messages + [{"role": "assistant", "content": "done"}]})
        self.assertEqual(next_request["estimate"].provenance, "provider-measured prefix + estimated suffix")

    async def test_agent_authoritative_recovery_does_not_repeat_side_effects(self):
        self.agent_tools = True
        self.tokens = lambda body: (1100 if "OLD" in json.dumps(body) and "TOOL_RESULT_MARKER" in json.dumps(body)
                                    else 100)
        module = load_nodes()["agent"]
        count_chat = client.count_chat
        async def final_count(session, base, key, payload):
            # Simulate native planning unavailability: only the actual final
            # stream representation has authoritative current-request evidence.
            return await count_chat(session, base, key, payload) if payload.get("stream") else None
        with patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "count_chat", side_effect=final_count), \
             patch.object(module.ToolRegistry, "dispatch", new_callable=AsyncMock,
                          return_value="TOOL_RESULT_MARKER") as dispatch:
            await module.LLMAgent._execute(
                {"base_url": self.base, "model": "m"}, "ACTIVE",
                {"tool_registration": "static", "assets_tool": True, "web_tool": False,
                 "tool_mode": "native"}, {"max_context": -1}, "medium", -1, None, "auto",
                self.history(), None, {"enabled": True})
        dispatch.assert_awaited_once()
        self.assertEqual(len(self.generations), 3)
        final = self.generations[-1]
        self.assertIn("TOOL_RESULT_MARKER", json.dumps(final))
        self.assertIn("call1", json.dumps(final))
        self.assertIn("ACTIVE", json.dumps(final))
