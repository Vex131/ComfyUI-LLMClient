import unittest
import sys
from types import SimpleNamespace
from unittest.mock import patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from providers import client

from core import context


class NativeCountTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        client._native_instances.clear()
        client._native_results.clear()
        self.requests = []
        self.status = 200
        self.result = {"input_tokens": 42}
        self.models_result = {"data": [{"id": "m"}]}
        self.props_result = {"slot_n_ctx": 1024, "total_n_ctx": 4096}
        app = web.Application()
        async def models(request):
            return web.json_response(self.models_result)
        async def props(request):
            return web.json_response(self.props_result)
        app.router.add_get("/v1/models", models)
        app.router.add_get("/props", props)
        async def count(request):
            self.requests.append((await request.json(), request.headers.get("Authorization")))
            return web.json_response(self.result, status=self.status)
        app.router.add_post("/v1/chat/completions/input_tokens", count)
        async def generate(request):
            body = await request.json()
            if "reasoning_effort" in body:
                return web.Response(status=400, text="unsupported reasoning_effort")
            return web.Response(status=200)
        app.router.add_post("/v1/chat/completions", generate)
        async def tokenize(request):
            self.requests.append((await request.json(), request.headers.get("Authorization")))
            return web.json_response({"count": 19, "max_model_len": 2048})
        app.router.add_post("/tokenize", tokenize)
        self.server = TestServer(app)
        await self.server.start_server()
        self.base = str(self.server.make_url("")).rstrip("/")
        self.session = aiohttp.ClientSession()
        self.payload = {"model": "m", "messages": [{"role": "user", "content": "hello"}]}

    async def asyncTearDown(self):
        await self.session.close()
        await self.server.close()
        client._native_instances.clear()
        client._native_results.clear()

    async def test_verified_cache_auth_and_request_changes(self):
        self.assertIsNone(await client.count_chat(self.session, self.base, "key", self.payload))
        await client.probe(self.session, self.base, "key")
        first = await client.count_chat(self.session, self.base, "key", self.payload)
        self.assertEqual((first["tokens"], first["capacity"]), (42, 1024))
        await client.count_chat(self.session, self.base, "key", dict(self.payload, stream=True))
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.requests[0][1], "Bearer key")
        await client.count_chat(self.session, self.base, "key", dict(self.payload, tools=[{"type": "function"}]))
        self.assertEqual(len(self.requests), 2)
        self.assertIsNone(await client.count_chat(self.session, self.base, "other", self.payload))
        image = dict(self.payload, messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}])
        self.assertEqual((await client.count_chat(self.session, self.base, "key", image))["tokens"], 42)
        self.assertEqual(len(self.requests), 3)

    async def test_llama_multimodal_tools_and_schema_are_counted_as_sent(self):
        await client.probe(self.session, self.base, "key")
        payload = {
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "inspect"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            ]}],
            "tools": [{"type": "function", "function": {"name": "inspect", "parameters": {"type": "object"}}}],
            "tool_choice": "auto",
            "response_format": {"type": "json_schema", "json_schema": {"name": "result", "schema": {"type": "object"}}},
            "max_tokens": 25,
        }
        result = await client.count_chat(self.session, self.base, "key", payload)
        self.assertFalse(result["authoritative"])
        self.assertFalse(result["equivalent"])
        self.assertEqual(self.requests[-1][0], payload)
        self.assertFalse(client.accounting.may_count_multimodal(self.base, "key"))
        client._native_instances[client._instance_key(self.base, "key")]["multimodal_count_verified"] = True
        self.assertTrue(client.accounting.may_count_multimodal(self.base, "key"))
        verified = await client.count_chat(self.session, self.base, "key", payload)
        self.assertTrue(verified["authoritative"])
        self.assertTrue(verified["equivalent"])

    async def test_modern_llama_props_enable_count_with_per_slot_context(self):
        self.props_result = {"default_generation_settings": {"n_ctx": 2048, "params": {}},
                             "total_slots": 4, "model_alias": "m", "chat_template": "template",
                             "build_info": "build-test"}
        result = await client.probe(self.session, self.base, "")
        self.assertEqual((result["profile"], result["context"]), ("llamacpp", 2048))
        self.assertEqual((await client.count_chat(self.session, self.base, "", self.payload))["tokens"], 42)
        self.assertEqual(client.reliable_context(self.base, "", "m"), 2048)

    async def test_vllm_model_card_identifies_without_sleep_endpoint(self):
        self.props_result = {}
        self.models_result = {"data": [{"id": "m", "object": "model",
                                        "owned_by": "vllm", "max_model_len": 4096}]}
        result = await client.probe(self.session, self.base, "")
        self.assertEqual(result["profile"], "vllm")
        self.assertEqual(client.reliable_context(self.base, "", "m"), 4096)
        result = await client.count_chat(self.session, self.base, "", dict(self.payload, reasoning_effort="medium"))
        self.assertEqual(result["tokens"], 19)
        self.assertFalse(result["equivalent"])

    async def test_malformed_models_are_safe_and_do_not_abort_generation(self):
        from core.stats import RunStats
        self.models_result = {"data": [None, "bad", {"id": []},
                                      {"id": "m", "capabilities": "bad"}]}
        result = await client.probe(self.session, self.base, "")
        self.assertEqual([model["id"] for model in result["models"]], ["m"])
        client._native_instances.clear()
        self.models_result = {"data": {"id": "m"}}
        with patch.dict(sys.modules, {"config": SimpleNamespace(cached_entry=lambda _: {"profile": "llamacpp"},
                                                                 cached_models=lambda _: [])}):
            stats = RunStats()
            await client.chat_stream(self.session, self.base, "", self.payload, lambda _: None, stats=stats)
        self.assertIsNone(stats.requests[0]["native_count"])
        self.assertEqual(self.requests, [])
        result = await client.probe(self.session, self.base, "")
        self.assertFalse(result["ok"])
        self.assertEqual(result["profile"], "generic")

    async def test_unsupported_and_transient_and_invalid(self):
        await client.probe(self.session, self.base, "")
        self.status = 500
        self.assertIsNone(await client.count_chat(self.session, self.base, "", self.payload))
        self.assertIsNone(await client.count_chat(self.session, self.base, "", self.payload))
        self.assertEqual(len(self.requests), 1)
        client._native_instances[client._instance_key(self.base, "")]["cooldowns"].clear()
        self.status = 200
        self.result = {"input_tokens": True}
        self.assertIsNone(await client.count_chat(self.session, self.base, "", self.payload))
        client._native_instances[client._instance_key(self.base, "")]["cooldowns"].clear()
        self.result = {"input_tokens": 7}
        self.assertEqual((await client.count_chat(self.session, self.base, "", self.payload))["tokens"], 7)
        client._native_results.clear()
        self.status = 404
        self.assertIsNone(await client.count_chat(self.session, self.base, "", self.payload))
        self.assertIsNone(await client.count_chat(self.session, self.base, "", self.payload))
        self.assertIsNone(await client.count_chat(self.session, self.base, "", dict(self.payload, model="other")))
        self.assertEqual(len(self.requests), 5)

    async def test_text_blocks_are_counted_and_redirects_not_followed(self):
        await client.probe(self.session, self.base, "")
        payload = dict(self.payload, messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
        self.assertEqual((await client.count_chat(self.session, self.base, "", payload))["tokens"], 42)
        self.status = 302
        self.assertIsNone(await client.count_chat(self.session, self.base, "", dict(payload, model="other")))

    async def test_timeout_falls_back(self):
        await client.probe(self.session, self.base, "")
        with patch.object(client, "_headers", side_effect=TimeoutError):
            self.assertIsNone(await client.count_chat(self.session, self.base, "", self.payload))

    async def test_auth_failure_is_sanitized_and_temporary(self):
        await client.probe(self.session, self.base, "secret-key")
        self.status = 401
        with self.assertLogs("providers.client", level="DEBUG") as captured:
            self.assertIsNone(await client.count_chat(self.session, self.base, "secret-key", self.payload))
        self.assertIn("HTTP 401", captured.output[0])
        self.assertNotIn("secret-key", captured.output[0])
        self.assertNotIn("hello", captured.output[0])
        self.assertIsNone(await client.count_chat(self.session, self.base, "secret-key", self.payload))
        self.assertEqual(len(self.requests), 1)

    async def test_compatibility_retry_recounts_actual_body(self):
        await client.probe(self.session, self.base, "")
        counts = []
        payload = dict(self.payload, reasoning_effort="medium")
        async with client.stream_post(self.session, self.base + "/v1/chat/completions", "",
                                      payload, on_count=counts.append) as response:
            self.assertEqual(response.status, 200)
        self.assertEqual(len(counts), 2)
        self.assertIn("reasoning_effort", self.requests[0][0])
        self.assertNotIn("reasoning_effort", self.requests[1][0])

    async def test_vllm_structured_count_and_unsafe_fallback(self):
        await client.probe(self.session, self.base, "")
        instance = client._native_instances[client._instance_key(self.base, "")]
        instance["profile"] = "vllm"
        count = await client.count_chat(self.session, self.base, "", self.payload)
        self.assertEqual((count["tokens"], count["capacity"]), (19, 2048))
        self.assertEqual(client.reliable_context(self.base, "", "m"), 2048)
        self.assertIsNone(client.reliable_context(self.base, "", "other"))
        self.assertTrue(self.requests[0][0]["add_generation_prompt"])
        self.assertFalse(self.requests[0][0]["add_special_tokens"])
        approximate = await client.count_chat(
            self.session, self.base, "", dict(self.payload, reasoning_effort="medium"))
        self.assertFalse(approximate["equivalent"])
        self.assertFalse(approximate["authoritative"])
        self.assertEqual(self.requests[1][0]["chat_template_kwargs"],
                         {"reasoning_effort": "medium", "enable_thinking": True})
        self.assertIsNone(await client.count_chat(
            self.session, self.base, "", dict(self.payload, unknown_template_option=True)))
        self.assertEqual(len(self.requests), 2)

    async def test_strata_capacity_survives_media_fallback_and_is_scoped(self):
        await client.probe(self.session, self.base, "key")
        instance = client._native_instances[client._instance_key(self.base, "key")]
        instance.update(profile="strata", context=204000, context_model="m")
        media = dict(self.payload, reasoning_effort="medium", messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}])
        self.assertIsNone(await client.count_chat(self.session, self.base, "key", media))
        self.assertEqual(client.reliable_context(self.base, "key", "m"), 204000)
        self.assertIsNone(client.reliable_context(self.base, "wrong", "m"))
        self.assertIsNone(client.reliable_context(self.base, "key", "other"))
        instance["expires"] = 0
        self.assertIsNone(client.reliable_context(self.base, "key", "m"))

    async def test_chat_records_capacity_when_native_count_unavailable(self):
        from core.stats import RunStats
        await client.probe(self.session, self.base, "key")
        instance = client._native_instances[client._instance_key(self.base, "key")]
        instance.update(profile="strata", context=204000, context_model="m")
        payload = dict(self.payload, messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}])
        stats = RunStats()
        await client.chat_stream(self.session, self.base, "key", payload, lambda _: None, stats=stats)
        self.assertIsNone(stats.requests[0]["native_count"])
        self.assertEqual(stats.requests[0]["provider_capacity"], 204000)


class NativeCompactorTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_precedence_and_transformed_view(self):
        compactor = context.Compactor({"buffer": "1", "keep_recent_tokens": 0},
                                      {"max_context": 100, "max_output_tokens": 0})
        messages = [{"role": "system", "content": "s"},
                    {"role": "user", "content": "x" * 1000},
                    {"role": "assistant", "content": "answer"},
                    {"role": "user", "content": "last"}]
        seen = []
        compactor.request_transform = lambda view, tools: view + [{"role": "system", "content": "attached"}]
        async def count(view, tools):
            seen.append(view)
            return {"tokens": 2, "authoritative": True}
        async def summarize(*args):
            self.fail("native count should avoid unnecessary compaction")
        compactor.count_request = count
        self.assertEqual(await compactor.prepare(messages, summarize), messages)
        self.assertEqual(seen[0][-1]["content"], "attached")


class StrataTranslationTests(unittest.TestCase):
    def test_text_tools_and_tool_history(self):
        payload = {"model": "m", "reasoning_effort": "medium",
                   "messages": [{"role": "system", "content": "system"},
                                {"role": "user", "content": "hello"},
                                {"role": "assistant", "content": None, "reasoning_content": "thinking",
                                 "tool_calls": [{"id": "a", "type": "function",
                                                 "function": {"name": "f", "arguments": '{"x":1}'}}]},
                                {"role": "tool", "tool_call_id": "a", "content": "result"}],
                   "tools": [{"type": "function", "function": {"name": "f", "description": "d",
                                                                    "parameters": {"type": "object"}}}],
                   "tool_choice": "auto"}
        result = client._strata_count_body(payload)
        self.assertEqual(result["system"], "system")
        self.assertEqual(result["tools"][0]["input_schema"], {"type": "object"})
        self.assertEqual(result["messages"][1]["content"][-1]["input"], {"x": 1})
        self.assertEqual(result["messages"][2]["content"][0]["tool_use_id"], "a")
        self.assertEqual(result["output_config"], {"effort": "medium"})
        self.assertEqual(client._strata_count_body(dict(payload, reasoning_effort="none"))["thinking"],
                         {"type": "disabled"})
        self.assertNotIn("tools", client._strata_count_body(dict(payload, tool_choice="none")))

    def test_unrepresentable_falls_back(self):
        payload = {"model": "m", "reasoning_effort": "medium",
                   "messages": [{"role": "user", "content": "hello"}]}
        for changed in (dict(payload, reasoning_effort=None), dict(payload, response_format={"type": "json_object"}),
                        dict(payload, chat_template_kwargs={"enable_thinking": False}),
                        dict(payload, messages=[{"role": "user", "content": [{"type": "image_url"}]}]),
                        dict(payload, tool_choice={"type": "function"}),
                        dict(payload, tools=[{"type": "function", "function": {"name": "f"}}])):
            self.assertIsNone(client._strata_count_body(changed))
