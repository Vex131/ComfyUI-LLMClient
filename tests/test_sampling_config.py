import json
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from core import continuation, diagnostics
from providers import accounting, client
from providers.adapters.strata import _strata_count_body
from tests.test_timeouts import load_nodes


NEW_VALUES = {"min_p": 0.05, "repetition_penalty": 1.0,
              "frequency_penalty": 0.0, "presence_penalty": 0.0}
SAMPLING_VALUES = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, **NEW_VALUES}


class SamplingConfigTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.nodes = load_nodes()
        self.config = self.nodes["config"].LLMModelConfig

    def test_schema_order_defaults_ranges_and_tooltips(self):
        fields = self.config.define_schema().inputs
        expected = ["temperature", "temperature_use_provider_default",
                    "top_p", "top_p_use_provider_default", "top_k", "top_k_use_provider_default"]
        for name in NEW_VALUES:
            expected.extend([name + "_use_provider_default", name])
        expected.extend(["max_output_tokens", "timeout_seconds", "image_config", "video_config", "audio_config"])
        self.assertEqual([f.name for f in fields], expected)
        by_name = {f.name: f for f in fields}
        for name in SAMPLING_VALUES:
            toggle = by_name[name + "_use_provider_default"]
            self.assertIs(toggle.default, True)
            self.assertTrue(toggle.optional)
            self.assertIn("turn off to send", toggle.tooltip)
            self.assertIn("Default sends no value", by_name[name].tooltip)
            if name in NEW_VALUES:
                self.assertEqual(by_name[name].default, NEW_VALUES[name])
                self.assertTrue(by_name[name].optional)
        for name in ("frequency_penalty", "presence_penalty"):
            self.assertEqual((by_name[name].min, by_name[name].max), (-2.0, 2.0))
            self.assertIn("including -1", by_name[name].tooltip)

    def test_default_requests_match_legacy_and_inactive_values_are_ignored(self):
        expected = {"temperature": -1, "top_p": -1, "top_k": -1, **NEW_VALUES,
                    "max_output_tokens": -1, "timeout_seconds": 300,
                    "sampling_defaults": list(SAMPLING_VALUES)}
        self.assertEqual(self.config.execute()[0], expected)
        ignored = self.config.execute(**{name: -1 for name in NEW_VALUES})[0]
        self.assertEqual(client.build_chat_payload("m", [], ignored), {"model": "m", "messages": []})
        self.assertEqual(client.build_chat_payload("m", [], expected), {"model": "m", "messages": []})
        self.assertEqual(self.config.execute(.7, .9, 40, 128, 900)[0],
                          dict(expected, temperature=.7, top_p=.9, top_k=40,
                              max_output_tokens=128, timeout_seconds=900,
                              sampling_defaults=list(NEW_VALUES)))

    def test_independent_overrides_preserve_neutral_and_negative_values(self):
        for name, values in {
                "temperature": (0, .7, 4), "top_p": (0, .9, 1), "top_k": (-1, 0, 40, 1000),
                "min_p": (0, .05, 1), "repetition_penalty": (.01, 1, 10),
                "frequency_penalty": (-2, -1, 0, 2), "presence_penalty": (-2, -1, 0, 2)}.items():
            for value in values:
                with self.subTest(name=name, value=value):
                    config = self.config.execute(**{name: value, name + "_use_provider_default": False})[0]
                    sampling, _ = self.nodes["preparation"].settings(config, None)
                    payload = client.build_chat_payload("m", [], sampling)
                    self.assertEqual(payload, {"model": "m", "messages": [], name: value})
                    self.assertEqual(diagnostics.request_metadata(payload)["sampling"], {name: value})
                    self.assertNotIn(name, config["sampling_defaults"])
                    self.assertEqual(set(config["sampling_defaults"]), set(SAMPLING_VALUES) - {name})

    def test_invalid_overrides_fail_without_sending_sentinels(self):
        invalid = {
            "temperature": (-1, 4.01), "top_p": (-1, 1.01), "top_k": (-2, .5, 1001),
            "min_p": (-1, 1.01), "repetition_penalty": (-1, 0, 10.01),
            "frequency_penalty": (-2.01, 2.01), "presence_penalty": (-2.01, 2.01),
        }
        for name in SAMPLING_VALUES:
            for value in (*invalid[name], None, True, "0", float("nan"), float("inf"), 10**1000):
                with self.subTest(name=name, value=str(value)):
                    with self.assertRaisesRegex(ValueError, name):
                        client.build_chat_payload("m", [], {name: value, "sampling_defaults": []})
            with self.assertRaisesRegex(ValueError, "boolean"):
                self.config.execute(**{name + "_use_provider_default": "false"})

    def test_explicit_state_is_distinct_from_legacy_sentinels(self):
        legacy = {"temperature": -1, "top_p": -1, "top_k": -1}
        self.assertEqual(client.build_chat_payload("m", [], legacy), {"model": "m", "messages": []})
        explicit = dict(legacy, sampling_defaults=["temperature", "top_p"])
        self.assertEqual(client.build_chat_payload("m", [], explicit),
                         {"model": "m", "messages": [], "top_k": -1})
        for name in ("temperature", "top_p"):
            with self.subTest(legacy_field=name):
                config = self.config.execute(**{name: -.5})[0]
                self.assertIn(name, config["sampling_defaults"])
                self.assertEqual(client.build_chat_payload("m", [], config),
                                 {"model": "m", "messages": []})
                explicit_config = self.config.execute(**{
                    name: -.5, name + "_use_provider_default": False})[0]
                with self.assertRaisesRegex(ValueError, name):
                    client.build_chat_payload("m", [], explicit_config)
        for invalid in (None, "top_k", ["unknown"], ["top_k", "top_k"], [False], [{}]):
            with self.subTest(defaults=invalid), self.assertRaisesRegex(ValueError, "sampling_defaults"):
                client.build_chat_payload("m", [], {"sampling_defaults": invalid})

    def test_sampling_does_not_change_structural_continuity_or_count_compatibility(self):
        prep = self.nodes["preparation"]
        before = prep.signature("m", {}, {}, None, "", "text", "", "auto", 0)
        values = dict(SAMPLING_VALUES, top_k=-1, frequency_penalty=-1, presence_penalty=-1)
        self.assertEqual(before, prep.signature("m", values, {}, None, "", "text", "", "auto", 0))
        self.assertEqual(before, prep.signature("m", dict(values, sampling_defaults=list(values)),
                                                {}, None, "", "text", "", "auto", 0))
        payload = {"model": "m", "messages": [{"role": "user", "content": "hello"}]}
        scope = continuation.Scope(None)
        scope.observe("url", "", payload, 1)
        boundary = scope.finish({"role": "assistant", "content": "ok"}, direct=True)
        changed = dict(payload, messages=payload["messages"] + [{"role": "assistant", "content": "ok"}],
                       **values)
        resumed = continuation.Scope(boundary)
        resumed.observe("url", "", changed, 1)
        self.assertEqual(resumed.status, "unverified")
        self.assertTrue(accounting.visual_preprocessing_compatible(changed))
        count_body = dict(payload, reasoning_effort="none")
        self.assertEqual(_strata_count_body(count_body), _strata_count_body(dict(count_body, **values)))

    async def test_generate_direct_and_agent_send_overrides_over_http_and_defaults_omit(self):
        calls = []

        async def respond(request):
            calls.append(await request.json())
            chunk = json.dumps({"choices": [{"delta": {"content": "ok"}}]})
            return web.Response(text="data: " + chunk + "\n\ndata: [DONE]\n\n",
                                content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", respond)
        explicit = dict(SAMPLING_VALUES, top_k=-1, frequency_penalty=-1, presence_penalty=-1)
        config = self.config.execute(**explicit, **{
            name + "_use_provider_default": False for name in explicit})[0]
        async with TestServer(app) as server:
            with patch.object(client, "count_chat", new=AsyncMock(return_value=None)), \
                 patch.object(client, "resolve_key", return_value=""), \
                 patch.object(client, "ensure_vllm_awake", new=AsyncMock()):
                model = {"base_url": str(server.make_url("/v1")), "model": "m"}
                for agent_config in (None, {}):
                    for settings, expected in ((config, explicit), (self.config.execute()[0], {})):
                        output = await self.nodes["generate"].LLMGenerate.execute(
                            model, prompt="hello", model_config=settings, agent_config=agent_config)
                        self.assertEqual(output[0], "ok")
                        self.assertEqual({k: v for k, v in calls[-1].items() if k in SAMPLING_VALUES}, expected)
                        self.assertFalse(any(k.endswith("_use_provider_default") for k in calls[-1]))
                        self.assertNotIn("sampling_defaults", calls[-1])
        self.assertEqual(len(calls), 4)


if __name__ == "__main__":
    unittest.main()
