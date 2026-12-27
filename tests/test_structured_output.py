import asyncio
import copy
from contextlib import asynccontextmanager
import importlib.util
import json
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp

from services.structured_output import StructuredOutput, strict_json, settings, final_json_text
from providers import client
from core.agent import engine
from core import context, stats
from tests.test_timeouts import load_nodes
from services import images


class StructuredOutputTests(unittest.TestCase):
    def test_unified_settings_and_native_capabilities(self):
        self.assertIsNone(settings("text", "invalid schema", "native", 0))
        self.assertIsNone(settings("text", object(), "invalid", 99))
        self.assertTrue(settings("json", "", "auto", 1))
        with self.assertRaises(ValueError):
            settings("json_schema", "", "auto", 1)
        output = settings("json", "", "auto", 1)
        self.assertEqual(client.json_response_format(output), {"type": "json_object"})
        for base, model, expected in (
            ("https://api.openai.com/v1", "gpt-4o", True),
            ("https://api.openai.com/v1", "unknown", False),
            ("https://other.example/v1", "gpt-4o", False),
        ):
            self.assertEqual(client.use_native_json(output, "auto", base, model), expected)
        self.assertTrue(client.use_native_json(output, "native", "https://other.example", "m"))
        self.assertFalse(client.use_native_json(output, "local", "https://api.openai.com", "gpt-4o"))
        incompatible = StructuredOutput('{"type":"string"}')
        self.assertFalse(client.use_native_json(incompatible, "auto", "https://api.openai.com", "gpt-4o"))
        with self.assertRaisesRegex(ValueError, "incompatible"):
            client.use_native_json(incompatible, "native", "https://api.openai.com", "gpt-4o")

    def test_schema_free_final_envelope_preserves_string_values_and_lexemes(self):
        for value in ("true", "123", "null", "{}", "[]", '"quoted"', "a\nb"):
            text = '{"final":' + json.dumps(value) + '}'
            with self.subTest(value=value):
                self.assertEqual(final_json_text(text, StructuredOutput()), json.dumps(value))
        schema = StructuredOutput('{"type":"object"}')
        self.assertEqual(final_json_text('{"final":"{\\"x\\":1}"}', schema), '{"x":1}')
        self.assertEqual(final_json_text('{"final":"true"}', StructuredOutput('{"type":"string"}')), '"true"')

    def test_schema_free_validation_uses_strict_parser(self):
        output = StructuredOutput(" \n ")
        for value in ('{}', '[]', '"value"', '12', '0.3', 'true', 'null'):
            with self.subTest(value=value):
                output.validate(value)
        for value in ('{"x":1,"x":2}', 'NaN', '1e999', 'prefix {}', '"\\ud800"'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                output.validate(value)
        self.assertEqual(output.guidance(), "Return only a single valid JSON value.")

    def test_validation_and_native_format(self):
        output = StructuredOutput('{"type":"object","properties":{"x":{"type":"integer"}},'
                                  '"required":["x"],"additionalProperties":false}')
        self.assertTrue(client.native_schema_compatible(output))
        self.assertEqual(output.validate('{"x":1}'), {"x": 1})
        self.assertEqual(client.json_response_format(output)["json_schema"]["schema"], output.schema)
        with self.assertRaises(ValueError):
            output.validate('{"x":"1"}')

    def test_untrusted_json_and_schema_rejected(self):
        for text in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                strict_json(text)
        for schema in ('{"$ref":"https://example.com"}', '{"pattern":"(a+)+"}',
                       '{"properties":{"x":{"$ref":"#"}}}'):
            with self.subTest(schema=schema), self.assertRaises(ValueError):
                StructuredOutput(schema)

    def test_native_subset_is_conservative(self):
        self.assertFalse(client.native_schema_compatible(StructuredOutput('{"type":"object"}')))
        self.assertFalse(client.native_schema_compatible(StructuredOutput('{"type":"string"}')))

    def test_exact_decimal_constraints_and_comparisons(self):
        for step, good, bad in (
            ("0.1", ("0.3", "0.4", "-0.3", "3e-1", "0"), ("0.31", "0.30000000000000001")),
            ("0.01", ("0.07", "-0.29", "7e-2"), ("0.071", "-0.291")),
            ("0.05", ("0.15", "-0.35", "15e-2"), ("0.151", "0.049999999999999999")),
        ):
            validator = StructuredOutput('{"type":"number","multipleOf":' + step + '}')
            for token in good:
                with self.subTest(step=step, good=token):
                    validator.validate(token)
            for token in bad:
                with self.subTest(step=step, bad=token), self.assertRaises(ValueError):
                    validator.validate(token)
        for schema, good, bad in (
            ('{"minimum":0.3,"maximum":0.3}', "0.3", "0.30000000000000001"),
            ('{"minimum":0.3}', "0.3", "0.29999999999999999"),
            ('{"exclusiveMinimum":0.3}', "0.30000000000000001", "0.3"),
            ('{"exclusiveMaximum":0.3}', "0.29999999999999999", "0.3"),
            ('{"enum":[0.3]}', "3e-1", "0.30000000000000001"),
            ('{"const":{"x":[0.3]}}', '{"x":[3e-1]}', '{"x":[0.30000000000000001]}'),
            ('{"const":9007199254740993}', "9007199254740993.0", "9007199254740992.0"),
            ('{"type":"integer"}', "30.0", "30.00000000000000001"),
            ('{"const":1}', "1.0", "true"),
        ):
            with self.subTest(schema=schema):
                validator = StructuredOutput(schema)
                validator.validate(good)
                with self.assertRaises(ValueError):
                    validator.validate(bad)
        schema = StructuredOutput('{"multipleOf":0.01}')
        self.assertEqual(json.loads(schema.schema_text), schema.schema)
        self.assertEqual(json.loads(json.dumps(client.json_response_format(schema)))["json_schema"]["schema"],
                         schema.schema)

    def test_numeric_complexity_bounds(self):
        for token in ("1e999", "-1e999", "1e-9999999", "0e9999999", "9e308",
                      "1" * 310, "0." + "1" * 1025, "NaN", "Infinity",
                      "1e9999999999999999999999999999999999"):
            with self.subTest(token=token[:30]), self.assertRaises(ValueError):
                StructuredOutput('{"type":"number"}').validate(token)
        StructuredOutput('{"multipleOf":1e-308}').validate("3e-308")
        StructuredOutput('{"type":"number","maximum":1e308}').validate("1e308")
        StructuredOutput('{"type":"string","minLength":1.0}').validate('"a"')

    def test_lossy_native_schema_is_never_transmitted(self):
        schema = StructuredOutput('{"type":"object","properties":{"x":{"type":"number",'
                                  '"enum":[0.30000000000000001]}},"required":["x"],'
                                  '"additionalProperties":false}')
        schema.validate('{"x":0.30000000000000001}')
        self.assertIn("0.30000000000000001", schema.guidance())
        self.assertFalse(client.native_schema_compatible(schema))
        self.assertFalse(client.use_native_json(schema, "auto", "https://api.openai.com/v1", "gpt-4o"))
        for action in (lambda: client.json_response_format(schema),
                       lambda: client.use_native_json(schema, "native", "", "m")):
            with self.assertRaisesRegex(ValueError, "use local enforcement"):
                action()
        ordinary = StructuredOutput('{"type":"number","multipleOf":0.1}')
        self.assertTrue(ordinary.native_numbers_exact)

    def test_native_number_fidelity_check_preserves_valid_unicode_schema_limit(self):
        for description in ("界" * 6000, "x" * 32690):
            text = json.dumps({"type": "number", "description": description, "minimum": 1e0},
                              ensure_ascii=False, separators=(",", ":"))
            self.assertLess(len(text.encode("utf-8")), 32768)
            schema = StructuredOutput(text)
            self.assertTrue(schema.native_numbers_exact)
            schema.validate("1")

    def test_diagnostics_do_not_reveal_input(self):
        schema = StructuredOutput('{"type":"integer"}')
        with self.assertRaises(ValueError) as error:
            schema.validate('"private-value"')
        self.assertNotIn("private-value", str(error.exception))
        with self.assertRaises(ValueError) as error:
            strict_json('{"private-key":1,"private-key":2}')
        self.assertNotIn("private-key", str(error.exception))
        self.assertEqual(StructuredOutput('{"type":"object","title":"x"}').schema_text,
                         StructuredOutput('{"title":"x","type":"object"}').schema_text)

    def test_supported_constraint_matrix(self):
        cases = [
            ('{"type":"number","minimum":1,"maximum":3}', "1", "4"),
            ('{"type":"number","minimum":1,"maximum":3}', "3", "0"),
            ('{"type":"number","exclusiveMinimum":1,"exclusiveMaximum":3}', "2", "1"),
            ('{"type":"number","exclusiveMinimum":1,"exclusiveMaximum":3}', "2", "3"),
            ('{"type":"number","multipleOf":2}', "4", "3"),
            ('{"type":"string","minLength":2,"maxLength":3}', '"ab"', '"a"'),
            ('{"type":"string","minLength":2,"maxLength":3}', '"abc"', '"abcd"'),
            ('{"type":"array","minItems":1,"maxItems":2,"items":{"type":"integer"}}', '[1,2]', '[]'),
            ('{"type":"array","minItems":1,"maxItems":2}', '[1,2]', '[1,2,3]'),
            ('{"type":"object","minProperties":1,"maxProperties":2}', '{"a":1}', '{}'),
            ('{"type":"object","minProperties":1,"maxProperties":2}', '{"a":1}', '{"a":1,"b":2,"c":3}'),
            ('{"type":"object","properties":{"x":{"type":"object","properties":{"a":{"type":"array","items":{"type":"boolean"}}},"required":["a"],"additionalProperties":false}},"required":["x"],"additionalProperties":false}',
             '{"x":{"a":[true,false]}}', '{"x":{"a":[1]}}'),
            ('{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}', '{"x":1}', '{"x":1,"extra":2}'),
            ('{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}', '{"x":1}', '{}'),
            ('{"enum":[true,false,null]}', 'null', '1'),
            ('{"const":false}', 'false', 'true'),
            ('{"type":"integer"}', '30.0', 'true'),
            ('{"type":"null"}', 'null', 'false'),
            ('{"type":"boolean"}', 'true', '1'),
        ]
        for schema, good, bad in cases:
            with self.subTest(schema=schema):
                validator = StructuredOutput(schema)
                validator.validate(good)
                with self.assertRaises(ValueError):
                    validator.validate(bad)

    def test_limits_and_rejected_keywords(self):
        from services import structured_output as so
        for schema in ('{"$ref":"https://example.com/schema"}', '{"$ref":"#/$defs/a"}',
                       '{"allOf":[{"type":"string"}]}', '{"pattern":"x"}',
                       '{"properties":{"x":{"pattern":"x"}}}'):
            with self.subTest(schema=schema), self.assertRaises(ValueError):
                StructuredOutput(schema)
        with self.assertRaises(ValueError):
            StructuredOutput('{"title":"' + "a" * so.MAX_SCHEMA_BYTES + '"}')
        with self.assertRaises(ValueError):
            StructuredOutput(json.dumps({"enum": list(range(so.MAX_NODES))}))
        with self.assertRaises(ValueError):
            strict_json('[' * (so.MAX_DEPTH + 1) + '0' + ']' * (so.MAX_DEPTH + 1))
        with self.assertRaises(ValueError):
            strict_json('"' + 'x' * so.MAX_OUTPUT_BYTES + '"')
        for text in ('"\\ud800"', '{"\\ud800":1}', '{"ok":"\\udfff"}'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "invalid Unicode"):
                strict_json(text)
        with self.assertRaisesRegex(ValueError, "invalid Unicode"):
            StructuredOutput('{"title":"\\ud800"}')


class RequestSizeTests(unittest.IsolatedAsyncioTestCase):
    async def test_history_image_limit_count_unavailable_but_generation_strict(self):
        url = "https://example.com/v1"
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        messages = [{"role": "user", "content": [copy.deepcopy(image)]},
                    {"role": "assistant", "content": "previous"},
                    {"role": "user", "content": [{"type": "text", "text": "current"}, copy.deepcopy(image)]}]
        payload = {"model": "limited", "messages": messages}
        original = copy.deepcopy(payload)
        config = MagicMock()
        config.cached_models.side_effect = lambda base: (
            [{"id": "limited", "max_images": 1}] if base == url else [])
        session = MagicMock()
        with patch.dict(sys.modules, {"config": config}):
            self.assertIsNone(await client.count_chat(session, url, "", payload))
            session.get.assert_not_called()
            session.post.assert_not_called()
            with self.assertRaisesRegex(ValueError, "permits 1 images per request; received 2"):
                async with client.stream_post(session, url + "/chat/completions", "", payload):
                    self.fail("request should not be sent")
            session.post.assert_not_called()
            prepared = dict(payload, messages=messages[1:])
            self.assertTrue(client.validate_image_limit(url, prepared))
            unknown = dict(payload, model="unknown")
            self.assertTrue(client.validate_image_limit(url, unknown))
            response = MagicMock(status=200)
            posted = MagicMock()
            posted.__aenter__ = AsyncMock(return_value=response)
            posted.__aexit__ = AsyncMock(return_value=False)
            session.post.return_value = posted
            with patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None):
                async with client.stream_post(session, url + "/chat/completions", "", prepared):
                    pass
                self.assertEqual(session.post.call_args.kwargs["json"]["messages"], prepared["messages"])
                async with client.stream_post(session, url + "/chat/completions", "", unknown):
                    pass
                self.assertEqual(session.post.call_args.kwargs["json"]["messages"], original["messages"])
            self.assertEqual(payload, original)
            self.assertEqual(len(prepared["messages"][-1]["content"]), 2)

    async def test_serialized_payload_checked_before_network(self):
        with patch.object(client, "MAX_REQUEST_BYTES", 50):
            with self.assertRaisesRegex(ValueError, "maximum serialized request size"):
                async with client.stream_post(None, "http://localhost/v1/chat/completions", "",
                                              {"messages": [{"role": "user", "content": "x" * 50}]}):
                    self.fail("oversized request sent")

    async def test_count_rejects_before_probe_or_network(self):
        session = MagicMock()
        with patch.object(client, "MAX_REQUEST_BYTES", 40), \
             patch.object(client, "probe", new_callable=AsyncMock) as probe:
            with self.assertRaisesRegex(ValueError, "maximum serialized request size"):
                await client.count_chat(session, "http://localhost/v1", "",
                                        {"messages": [{"role": "user", "content": "x" * 50}]})
        probe.assert_not_awaited()
        session.post.assert_not_called()

    async def test_discovered_image_limit_survives_cache_and_rejects_batch(self):
        response = MagicMock()
        response.status = 200
        response.json = AsyncMock(return_value={"data": [
            {"id": "limited", "capabilities": {"multimodal": True, "max_images": 1}},
            {"id": "bool", "max_images": True},
            {"id": "negative", "max_images": -1},
            {"id": "huge", "max_images": 1000001},
            {"id": "fraction", "max_images": 2.5},
        ]})
        request = MagicMock()
        request.__aenter__ = AsyncMock(return_value=response)
        request.__aexit__ = AsyncMock(return_value=False)
        session = MagicMock()
        session.get.return_value = request
        with patch.object(client, "_get_json", new_callable=AsyncMock, return_value=None):
            result = await client.probe(session, "https://example.com/v1", "")
        self.assertEqual(result["models"][0]["max_images"], 1)
        self.assertTrue(all("max_images" not in model for model in result["models"][1:]))
        with tempfile.TemporaryDirectory() as directory:
            folder_paths = MagicMock()
            folder_paths.get_user_directory.return_value = directory
            with patch.dict(sys.modules, {"folder_paths": folder_paths}):
                spec = importlib.util.spec_from_file_location("structured_test_config", "config.py")
                config = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(config)
            config.update_cache("https://example.com/v1", result["profile"], result["models"])
            batch = MagicMock()
            batch.shape = (2, 1, 1, 3)
            with self.assertRaisesRegex(ValueError, "permits 1 images"):
                images.user_content("q", batch, None, "auto",
                                    config.cached_models("https://example.com/v1"), "limited")


class AgentSchemaTests(unittest.IsolatedAsyncioTestCase):
    async def test_unsupported_fallback_respects_iteration_budget(self):
        error = client.UnsupportedJSONError("unsupported")
        for tools in (False, True):
            for budget in (1, 2, 3):
                with self.subTest(tools=tools, budget=budget):
                    replies = ([('null', "", [])] if tools else []) + [error, ('null', "", [])]
                    with patch.object(engine, "chat_turn", side_effect=replies) as turn:
                        call = engine.run_loop(
                            None, "https://api.openai.com/v1", "", "gpt-4o",
                            [{"role": "user", "content": "q"}],
                            registered_tools=engine.tool_schemas(["visible"]) if tools else [],
                            structured_schema=StructuredOutput(), json_enforcement="auto",
                            json_retries=0, max_iterations=budget)
                        needed = 3 if tools else 2
                        if budget < needed:
                            with self.assertRaisesRegex(ValueError, "iteration budget"):
                                await call
                            self.assertEqual(turn.call_count, budget)
                        else:
                            result = await call
                            self.assertEqual(result["iterations"], needed)
                            self.assertEqual(turn.call_count, needed)
                            self.assertEqual(result["final"], "null")

    async def test_structured_context_recovery_counts_toward_iteration_budget(self):
        for budget in (1, 2):
            with self.subTest(budget=budget), patch.object(
                    engine, "chat_turn", side_effect=[client.ContextOverflowError("overflow"), ("null", "", [])]) as turn:
                async def recover(source, tools):
                    return [{"role": "user", "content": "shorter"}]
                call = engine.run_loop(
                    None, "", "", "m", [{"role": "user", "content": "long"}],
                    registered_tools=[], structured_schema=StructuredOutput(), json_enforcement="local",
                    recover_messages=recover, max_iterations=budget)
                if budget == 1:
                    with self.assertRaisesRegex(ValueError, "iteration budget"):
                        await call
                else:
                    result = await call
                    self.assertEqual(result["iterations"], 2)
                self.assertEqual(turn.call_count, budget)

    async def test_schema_free_local_and_native_finalization(self):
        for mode in ("native", "json", "auto"):
            for enforcement in ("local", "native"):
                for value in ("null", "false", "1.20000000000000001", '["x"]'):
                    with self.subTest(mode=mode, enforcement=enforcement, value=value):
                        calls = []
                        async def turn(session, base, key, payload, **kwargs):
                            calls.append(copy.deepcopy(payload))
                            text = value if mode != "json" or len(calls) > 1 else '{"final":' + value + '}'
                            return text, "", []
                        with patch.object(engine, "chat_turn", side_effect=turn):
                            result = await engine.run_loop(
                                None, "https://example.com", "", "m",
                                [{"role": "user", "content": "q"}],
                                registered_tools=engine.tool_schemas(["visible"]), tool_mode=mode,
                                structured_schema=StructuredOutput(), json_enforcement=enforcement,
                                json_retries=0, max_iterations=3)
                        self.assertEqual(result["final"], value)
                        self.assertEqual(len(calls), 2 if enforcement == "native" else 1)
                        if enforcement == "native":
                            self.assertEqual(calls[-1]["response_format"], {"type": "json_object"})
                            self.assertNotIn("tools", calls[-1])

    async def test_schema_free_repairs_and_strict_rejection(self):
        for invalid in ('{"x":1,"x":2}', "NaN", "prefix {}", '"\\ud800"'):
            with self.subTest(invalid=invalid), patch.object(
                    engine, "chat_turn", side_effect=[(invalid, "", []), ("null", "", [])]) as turn:
                result = await engine.run_loop(
                    None, "", "", "m", [{"role": "user", "content": "q"}], registered_tools=[],
                    structured_schema=StructuredOutput(), json_enforcement="local", json_retries=1)
                self.assertEqual(result["final"], "null")
                self.assertEqual(turn.call_count, 2)

    async def test_schema_free_native_finalization_budget(self):
        for retries in (0, 1, 2):
            with self.subTest(retries=retries), patch.object(
                    engine, "chat_turn", side_effect=[("null", "", [])] + [("bad", "", [])] * (retries + 1)) as turn:
                with self.assertRaisesRegex(ValueError, "validation failed"):
                    await engine.run_loop(
                        None, "", "", "m", [{"role": "user", "content": "q"}],
                        registered_tools=engine.tool_schemas(["visible"]), max_iterations=5,
                        structured_schema=StructuredOutput(), json_enforcement="native", json_retries=retries)
                self.assertEqual(turn.call_count, 2 + retries)

    def setUp(self):
        self.schema = StructuredOutput('{"type":"object","properties":{"x":{"type":"integer"}},'
                                       '"required":["x"],"additionalProperties":false}')

    async def test_nine_tool_combinations_keep_schema_out_of_tool_rounds(self):
        for registration in ("dynamic", "static", "discovery"):
            for mode in ("auto", "native", "json"):
                with self.subTest(registration=registration, mode=mode):
                    requests = []
                    async def turn(session, base, key, payload, **kwargs):
                        requests.append(payload)
                        if len(requests) == 1:
                            if mode == "json":
                                return '{"tool":"visible","args":{}}', "", []
                            return "", "", [{"id": "id", "name": "visible", "arguments": "{}"}]
                        if len(requests) == 2:
                            return ('{"final":"candidate"}' if mode == "json" else "candidate"), "", []
                        return '{"x":1}', "", []
                    async def dispatch(name, args, session):
                        return "ok"
                    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
                    with patch.object(engine, "chat_turn", side_effect=turn):
                        result = await engine.run_loop(
                            None, "https://example.com/v1", "", "m", messages,
                            registered_tools=engine.tool_schemas(["visible"]), dispatcher=dispatch,
                            tool_mode=mode, max_iterations=4, structured_schema=self.schema,
                            json_enforcement="native")
                    self.assertEqual(result["final"], '{"x":1}')
                    self.assertNotIn("response_format", requests[0])
                    self.assertNotIn("response_format", requests[1])
                    self.assertIn("response_format", requests[2])
                    self.assertNotIn("tools", requests[2])
                    self.assertTrue(any(m["role"] == "system" and "Return only JSON" in m["content"]
                                        for m in requests[2]["messages"]))
                    self.assertNotIn("Return only JSON", str(messages))
                    self.assertEqual(messages[-1]["content"], '{"x":1}')
                    self.assertNotIn("candidate", str(messages))
                    for request in requests[:2]:
                        system = request["messages"][0]["content"]
                        self.assertEqual(system.count(self.schema.schema_text), 1)
                        self.assertIn("only to your final answer", system)

    async def test_strict_final_documents_and_envelopes_across_protocols(self):
        invalid = (
            '{"x":1,"x":2}', '{"final":{"x":1,"x":2}}',
            '{"final":{"x":1},"final":{"x":2}}',
            '{"final":"{\\"x\\":1,\\"x\\":2}"}',
            '{"final":{"x":{"n":1,"n":2}}}',
            '```json\n{"final":{"x":1}}\n```',
            '{"final":broken} {"final":{"x":1}}',
            '{"final":{"x":NaN}}', '{"final":{"x":1e999}}',
            '{"final":{"x":1},"unused":"\\ud800"}',
            '{"final":{"x":1},"unused":"' + "a" * 1048576 + '"}',
        )
        for mode in ("native", "json", "auto", "fallback"):
            for text in invalid:
                with self.subTest(mode=mode, text=text[:60]):
                    responses = ([RuntimeError("tool calling unsupported")] if mode == "fallback" else [])
                    responses.append((text, "", []))
                    with patch.object(engine, "chat_turn", side_effect=responses) as turn:
                        with self.assertRaisesRegex(ValueError, "validation failed"):
                            await engine.run_loop(
                                None, "", "", "m", [{"role": "user", "content": "q"}],
                                registered_tools=engine.tool_schemas(["visible"]),
                                tool_mode="auto" if mode == "fallback" else mode, max_iterations=4,
                                structured_schema=self.schema, json_enforcement="local", json_retries=0)
                    self.assertEqual(turn.call_count, len(responses))
        for text, expected in (
            ('{"x":1}', '{"x":1}'),
            ('{"final":{"x":1}}', '{"x":1}'),
            ('{"thought":"done","final": {"x": 1}}', '{"x": 1}'),
            ('{"final":"{\\"x\\":1}"}', '{"x":1}'),
        ):
            with self.subTest(valid=text), patch.object(engine, "chat_turn", return_value=(text, "", [])) as turn:
                result = await engine.run_loop(None, "", "", "m", [{"role": "user", "content": "q"}],
                    registered_tools=engine.tool_schemas(["visible"]), tool_mode="json", max_iterations=2,
                    structured_schema=self.schema, json_enforcement="local", json_retries=0)
                self.assertEqual(result["final"], expected)
                self.assertEqual(turn.call_count, 1)

    async def test_invalid_envelope_repair_is_bounded_and_preserves_numeric_text(self):
        schema = StructuredOutput('{"type":"object","properties":{"x":{"const":0.3}},"required":["x"]}')
        responses = [('{"final":{"x":1,"x":2}}', "", []), ('{"x":3e-1}', "", [])]
        with patch.object(engine, "chat_turn", side_effect=responses) as turn:
            result = await engine.run_loop(None, "", "", "m", [{"role": "user", "content": "q"}],
                registered_tools=engine.tool_schemas(["visible"]), tool_mode="json", max_iterations=3,
                structured_schema=schema, json_enforcement="local", json_retries=1)
        self.assertEqual(result["final"], '{"x":3e-1}')
        self.assertEqual(turn.call_count, 2)
        with patch.object(engine, "chat_turn", return_value=('{"final":{"x":3e-1}}', "", [])):
            result = await engine.run_loop(None, "", "", "m", [{"role": "user", "content": "q"}],
                registered_tools=engine.tool_schemas(["visible"]), tool_mode="json", max_iterations=2,
                structured_schema=schema, json_enforcement="local", json_retries=0)
        self.assertEqual(result["final"], '{"x":3e-1}')

    async def test_schema_string_and_null_final_envelopes(self):
        for schema_text, envelope, expected in (
            ('{"type":"string"}', '{"final":"hello"}', '"hello"'),
            ('{"type":"string"}', '{"final":"\\"hello\\""}', '"hello"'),
            ('{"type":"string"}', '{"final":""}', '""'),
            ('{"type":"null"}', '{"final":null}', 'null'),
            ('{"type":"array","items":{"type":"number"}}', '{"final":[3e-1]}', '[3e-1]'),
        ):
            with self.subTest(envelope=envelope), \
                 patch.object(engine, "chat_turn", return_value=(envelope, "", [])) as turn:
                result = await engine.run_loop(None, "", "", "m", [{"role": "user", "content": "q"}],
                    registered_tools=engine.tool_schemas(["visible"]), tool_mode="json", max_iterations=2,
                    structured_schema=StructuredOutput(schema_text), json_enforcement="local", json_retries=0)
                self.assertEqual(result["final"], expected)
                self.assertEqual(turn.call_count, 1)
    async def test_local_repair_budget_and_no_tools(self):
        requests = []
        async def turn(session, base, key, payload, **kwargs):
            requests.append(payload)
            return ("bad" if len(requests) == 1 else '{"x":2}'), "", []
        with patch.object(engine, "chat_turn", side_effect=turn):
            result = await engine.run_loop(None, "", "", "m",
                [{"role": "user", "content": "q"}], registered_tools=[],
                max_iterations=2, structured_schema=self.schema, json_enforcement="local")
        self.assertEqual(result["iterations"], 2)
        self.assertEqual(result["final"], '{"x":2}')
        self.assertNotIn("tools", requests[1])
        self.assertTrue(any(m["role"] == "system" and "Return only JSON" in m["content"]
                            for m in requests[0]["messages"]))
        self.assertTrue(any(m["role"] == "system" and "Return only JSON" in m["content"]
                            for m in requests[1]["messages"]))
        self.assertNotIn("Return only JSON", str(result["messages"]))
        self.assertNotIn("bad", str(result["messages"]))
        with patch.object(engine, "chat_turn", return_value=("bad", "", [])):
            with self.assertRaisesRegex(ValueError, "budget"):
                await engine.run_loop(None, "", "", "m", [{"role": "user", "content": "q"}],
                    registered_tools=[], max_iterations=1, structured_schema=self.schema,
                    json_enforcement="local")

    async def test_valid_preliminary_answer_follows_selected_enforcement(self):
        for protocol in ("native", "json", "fallback"):
            for enforcement, base, native in (
                ("native", "https://example.com/v1", True),
                ("local", "https://api.openai.com/v1", False),
                ("auto", "https://example.com/v1", False),
                ("auto", "https://api.openai.com/v1", True),
            ):
                with self.subTest(protocol=protocol, enforcement=enforcement, native=native):
                    captured = []
                    async def turn(session, base, key, payload, **kwargs):
                        captured.append(copy.deepcopy(payload))
                        if protocol == "fallback" and len(captured) == 1:
                            raise RuntimeError("tool calling unsupported")
                        text = ('{"x":1}' if protocol == "native" or "response_format" in payload
                                else '{"final":{"x":1}}')
                        return text, "", []
                    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
                    with patch.object(engine, "chat_turn", side_effect=turn):
                        result = await engine.run_loop(
                            None, base, "", "gpt-4o", messages,
                            registered_tools=engine.tool_schemas(["visible"]),
                            tool_mode="auto" if protocol == "fallback" else protocol,
                            structured_schema=self.schema, json_enforcement=enforcement,
                            json_retries=0, max_iterations=3)
                    expected = 1 + int(protocol == "fallback") + int(native)
                    self.assertEqual(len(captured), expected)
                    self.assertEqual(result["iterations"], expected)
                    self.assertEqual(result["final"], '{"x":1}')
                    self.assertNotIn("response_format", captured[0])
                    self.assertEqual("response_format" in captured[-1], native)
                    if native:
                        self.assertNotIn("tools", captured[-1])
                        self.assertNotIn("Available tool schemas:", str(captured[-1]))
                        self.assertEqual(captured[-1]["messages"][0]["content"].count(
                            self.schema.schema_text), 1)
                    self.assertEqual(messages, [
                        {"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                        {"role": "assistant", "content": '{"x":1}'}])

    async def test_native_without_tools_does_not_regenerate_valid_output(self):
        with patch.object(engine, "chat_turn", return_value=('{"x":1}', "", [])) as turn:
            result = await engine.run_loop(
                None, "", "", "m", [{"role": "user", "content": "q"}], registered_tools=[],
                structured_schema=self.schema, json_enforcement="native", json_retries=0)
        self.assertEqual(result["iterations"], 1)
        self.assertEqual(turn.call_count, 1)
        self.assertIn("response_format", turn.call_args.args[3])

    async def test_native_finalization_and_optional_repairs_have_separate_budgets(self):
        for retries in (0, 1, 2):
            for preliminary in ('{"x":1}', "bad"):
                with self.subTest(retries=retries, preliminary=preliminary):
                    captured = []
                    async def turn(session, base, key, payload, **kwargs):
                        captured.append(copy.deepcopy(payload))
                        return (preliminary if len(captured) == 1 else "invalid JSON"), "", []
                    with patch.object(engine, "chat_turn", side_effect=turn):
                        with self.assertRaisesRegex(ValueError, "validation failed"):
                            await engine.run_loop(
                                None, "", "", "m", [{"role": "user", "content": "q"}],
                                registered_tools=engine.tool_schemas(["visible"]), max_iterations=5,
                                structured_schema=self.schema, json_enforcement="native",
                                json_retries=retries)
                    self.assertEqual(len(captured), 2 + retries)
                    for payload in captured[1:]:
                        self.assertIn("response_format", payload)
                        self.assertNotIn("tools", payload)
        with patch.object(engine, "chat_turn", side_effect=[
            ('{"x":1}', "", []), ("bad", "", []), ('{"x": 2}', "", [])]):
            result = await engine.run_loop(
                None, "", "", "m", [{"role": "user", "content": "q"}],
                registered_tools=engine.tool_schemas(["visible"]), max_iterations=3,
                structured_schema=self.schema, json_enforcement="native", json_retries=1)
        self.assertEqual(result["iterations"], 3)
        self.assertEqual(result["final"], '{"x": 2}')
        self.assertEqual(result["messages"][-1], {"role": "assistant", "content": '{"x": 2}'})
        self.assertNotIn("Correct the previous response", str(result["messages"]))

    async def test_native_finalization_requires_remaining_iteration_budget(self):
        with patch.object(engine, "chat_turn", return_value=('{"x":1}', "", [])) as turn:
            with self.assertRaisesRegex(ValueError, "iteration budget"):
                await engine.run_loop(
                    None, "", "", "m", [{"role": "user", "content": "q"}],
                    registered_tools=engine.tool_schemas(["visible"]), max_iterations=1,
                    structured_schema=self.schema, json_enforcement="native", json_retries=0)
        self.assertEqual(turn.call_count, 1)

    async def test_native_finalization_fallback_is_only_for_explicit_auto_rejection(self):
        for enforcement in ("auto", "native"):
            for error in (
                client.UnsupportedJSONError("unsupported schema"),
                RuntimeError("authentication failed"), RuntimeError("transport failed"),
                RuntimeError("rate limit"), RuntimeError("server error"),
                client.ContextOverflowError("context overflow"), TimeoutError("timeout"),
                asyncio.CancelledError(),
            ):
                fallback = enforcement == "auto" and isinstance(error, client.UnsupportedJSONError)
                captured = []
                async def turn(session, base, key, payload, **kwargs):
                    captured.append(copy.deepcopy(payload))
                    if len(captured) == 2:
                        raise error
                    return '{"x":1}', "", []
                with self.subTest(enforcement=enforcement, error=type(error).__name__), \
                     patch.object(engine, "chat_turn", side_effect=turn):
                    invocation = engine.run_loop(
                        None, "https://api.openai.com/v1", "", "gpt-4o",
                        [{"role": "user", "content": "q"}],
                        registered_tools=engine.tool_schemas(["visible"]), max_iterations=3,
                        structured_schema=self.schema, json_enforcement=enforcement, json_retries=0)
                    if fallback:
                        result = await invocation
                        self.assertEqual(result["iterations"], 3)
                        self.assertEqual(result["final"], '{"x":1}')
                        self.assertNotIn("response_format", captured[-1])
                    else:
                        expected = (context.ContextBudgetError if isinstance(error, client.ContextOverflowError)
                                    else type(error))
                        with self.assertRaises(expected):
                            await invocation
                    self.assertEqual(len(captured), 3 if fallback else 2)
                    self.assertIn("response_format", captured[1])
                    self.assertNotIn("tools", captured[1])

    async def test_native_lossy_schema_with_tools_rejected_before_generation(self):
        schema = StructuredOutput('{"type":"object","properties":{"x":{"const":0.1234567890123456789}}}')
        with patch.object(engine, "chat_turn") as turn:
            with self.assertRaisesRegex(ValueError, "exactly"):
                await engine.run_loop(
                    None, "", "", "m", [{"role": "user", "content": "q"}],
                    registered_tools=engine.tool_schemas(["visible"]),
                    structured_schema=schema, json_enforcement="native", json_retries=0)
        turn.assert_not_called()

    async def test_cancel_during_native_finalization_does_not_persist_preliminary_answer(self):
        interrupted = False
        captured = []
        async def turn(session, base, key, payload, **kwargs):
            nonlocal interrupted
            captured.append(copy.deepcopy(payload))
            if len(captured) == 2:
                self.assertIsNotNone(kwargs["should_interrupt"])
                interrupted = True
                return "partial", "", []
            return '{"x":1}', "", []
        messages = [{"role": "user", "content": "q"}]
        with patch.object(engine, "chat_turn", side_effect=turn):
            await engine.run_loop(
                None, "", "", "m", messages, registered_tools=engine.tool_schemas(["visible"]),
                structured_schema=self.schema, json_enforcement="native", json_retries=0,
                should_interrupt=lambda: interrupted)
        self.assertEqual(len(captured), 2)
        self.assertIn("response_format", captured[-1])
        self.assertEqual(messages, [{"role": "user", "content": "q"}])

    async def test_native_finalization_never_dispatches_returned_tool_calls(self):
        dispatch = AsyncMock()
        responses = [('{"x":1}', "", []),
                     ('{"x":1}', "", [{"id": "bad", "name": "visible", "arguments": "{}"}])]
        with patch.object(engine, "chat_turn", side_effect=responses) as turn:
            with self.assertRaisesRegex(ValueError, "Unexpected tool call"):
                await engine.run_loop(
                    None, "", "", "m", [{"role": "user", "content": "q"}],
                    registered_tools=engine.tool_schemas(["visible"]), dispatcher=dispatch,
                    structured_schema=self.schema, json_enforcement="native", json_retries=0)
        dispatch.assert_not_awaited()
        self.assertEqual(turn.call_count, 2)
        self.assertNotIn("tools", turn.call_args.args[3])

    async def test_native_finalization_and_repair_use_real_turn_statistics(self):
        captured = []
        run_stats = stats.RunStats(model_key="m")
        @asynccontextmanager
        async def stream(session, url, key, payload, *args):
            captured.append(copy.deepcopy(payload))
            text = ("bad" if len(captured) == 2 else '{"x":1}')
            async def content():
                yield ("data: " + json.dumps({"choices": [{"delta": {"content": text}}],
                                              "usage": {"prompt_tokens": 100, "completion_tokens": 5}})
                       + "\n").encode()
                yield b"data: [DONE]\n"
            response = MagicMock(status=200)
            response.content = content()
            yield response
        with patch.object(engine, "stream_post", side_effect=stream):
            result = await engine.run_loop(
                None, "https://example.com/v1", "", "m", [{"role": "user", "content": "q"}],
                registered_tools=engine.tool_schemas(["visible"]), max_iterations=3,
                structured_schema=self.schema, json_enforcement="native", json_retries=1,
                stats=run_stats)
        self.assertEqual(result["iterations"], 3)
        self.assertEqual(len(run_stats.requests), 3)
        self.assertIn("Steps:      3", run_stats.render())
        for payload, request in zip(captured, run_stats.requests):
            self.assertIsNotNone(request["end"])
            self.assertEqual(request["anchor"], context.usage_anchor(
                payload["messages"], payload.get("tools"), "m", 0, payload.get("response_format")))
        self.assertNotIn("response_format", captured[0])
        self.assertTrue(all("response_format" in p and "tools" not in p for p in captured[1:]))

    async def test_auto_fallback_and_other_error(self):
        async def exercise(error):
            calls = []
            async def turn(session, base, key, payload, **kwargs):
                calls.append(payload)
                if len(calls) == 1:
                    raise error
                return '{"x":1}', "", []
            with patch.object(engine, "chat_turn", side_effect=turn):
                result = await engine.run_loop(None, "https://api.openai.com/v1", "", "gpt-4o",
                    [{"role": "user", "content": "q"}], registered_tools=[], max_iterations=3,
                    structured_schema=self.schema, json_enforcement="auto")
            return calls, result
        calls, result = await exercise(client.UnsupportedJSONError("unsupported"))
        self.assertIn("response_format", calls[0])
        self.assertNotIn("response_format", calls[1])
        self.assertEqual(result["final"], '{"x":1}')
        with self.assertRaisesRegex(RuntimeError, "rate"):
            await exercise(RuntimeError("rate"))

    async def test_cancel_prevents_repair(self):
        interrupted = False
        async def turn(*args, **kwargs):
            nonlocal interrupted
            interrupted = True
            return "bad", "", []
        with patch.object(engine, "chat_turn", side_effect=turn) as mock:
            await engine.run_loop(None, "", "", "m", [{"role": "user", "content": "q"}],
                registered_tools=[], max_iterations=3, structured_schema=self.schema,
                should_interrupt=lambda: interrupted, json_enforcement="local")
        self.assertEqual(mock.call_count, 1)

    async def test_explicit_native_rejection_does_not_fallback(self):
        with patch.object(engine, "chat_turn", side_effect=client.UnsupportedJSONError("unsupported")) as mock:
            with self.assertRaises(client.UnsupportedJSONError):
                await engine.run_loop(None, "https://example.com", "", "m",
                    [{"role": "user", "content": "q"}], registered_tools=[], max_iterations=3,
                    structured_schema=self.schema, json_enforcement="native")
        self.assertEqual(mock.call_count, 1)

    async def test_no_tools_retry_limit_counts_first_invalid_output(self):
        for mode in ("local", "native"):
            for retries in (0, 1):
                with self.subTest(mode=mode, retries=retries):
                    with patch.object(engine, "chat_turn", return_value=("bad", "", [])) as turn:
                        with self.assertRaisesRegex(ValueError, "validation failed"):
                            await engine.run_loop(None, "https://example.com/v1", "", "m",
                                [{"role": "user", "content": "q"}], registered_tools=[],
                                max_iterations=3, structured_schema=self.schema,
                                json_enforcement=mode, json_retries=retries)
                    self.assertEqual(turn.call_count, 1 + retries)

    async def test_final_context_error_is_actionable(self):
        calls = [("candidate", "", []), client.ContextOverflowError("private response")]
        with patch.object(engine, "chat_turn", side_effect=calls):
            with self.assertRaisesRegex(context.ContextBudgetError, "Reduce the prompt"):
                await engine.run_loop(None, "https://example.com/v1", "", "m",
                    [{"role": "user", "content": "q"}], registered_tools=engine.tool_schemas(["visible"]),
                    max_iterations=3, structured_schema=self.schema, json_enforcement="native")

    def test_schema_anchor_includes_native_response_format(self):
        message = [{"role": "user", "content": "q"}]
        fmt = client.json_response_format(self.schema)
        anchor = context.usage_anchor(message, None, "model", 100, fmt)
        self.assertEqual(context.estimate_request(message, None, anchor, "model", fmt), 100)
        self.assertNotEqual(context.estimate_request(message, None, anchor, "model"), 100)

    async def test_compactor_rejects_nonequivalent_native_count(self):
        compactor = context.Compactor({}, {"max_context": 4000})
        compactor.count_request = AsyncMock(return_value={
            "status": "ok", "tokens": 1, "authoritative": True, "equivalent": False})
        compactor.response_format = client.json_response_format(self.schema)
        result = await compactor.count([{"role": "user", "content": "question"}])
        self.assertNotEqual(result.provenance, "provider-native")
        self.assertGreater(result, 1)


class ChatSchemaTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from tests.file_fixture import document_path
        self.document_path = document_path(self)

    async def test_native_compaction_counts_exact_format_and_repair_reprepares(self):
        module = load_nodes()["chat"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        counted, sent = [], []
        async def count(session, base, key, payload):
            counted.append(copy.deepcopy(payload))
            return None
        async def stream(session, base, key, payload, callback, **kwargs):
            sent.append(copy.deepcopy(payload))
            return ("invalid" if len(sent) == 1 else '{"x":1}'), ""
        entry = {"messages": [{"role": "user", "content": "older"},
                               {"role": "assistant", "content": "older answer"}]}
        schema = StructuredOutput('{"type":"object","properties":{"x":{"type":"integer"}},'
                                  '"required":["x"],"additionalProperties":false}')
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "count_chat", side_effect=count), \
             patch.object(client, "chat_stream", side_effect=stream), \
             patch.object(module.documents, "extract_documents", return_value=[("a", [("", "file")])]), \
             patch.object(module.images, "encode_batch", return_value=(
                 [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}], [])):
            await module.LLMChat._execute(
                {"base_url": "https://example.com/v1", "model": "m"}, "system", "current",
                [object()], {"max_context": 4000}, "enabled", "medium", -1, entry,
                context_management={"enabled": True, "keep_recent_tokens": 0},
                files={"file_path": self.document_path}, schema=schema, json_enforcement="native")
        self.assertGreaterEqual(len(counted), 5)
        self.assertTrue(all("response_format" in item for item in counted))
        self.assertTrue(any("invalid" in json.dumps(item) for item in counted))
        self.assertIn("current", json.dumps(sent[-1]))
        self.assertIn("data:image/png;base64,AAAA", json.dumps(sent[-1]))
        self.assertIn("file", json.dumps(sent[-1]))
        self.assertNotIn("invalid", json.dumps(entry))

    async def test_invalid_chat_does_not_write_memory(self):
        module = load_nodes()["chat"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        entry = {"messages": []}
        before = copy.deepcopy(entry)
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "count_chat", new_callable=AsyncMock), \
             patch.object(client, "chat_stream", new_callable=AsyncMock, return_value=("bad", "")):
            with self.assertRaisesRegex(ValueError, "validation failed"):
                await module.LLMChat._execute(
                    {"base_url": "https://example.com/v1", "model": "m"}, "", "q",
                    None, None, "auto", "medium", -1, entry,
                    schema=StructuredOutput('{"type":"integer"}'), json_retries=0)
        self.assertEqual(entry, before)

    async def test_repair_rechecks_authoritative_budget_before_generation(self):
        module = load_nodes()["chat"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        entry = {"messages": []}
        async def count(session, base, key, payload):
            tokens = 5000 if "invalid-response" in json.dumps(payload) else 10
            return {"status": "ok", "tokens": tokens, "authoritative": True, "equivalent": True}
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "count_chat", side_effect=count), \
             patch.object(client, "chat_stream", new_callable=AsyncMock,
                          return_value=("invalid-response", "")) as stream:
            with self.assertRaises(context.ContextBudgetError):
                await module.LLMChat._execute(
                    {"base_url": "https://example.com/v1", "model": "m"}, "", "q",
                    None, {"max_context": 2000}, "auto", "medium", -1, entry,
                    schema=StructuredOutput('{"type":"integer"}'))
        self.assertEqual(stream.await_count, 1)
        self.assertEqual(entry, {"messages": []})

    async def test_agent_compactor_counts_native_final_request(self):
        module = load_nodes()["agent"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        counted = []
        async def count(session, base, key, payload):
            counted.append(copy.deepcopy(payload))
            return None
        schema = '{"type":"object","properties":{"x":{"type":"integer"}},' \
                 '"required":["x"],"additionalProperties":false}'
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "count_chat", side_effect=count), \
             patch.object(module.agent, "chat_turn", new_callable=AsyncMock,
                          return_value=('{"x":1}', "", [])):
            await module.LLMAgent.execute(
                {"base_url": "https://example.com/v1", "model": "m"}, "q",
                model_config={"max_context": 4000},
                context_management={"enabled": True},
                agent_config={"output_format": "json", "json_schema": schema,
                              "json_enforcement": "native", "assets_tool": False, "web_tool": False})
        matches = [p for p in counted if "response_format" in p]
        self.assertTrue(matches)
        self.assertTrue(any(m["role"] == "system" and "Return only JSON" in m["content"]
                            for m in matches[-1]["messages"]))

    async def test_schema_change_invalidates_chat_checkpoint(self):
        module = load_nodes()["chat"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        checkpoint = {"end": 0, "summary": "old", "pinned": []}
        entry = {"messages": [], "chat_schema_signature": "old-schema",
                 "context_checkpoint": checkpoint}
        schema = StructuredOutput('{"type":"integer"}')
        real_compactor = context.Compactor
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "count_chat", new_callable=AsyncMock), \
             patch.object(client, "chat_stream", new_callable=AsyncMock, return_value=("1", "")), \
             patch.object(module.context, "Compactor", wraps=real_compactor) as constructor:
            await module.LLMChat._execute(
                {"base_url": "https://example.com/v1", "model": "m"}, "", "q",
                None, None, "auto", "medium", -1, entry,
                context_management={"enabled": True}, schema=schema, json_enforcement="local")
        self.assertIsNone(constructor.call_args.args[2])
        self.assertNotEqual(entry["chat_schema_signature"], "old-schema")

    async def test_schema_change_invalidates_agent_checkpoint(self):
        module = load_nodes()["agent"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        entry = {"messages": []}
        schema1 = '{"type":"object","properties":{"x":{"type":"integer"}}}'
        schema2 = '{"type":"object","properties":{"x":{"type":"integer"}},"title":"new"}'
        common = {"output_format": "json", "json_enforcement": "local",
                  "assets_tool": False, "web_tool": False}
        real_compactor = context.Compactor
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "count_chat", new_callable=AsyncMock), \
             patch.object(module.agent, "chat_turn", new_callable=AsyncMock,
                          return_value=('{"x":1}', "", [])), \
             patch.object(module.context, "Compactor", wraps=real_compactor) as constructor:
            await module.LLMAgent._execute(
                {"base_url": "https://example.com/v1", "model": "m"}, "q",
                dict(common, json_schema=schema1), None, "medium", -1, None, "auto",
                entry, None, {"enabled": True})
            previous = entry["agent_representation_signature"]
            entry["context_checkpoint"] = {"end": 0, "summary": "old", "pinned": []}
            await module.LLMAgent._execute(
                {"base_url": "https://example.com/v1", "model": "m"}, "q2",
                dict(common, json_schema=schema2), None, "medium", -1, None, "auto",
                entry, None, {"enabled": True})
        self.assertNotEqual(previous, entry["agent_representation_signature"])
        self.assertIsNone(constructor.call_args.args[2])

    async def test_chat_auto_falls_back_only_for_explicit_unsupported(self):
        module = load_nodes()["chat"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        schema = StructuredOutput('{"type":"object","properties":{"x":{"type":"integer"}},'
                                  '"required":["x"],"additionalProperties":false}')
        captured = []
        async def stream(session, base, key, payload, callback, **kwargs):
            captured.append(copy.deepcopy(payload))
            if len(captured) == 1:
                raise client.UnsupportedJSONError("unsupported")
            return '{"x":1}', ""
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "chat_stream", side_effect=stream), \
             patch.object(client, "count_chat", new_callable=AsyncMock):
            result = await module.LLMChat._execute(
                {"base_url": "https://api.openai.com/v1", "model": "gpt-4o"},
                "", "q", None, None, "auto", "medium", -1, None,
                schema=schema, json_enforcement="auto")
        self.assertEqual(result[0], '{"x":1}')
        self.assertIn("response_format", captured[0])
        self.assertNotIn("response_format", captured[1])

    async def test_chat_native_repair_with_images_files_and_memory(self):
        module = load_nodes()["chat"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        payloads = []
        async def stream(session, base, key, payload, callback, **kwargs):
            payloads.append(copy.deepcopy(payload))
            return ("invalid" if len(payloads) == 1 else '{"x":1}'), ""
        schema = '{"type":"object","properties":{"x":{"type":"integer"}},' \
                 '"required":["x"],"additionalProperties":false}'
        entry = {"messages": []}
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "chat_stream", side_effect=stream), \
             patch.object(client, "count_chat", new_callable=AsyncMock), \
             patch.object(module.documents, "extract_documents", return_value=[("a", [("", "file")])]), \
             patch.object(module.images, "encode_batch", return_value=(
                 [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}], [])):
            result = await module.LLMChat._execute(
                {"base_url": "https://example.com/v1", "model": "m"}, "system", "question",
                [object()], None, "enabled", "medium", -1, entry, files={"file_path": self.document_path},
                schema=StructuredOutput(schema), json_enforcement="native")
        self.assertEqual(result[0], '{"x":1}')
        self.assertEqual(len(payloads), 2)
        self.assertIn("response_format", payloads[0])
        self.assertIn("data:image/png;base64,AAAA", json.dumps(payloads[1]))
        self.assertIn("file", json.dumps(payloads[1]))
        self.assertNotIn("invalid", json.dumps(entry))
        self.assertNotIn("Return only JSON", json.dumps(entry))

    def test_provider_error_classification_is_narrow(self):
        unsupported = json.dumps({"error": {"message": "response_format is not supported"}})
        self.assertIsInstance(client.provider_http_error(400, unsupported), client.UnsupportedJSONError)
        self.assertNotIsInstance(client.provider_http_error(429, unsupported), client.UnsupportedJSONError)
        self.assertNotIsInstance(client.provider_http_error(400, '{"error":{"message":"invalid json_schema"}}'),
                                 client.UnsupportedJSONError)
        for message in ("response_format has unknown property foo",
                        "json_schema has unknown keyword xyz",
                        "invalid json_schema: unexpected field foo",
                        "unknown property foo in response_format",
                        "response_format: unknown property foo",
                        "unknown json_schema property in schema",
                        "unsupported json_schema keyword",
                        "property 'response_format' is not supported",
                        "keyword `json_object` is unsupported",
                        "unknown json_object keyword", "unknown json_schema in supplied schema",
                        "unsupported json_schema field in schema",
                        "unsupported json_object attribute in schema",
                        "unsupported response_format path member",
                        "unsupported json_schema property in schema",
                        "unsupported json_object keyword in schema",
                        "field 'response_format' is not supported",
                        "attribute json_schema is not supported",
                        "path member json_object is unsupported"):
            with self.subTest(message=message):
                self.assertNotIsInstance(client.provider_http_error(
                    400, json.dumps({"error": {"message": message}})), client.UnsupportedJSONError)
        for message in ("unknown parameter: response_format", "unsupported json_object",
                        "json_schema is not supported", "Unknown parameter: 'response_format'",
                        'Invalid parameter: \'response_format\' of type \'json_schema\' is not supported with this model.',
                        "The `json_object` is unsupported"):
            with self.subTest(message=message):
                self.assertIsInstance(client.provider_http_error(
                    400, json.dumps({"error": {"message": message}})), client.UnsupportedJSONError)
        self.assertIn("multiple images", str(client.provider_http_error(
            400, '{"error":{"message":"multiple images are not supported"}}')))

    def test_provider_errors_redact_reflected_image_data_before_truncation(self):
        secret = "SYNTHETIC_IMAGE_SECRET"
        details = [
            '{"error":{"message":"bad image data:image/png;base64,AAAA"}}',
            '{"error":{"message":"first data:image/png;base64,' + secret * 100
            + ' second data:image/jpeg;base64,' + secret + ' end"}}',
            '{"error":{"message":"bad data:image\\/png;base64,' + secret + '"}}',
        ]
        for detail in details:
            with self.subTest(detail_length=len(detail)):
                message = str(client.provider_http_error(400, detail))
                self.assertIn("HTTP 400", message)
                self.assertIn("[image data redacted]", message)
                self.assertNotIn("data:image", message)
                self.assertNotIn(secret, message)
                self.assertNotIn("AAAA", message)
        self.assertIn("Check the provider API key", str(client.provider_http_error(
            401, '{"error":{"message":"data:image/png;base64,AAAA"}}')))

    async def test_agent_node_all_registration_and_tool_protocols(self):
        module = load_nodes()["agent"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        schema = '{"type":"object","properties":{"x":{"type":"integer"}},' \
                 '"required":["x"],"additionalProperties":false}'
        for registration in ("dynamic", "static", "discovery"):
            for mode in ("auto", "native", "json"):
                with self.subTest(registration=registration, mode=mode):
                    payloads = []
                    async def turn(session, base, key, payload, **kwargs):
                        payloads.append(copy.deepcopy(payload))
                        if len(payloads) == 1:
                            if "tools" in payload:
                                name = payload["tools"][0]["function"]["name"]
                                return "", "", [{"id": "id", "name": name, "arguments": "{}"}]
                            guidance = payload["messages"][0]["content"].split("Available tool schemas: ", 1)[1]
                            name = json.JSONDecoder().raw_decode(guidance)[0][0]["function"]["name"]
                            return json.dumps({"tool": name, "args": {}}), "", []
                        if len(payloads) == 2:
                            return ('{"final":"candidate"}' if mode == "json" else "candidate"), "", []
                        return '{"x":1}', "", []
                    with patch.object(aiohttp, "ClientSession", return_value=session), \
                         patch.object(client, "resolve_key", return_value=""), \
                         patch.object(client, "count_chat", new_callable=AsyncMock), \
                         patch.object(module.agent, "chat_turn", side_effect=turn), \
                         patch.object(module.ToolRegistry, "dispatch", new_callable=AsyncMock, return_value="ok"):
                        result = await module.LLMAgent.execute(
                            {"base_url": "https://example.com/v1", "model": "m"}, "q",
                            agent_config={"tool_registration": registration, "tool_mode": mode,
                                          "output_format": "json", "json_schema": schema,
                                          "json_enforcement": "native", "max_iterations": 4,
                                          "assets_tool": True, "web_tool": False})
                    self.assertEqual(result[0], '{"x":1}')
                    self.assertEqual(len(payloads), 3)
                    self.assertNotIn("response_format", payloads[0])
                    self.assertNotIn("response_format", payloads[1])
                    self.assertIn("response_format", payloads[2])
                    self.assertNotIn("tools", payloads[2])
                    for payload in payloads[:2]:
                        self.assertEqual(payload["messages"][0]["content"].count(
                            StructuredOutput(schema).schema_text), 1)
                        self.assertIn("only to your final answer", payload["messages"][0]["content"])

    async def test_valid_agent_node_final_requires_native_request_across_registrations_and_protocols(self):
        module = load_nodes()["agent"]
        schema = StructuredOutput('{"type":"object","properties":{"x":{"type":"integer"}},'
                                  '"required":["x"],"additionalProperties":false}')
        for registration in ("dynamic", "static", "discovery"):
            for mode in ("auto", "native", "json", "fallback"):
                captured, counted = [], []
                async def turn(session, base, key, payload, **kwargs):
                    captured.append(copy.deepcopy(payload))
                    if mode == "fallback" and len(captured) == 1:
                        raise RuntimeError("tool calling unsupported")
                    turn_number = len(captured) - int(mode == "fallback")
                    if turn_number == 1:
                        if mode in ("json", "fallback"):
                            catalog = payload["messages"][0]["content"].split("Available tool schemas: ")[1]
                            name = json.JSONDecoder().raw_decode(catalog)[0][0]["function"]["name"]
                            return json.dumps({"tool": name, "args": {}}), "", []
                        name = payload["tools"][0]["function"]["name"]
                        return "", "", [{"id": "id", "name": name, "arguments": "{}"}]
                    return ('{"final":{"x":1}}' if mode in ("json", "fallback") and turn_number == 2
                            else '{"x":1}'), "", []
                async def count(session, base, key, payload):
                    counted.append(copy.deepcopy(payload))
                    return None
                session = MagicMock()
                session.__aenter__ = AsyncMock(return_value=session)
                session.__aexit__ = AsyncMock(return_value=False)
                with self.subTest(registration=registration, mode=mode), \
                     patch.object(aiohttp, "ClientSession", return_value=session), \
                     patch.object(client, "resolve_key", return_value=""), \
                     patch.object(client, "count_chat", side_effect=count), \
                     patch.object(module.agent, "chat_turn", side_effect=turn), \
                     patch.object(module.ToolRegistry, "dispatch", new_callable=AsyncMock, return_value="ok") as dispatch:
                    result = await module.LLMAgent.execute(
                        {"base_url": "https://example.com/v1", "model": "m"}, "q",
                        context_management={"enabled": True}, model_config={"max_context": 4000},
                        agent_config={"tool_registration": registration,
                                      "tool_mode": "auto" if mode == "fallback" else mode,
                                      "output_format": "json", "json_schema": schema.schema_text,
                                      "json_enforcement": "native", "json_retries": 0,
                                      "assets_tool": True, "web_tool": False})
                    self.assertEqual(result[0], '{"x":1}')
                    self.assertEqual(len(captured), 4 if mode == "fallback" else 3)
                    dispatch.assert_awaited_once()
                    for payload in captured[:-1]:
                        self.assertNotIn("response_format", payload)
                        system = payload["messages"][0]["content"]
                        self.assertEqual(system.count(schema.schema_text), 1)
                        self.assertIn("only to your final answer", system)
                        self.assertTrue(any(p["messages"] == payload["messages"] for p in counted))
                    self.assertIn("response_format", captured[-1])
                    self.assertNotIn("tools", captured[-1])
                    self.assertEqual(captured[-1]["messages"][0]["content"].count(schema.schema_text), 1)
                    self.assertTrue(any(p["messages"] == captured[-1]["messages"] and
                                        p.get("response_format") == captured[-1]["response_format"]
                                        for p in counted))

    async def test_duplicate_node_finals_all_registrations_and_protocol_fallback(self):
        module = load_nodes()["agent"]
        schema = '{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}'
        for registration in ("dynamic", "static", "discovery"):
            for mode in ("auto", "native", "json", "fallback"):
                session = MagicMock()
                session.__aenter__ = AsyncMock(return_value=session)
                session.__aexit__ = AsyncMock(return_value=False)
                responses = [RuntimeError("tool calling unsupported")] if mode == "fallback" else []
                text = ('{"final":{"x":1,"x":2}}' if mode in ("json", "fallback")
                        else '{"x":1,"x":2}')
                responses.append((text, "", []))
                with self.subTest(registration=registration, mode=mode), \
                     patch.object(aiohttp, "ClientSession", return_value=session), \
                     patch.object(client, "resolve_key", return_value=""), \
                     patch.object(client, "count_chat", new_callable=AsyncMock), \
                     patch.object(module.agent, "chat_turn", side_effect=responses) as turn:
                    with self.assertRaisesRegex(ValueError, "validation failed"):
                        await module.LLMAgent.execute(
                            {"base_url": "https://example.com/v1", "model": "m"}, "q",
                            context_management={"enabled": True}, model_config={"max_context": 4000},
                            agent_config={"tool_registration": registration,
                                          "tool_mode": "auto" if mode == "fallback" else mode,
                                          "output_format": "json", "json_schema": schema,
                                          "json_enforcement": "local", "json_retries": 0,
                                          "assets_tool": True, "web_tool": False})
                    self.assertEqual(turn.call_count, len(responses))


if __name__ == "__main__":
    unittest.main()
