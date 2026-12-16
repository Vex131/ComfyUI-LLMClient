from tests import tool_dispatch_fixture
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import json

import aiohttp

from providers.client import ContextOverflowError, provider_http_error, stream_post
from providers import client
from core.agent import engine as agent


class FailingRequest:
    def __init__(self, error):
        self.error = error

    async def __aenter__(self):
        raise self.error

    async def __aexit__(self, *args):
        pass


class Response:
    status = 401

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def text(self):
        return "invalid key"


class ConnectionErrorTests(unittest.IsolatedAsyncioTestCase):
    async def test_connection_failure_has_safe_actionable_message(self):
        error = aiohttp.ClientConnectorError(MagicMock(), OSError("refused"))
        session = SimpleNamespace(post=lambda *args, **kwargs: FailingRequest(error))
        with self.assertRaises(RuntimeError) as caught:
            async with stream_post(session, "http://user:secret@127.0.0.1:18100/v1/chat/completions",
                                   "", {}):
                pass
        self.assertIn("provider cannot be reached at 127.0.0.1:18100", str(caught.exception))
        self.assertNotIn("secret", str(caught.exception))
        self.assertTrue(caught.exception.__suppress_context__)

    async def test_certificate_error_is_not_misreported(self):
        error = aiohttp.ClientConnectorSSLError(MagicMock(), OSError("certificate"))
        session = SimpleNamespace(post=lambda *args, **kwargs: FailingRequest(error))
        with self.assertRaises(aiohttp.ClientConnectorSSLError):
            async with stream_post(session, "https://example.com/v1/chat/completions", "", {}):
                pass

    async def test_invalid_url_points_to_provider_settings(self):
        session = SimpleNamespace(post=lambda *args, **kwargs: FailingRequest(aiohttp.InvalidURL("bad")))
        with self.assertRaisesRegex(ValueError, "Invalid LLM Provider URL"):
            async with stream_post(session, "bad", "", {}):
                pass

    async def test_timeout_is_actionable_and_remains_timeout_error(self):
        session = SimpleNamespace(post=lambda *args, **kwargs: FailingRequest(TimeoutError()))
        with self.assertRaisesRegex(TimeoutError, "timeout_seconds"):
            async with stream_post(session, "http://localhost:18100/v1/chat/completions", "", {}):
                pass

    def test_http_errors_include_guidance_and_provider_details(self):
        for status, hint in ((401, "API key"), (403, "permissions"), (404, "model"),
                             (429, "quota"), (503, "server logs")):
            with self.subTest(status=status):
                message = str(provider_http_error(status, "provider detail"))
                self.assertIn("HTTP {}".format(status), message)
                self.assertIn(hint, message)
                self.assertIn("provider detail", message)

    async def test_chat_and_agent_show_authentication_guidance(self):
        session = SimpleNamespace(post=lambda *args, **kwargs: Response())
        with self.assertRaisesRegex(RuntimeError, "API key"):
            await client.chat_stream(session, "http://localhost", "", {}, lambda _: None)
        with self.assertRaisesRegex(RuntimeError, "API key"):
            await agent.chat_turn(session, "http://localhost", "", {})

    async def test_timeout_while_reading_response_is_actionable(self):
        session = SimpleNamespace(post=lambda *args, **kwargs: Response())
        with self.assertRaisesRegex(TimeoutError, "timeout_seconds"):
            async with stream_post(session, "http://localhost/v1/chat/completions", "", {}):
                raise TimeoutError()

    def test_context_overflow_classification_is_narrow_and_safe(self):
        details = [
            json.dumps({"error": {"code": "context_length_exceeded", "message": "secret prompt"}}),
            json.dumps({"error": {"message": "This model's maximum context length is 8192 tokens. "
                                             "You requested 9000 tokens. secret prompt"}}),
            "context window exceeded: secret prompt",
        ]
        for detail in details:
            with self.subTest(detail=detail):
                error = provider_http_error(400, detail)
                self.assertIsInstance(error, ContextOverflowError)
                self.assertTrue(str(error).startswith("Max context reached"))
                self.assertNotIn("secret", str(error))
        for status, detail in (
            (401, details[0]), (429, details[1]), (500, details[2]),
            (400, "CUDA out of memory"), (400, "invalid request"),
            (400, "tools not supported"), (400, "vision not supported"),
            (400, "request timed out"), (400, "maximum output tokens invalid"),
            (400, "maximum context length must be a positive number of tokens"),
        ):
            with self.subTest(status=status, detail=detail):
                self.assertNotIsInstance(provider_http_error(status, detail), ContextOverflowError)

    def test_llama_context_error_preserves_only_safe_numeric_metrics(self):
        detail = json.dumps({"error": {"type": "exceed_context_size_error",
            "message": "secret request (14143 tokens) exceeds the available context size (8192 tokens)",
            "n_prompt_tokens": 14143, "n_ctx": 8192, "other": "secret"}})
        error = provider_http_error(400, detail)
        self.assertIsInstance(error, ContextOverflowError)
        self.assertIn("prompt tokens 14143", str(error))
        self.assertIn("context limit 8192", str(error))
        self.assertNotIn("secret", str(error))
        self.assertIsInstance(provider_http_error(400, "request (14143 tokens) exceeds the available context size (8192 tokens)"), ContextOverflowError)
        self.assertNotIsInstance(provider_http_error(413, "request too large"), ContextOverflowError)

    async def test_overflow_precedes_compatibility_retry(self):
        class OverflowResponse(Response):
            status = 400

            async def text(self):
                return json.dumps({"error": {"code": "context_length_exceeded",
                                             "message": "unsupported stream_options secret"}})

        post = MagicMock(return_value=OverflowResponse())
        session = SimpleNamespace(post=post)
        with self.assertRaises(ContextOverflowError):
            async with stream_post(session, "http://localhost/v1/chat/completions", "key",
                                   {"messages": [{"role": "user", "content": "full"}]},
                                   request_usage=True):
                pass
        self.assertEqual(post.call_count, 1)
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer key")
        self.assertEqual(post.call_args.kwargs["json"]["messages"][0]["content"], "full")

    async def test_compatibility_retry_preserves_messages_and_authorization(self):
        class Unsupported(Response):
            status = 400

            async def text(self):
                return "stream_options not supported"

        class Success(Response):
            status = 200

        requests = []
        def post(*args, **kwargs):
            requests.append((json.loads(json.dumps(kwargs["json"])), kwargs["headers"]))
            return Unsupported() if len(requests) == 1 else Success()

        messages = [{"role": "user", "content": "complete history"}]
        async with stream_post(SimpleNamespace(post=post), "http://localhost/v1/chat/completions",
                               "key", {"messages": messages}, request_usage=True):
            pass
        self.assertEqual(len(requests), 2)
        self.assertIn("stream_options", requests[0][0])
        self.assertNotIn("stream_options", requests[1][0])
        for body, headers in requests:
            self.assertEqual(body["messages"], messages)
            self.assertEqual(headers["Authorization"], "Bearer key")

    async def test_agent_propagates_overflow_without_fallback_or_closing_swallow(self):
        error = ContextOverflowError("Max context reached: tools")
        with patch.object(agent, "chat_turn", side_effect=error) as turn:
            with self.assertRaises(ContextOverflowError):
                await tool_dispatch_fixture.run_loop(None, "", "", "m", [], tool_impls={"x": None})
            self.assertEqual(turn.call_count, 1)
        calls = [("", "", [{"id": "1", "name": "x", "arguments": "{}"}]), error]
        with patch.object(agent, "chat_turn", side_effect=calls) as turn:
            with self.assertRaises(ContextOverflowError):
                await tool_dispatch_fixture.run_loop(None, "", "", "m", [], tool_impls={"x": None},
                                     max_iterations=1)
            self.assertEqual(turn.call_count, 2)

    async def test_agent_validates_final_react_and_closing_payloads(self):
        validated = []
        calls = [('{"tool":"x","args":{}}', "", []), ('{"final":"done"}', "", [])]
        with patch.object(agent, "chat_turn", side_effect=calls) as turn:
            await tool_dispatch_fixture.run_loop(None, "", "", "m", [{"role": "user", "content": "q"}],
                                 tool_impls={"x": None}, tool_mode="json", max_iterations=1,
                                 validate_request=validated.append)
        self.assertEqual(validated, [call.args[3] for call in turn.call_args_list])
        self.assertEqual(len(validated), 2)
        self.assertIn("Native tool-calling", validated[0]["messages"][0]["content"])
        self.assertIn("Iteration budget exhausted", validated[1]["messages"][-1]["content"])

    async def test_agent_validation_exception_prevents_request(self):
        def reject(payload):
            raise ContextOverflowError("Max context reached")

        with patch.object(agent, "chat_turn") as turn:
            with self.assertRaises(ContextOverflowError):
                await tool_dispatch_fixture.run_loop(None, "", "", "m", [], validate_request=reject)
            turn.assert_not_called()

    async def test_async_validation_runtime_error_does_not_trigger_tool_fallback(self):
        async def reject(payload):
            raise RuntimeError("tool validation failed")

        with patch.object(agent, "chat_turn") as turn:
            with self.assertRaisesRegex(RuntimeError, "tool validation failed"):
                await tool_dispatch_fixture.run_loop(None, "", "", "m", [], tool_impls={"x": None},
                                     tool_mode="auto", validate_request=reject)
            turn.assert_not_called()

    async def test_agent_closing_validation_exception_propagates(self):
        def validate(payload):
            if any("Iteration budget exhausted" in (m.get("content") or "")
                   for m in payload["messages"]):
                raise ContextOverflowError("Max context reached")

        calls = [("", "", [{"id": "1", "name": "x", "arguments": "{}"}])]
        with patch.object(agent, "chat_turn", side_effect=calls) as turn:
            with self.assertRaises(ContextOverflowError):
                await tool_dispatch_fixture.run_loop(None, "", "", "m", [], tool_impls={"x": None},
                                     max_iterations=1, validate_request=validate)
            self.assertEqual(turn.call_count, 1)
