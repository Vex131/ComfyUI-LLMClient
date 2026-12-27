"""Offline regressions for representation-aware file and image accounting."""
import base64
import copy
import io
import json
import unittest
from functools import lru_cache
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp

from providers import client

from core.agent import engine as agent

from core import context

from services import documents as rag
from core.stats import RunStats
from tests.test_timeouts import load_nodes


@lru_cache(maxsize=1)
def realistic_image_url():
    from PIL import Image
    stream = io.BytesIO()
    Image.new("RGB", (768, 768), (50, 100, 150)).save(stream, format="PNG", compress_level=0)
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def image_message(url=None):
    return {"role": "user", "content": [
        {"type": "text", "text": "Describe this image."},
        {"type": "image_url", "image_url": {"url": url or realistic_image_url()}},
    ]}


class AccountingTests(unittest.TestCase):
    def test_escaping_does_not_inflate_visible_text_estimate(self):
        text = '\n\\"' * 1000
        messages = [{"role": "user", "content": text}]
        self.assertLess(context.estimate_tokens(messages), len(text) / 4 + 30)

    def test_large_english_fits_but_genuine_overflow_fails_without_changing_files(self):
        text = "The project preserves complete source material and clear page boundaries.\n" * 1000
        reference = context.file_reference([("readme.txt", [("", text)])])
        messages = context.attach_files([{"role": "user", "content": "Compare the beginning and end."}], reference)
        before = copy.deepcopy(messages)
        self.assertGreater(len(text.encode("utf-8")), 32000)
        self.assertLess(context.estimate_request(messages), 24000)
        for management in (None, {"enabled": False}, {"enabled": True, "buffer": "10%"}):
            with self.subTest(management=management):
                context.validate_request(messages, None, {"max_context": 32000, "max_output_tokens": 1000},
                                         management, reference)
                context.validate_request(messages, None, {"max_context": 8000, "max_output_tokens": 1000},
                                         management, reference)
        self.assertEqual(messages, before)
        self.assertIn(text, reference["content"].replace("\\n", "\n"))

    def test_scripts_use_simple_character_ratio(self):
        latin = context.estimate_tokens("a" * 1200)
        digits = context.estimate_tokens("1" * 1200)
        arabic = context.estimate_tokens("\u0639" * 1200)
        chinese = context.estimate_tokens("\u6587" * 1200)
        symbols = context.estimate_tokens("{}[]():;=" * 134)
        self.assertEqual(latin, digits)
        self.assertEqual(digits, arabic)
        self.assertEqual(arabic, chinese)
        self.assertEqual(symbols, round(9 * 134 / 4))
        for text in ("def f(x):\n    return {'value': x + 12}\n" * 300,
                     json.dumps({"items": [{"id": i, "enabled": True} for i in range(500)]}),
                     "English \u4e2d\u6587 \u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u0440\u0443\u0441\u0441\u043a\u0438\u0439 \U0001f642 " * 300):
            with self.subTest(text=text[:20]):
                count = context.estimate_tokens(text)
                self.assertGreater(count, 500)
                self.assertLess(count, len(text.encode("utf-8")))

    def test_realistic_image_is_visual_not_transport_text_and_outbound_is_unchanged(self):
        message = image_message()
        self.assertGreater(len(realistic_image_url()), 2_000_000)
        before = copy.deepcopy(message)
        estimate = context.estimate_tokens([message])
        self.assertGreater(estimate, 1000)
        self.assertLess(estimate, 2000)
        context.validate_request([message], None, {"max_context": 4096, "max_output_tokens": 500})
        self.assertEqual(message, before)
        with patch("urllib.request.urlopen", side_effect=AssertionError("no remote access")):
            self.assertEqual(context.image_tokens({"url": "https://invalid/image.png"}), 1024)

    def test_measured_anchors_preserve_images_tools_model_and_template_compatibility(self):
        messages = [{"role": "system", "content": "rules"}, image_message()]
        tools = [{"type": "function", "function": {"name": "inspect", "parameters": {"type": "object"}}}]
        anchor = context.usage_anchor(messages, tools, "m", 300)
        count = context.estimate_request(messages, tools, anchor, "m")
        self.assertEqual(count, 300)
        self.assertEqual(count.provenance, "provider-measured")
        suffix = [{"role": "assistant", "content": "Seen."}]
        extended = context.estimate_request(messages + suffix, tools, anchor, "m")
        self.assertGreater(extended, 300)
        self.assertIn("estimated suffix", extended.provenance)
        changed_image = copy.deepcopy(messages)
        changed_image[-1]["content"][-1]["image_url"]["url"] += "AAAA"
        for changed, schemas, model in ((changed_image, tools, "m"), (messages, [], "m"),
                                        (messages, tools, "other"),
                                        ([{"role": "system", "content": "new"}] + messages[1:], tools, "m")):
            count = context.estimate_request(changed, schemas, anchor, model)
            self.assertEqual(count, context.estimate_request(changed, schemas))
            self.assertEqual(count.provenance, "estimated")

    def test_anchor_incompatible_with_provider_file_workflow_and_checkpoint(self):
        system = {"role": "system", "content": "system workflow v1"}
        file_v1 = context.file_reference([("file", [("", "file v1")])])
        messages = context.attach_files([system, image_message("data:image/png;base64,AAAA")], file_v1)
        tools = [{"type": "function", "function": {"name": "first"}}]
        model_key = ["http://provider-one", "model", "medium"]
        anchor = context.usage_anchor(messages, tools, model_key, 123)
        alternatives = [
            (messages, tools, ["http://provider-two", "model", "medium"]),
            (messages, tools, ["http://provider-one", "other", "medium"]),
            (context.attach_files([{"role": "system", "content": "system workflow v2"}, messages[-1]], file_v1), tools, model_key),
            (context.attach_files([system, messages[-1]], context.file_reference([("file", [("", "file v2")])])), tools, model_key),
            (context.attach_files([system, image_message("data:image/png;base64,BBBB")], file_v1), tools, model_key),
            (messages, [{"type": "function", "function": {"name": "second"}}], model_key),
            ([system, {"role": "user", "content": "Summary of earlier conversation: changed"}, messages[-1]], tools, model_key),
        ]
        for changed, schemas, key in alternatives:
            with self.subTest(key=key, messages=str(changed)[:40]):
                self.assertEqual(context.estimate_request(changed, schemas, anchor, key).provenance, "estimated")

    def test_tools_and_template_overhead_in_statistics_and_validation(self):
        messages = [{"role": "user", "content": ""}]
        tools = [{"type": "function", "function": {"name": "lookup", "description": "query " * 1000}}]
        measured = context.estimate_request(messages, tools)
        self.assertGreater(measured, context.estimate_request(messages))
        self.assertGreater(context.estimate_tokens(messages * 10), context.estimate_tokens(messages) * 5)
        stats = RunStats()
        request = stats.start({"messages": messages, "tools": tools})
        self.assertEqual(request["estimate"], measured)
        self.assertIn("Context:    ~", stats.render())
        stats.chunk(request, {"usage": {"prompt_tokens": 123}, "choices": []})
        stats.finish(request)
        self.assertIn("Context:    123", stats.render())
        self.assertEqual(stats.last_anchor()["tokens"], 123)
        context.validate_request(messages, tools, {"max_context": 200})

    def test_unknown_output_diagnostics_and_unknown_context(self):
        messages = [{"role": "user", "content": "payload " * 200}]
        for output in (50, -1, None):
            with self.subTest(output=output):
                context.validate_request(messages, None, {"max_context": 100, "max_output_tokens": output})
        context.validate_request(messages, None, {"max_context": -1, "max_output_tokens": -1})
        estimate = lambda messages, tools: context.TokenCount(200, "provider-measured")
        context.validate_request(messages, None, {"max_context": 100}, estimator=estimate)


class CompactionClassificationTests(unittest.IsolatedAsyncioTestCase):
    async def test_budget_and_non_budget_failures_are_distinct(self):
        sampling = {"max_context": 1000, "max_output_tokens": 100}
        self.assertLess(context.Compactor({"buffer": "99%"}, sampling).budget, 0)
        with self.assertRaises(ValueError) as error:
            context.Compactor({"strategy": "invalid"}, sampling)
        self.assertNotIsInstance(error.exception, context.ContextBudgetError)
        compactor = context.Compactor({"buffer": "30%", "keep_recent_tokens": 20}, sampling)
        messages = [{"role": "system", "content": "rules"},
                    {"role": "user", "content": "old " * 700},
                    {"role": "assistant", "content": "answer"},
                    {"role": "user", "content": "now"}]
        with self.assertRaisesRegex(ValueError, "empty summary") as error:
            await compactor.prepare(messages, AsyncMock(return_value=""))
        self.assertNotIsInstance(error.exception, context.ContextBudgetError)
        compactor.checkpoint = {"end": True, "summary": "bad"}
        with self.assertRaisesRegex(ValueError, "Invalid context checkpoint") as error:
            await compactor.prepare(messages, AsyncMock())
        self.assertNotIsInstance(error.exception, context.ContextBudgetError)
        compactor.checkpoint = None
        large = [messages[0], {"role": "user", "content": "large " * 1000}]
        self.assertEqual(await compactor.prepare(large, AsyncMock()), large)


class OfflineNodeAccountingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from tests.file_fixture import document_path
        self.document_path = document_path(self)

    async def test_unknown_window_recovery_summarizes_only_history_without_shrinking_output(self):
        node = load_nodes()["chat"].LLMChat
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        for output in (-1, 123):
            with self.subTest(output=output):
                calls = []
                async def stream(session, base, key, payload, callback, **kwargs):
                    calls.append((bool(kwargs.get("compaction")), copy.deepcopy(payload)))
                    if kwargs.get("compaction"):
                        return "short summary", ""
                    if len(calls) == 1:
                        raise client.ContextOverflowError("context")
                    return "ok", ""

                entry = {"messages": [{"role": "user", "content": "old " * 100},
                                      {"role": "assistant", "content": "old answer"}], "runs": []}
                with patch.object(aiohttp, "ClientSession", return_value=session), \
                     patch.object(client, "resolve_key", return_value=""), \
                     patch.object(client, "chat_stream", side_effect=stream), \
                     patch.object(rag, "extract_documents", return_value=[("a", [("", "FILE_MARKER")])]):
                    await node._execute(
                        {"base_url": "http://invalid", "model": "m"}, "rules", "ACTIVE_MARKER",
                        None, {"max_context": -1, "max_output_tokens": output},
                        "auto", "medium", -1, entry, {"enabled": True}, files={"file_path": self.document_path})
                self.assertEqual([x[0] for x in calls], [False, True, False])
                summary = calls[1][1]
                self.assertNotIn("ACTIVE_MARKER", json.dumps(summary))
                self.assertNotIn("FILE_MARKER", json.dumps(summary))
                self.assertIn("old answer", json.dumps(summary))
                if output == -1:
                    self.assertNotIn("max_tokens", summary)
                else:
                    self.assertEqual(summary["max_tokens"], output)
                self.assertIn("ACTIVE_MARKER", json.dumps(calls[2][1]))
                self.assertIn("FILE_MARKER", json.dumps(calls[2][1]))

    async def test_cancelled_recovery_does_not_commit_checkpoint(self):
        import asyncio
        node = load_nodes()["chat"].LLMChat
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        entry = {"messages": [{"role": "user", "content": "old " * 100},
                              {"role": "assistant", "content": "answer"}], "runs": []}
        before = copy.deepcopy(entry)
        async def stream(session, base, key, payload, callback, **kwargs):
            if kwargs.get("compaction"):
                raise asyncio.CancelledError()
            raise client.ContextOverflowError("context")
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "chat_stream", side_effect=stream):
            with self.assertRaises(asyncio.CancelledError):
                await node._execute({"base_url": "http://invalid", "model": "m"}, "s", "q",
                                    None, {"max_context": -1}, "auto", "medium", -1, entry,
                                    {"enabled": True})
        self.assertEqual(entry, before)

    async def test_cancelled_agent_recovery_keeps_entry_and_does_not_repeat_tool(self):
        import asyncio
        module = load_nodes()["agent"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        entry = {"messages": [{"role": "user", "content": "old " * 100},
                              {"role": "assistant", "content": "answer"}], "runs": []}
        before = copy.deepcopy(entry)
        calls = []
        async def turn(session, base, key, payload, **kwargs):
            calls.append(bool(kwargs.get("compaction")))
            if kwargs.get("compaction"):
                raise asyncio.CancelledError()
            if len(calls) == 1:
                return "", "", [{"id": "call", "name": "list_local_models", "arguments": "{}"}]
            raise client.ContextOverflowError("context")
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(agent, "chat_turn", side_effect=turn), \
             patch.object(module.ToolRegistry, "dispatch", new_callable=AsyncMock, return_value="result") as dispatch:
            with self.assertRaises(asyncio.CancelledError):
                await module.LLMAgent._execute(
                    {"base_url": "http://invalid", "model": "m"}, "active",
                    {"tool_registration": "static", "assets_tool": True, "web_tool": False,
                     "tool_mode": "native"}, {"max_context": -1}, "medium", -1, None, "auto",
                    entry, None, {"enabled": True})
        self.assertEqual(calls, [False, False, True])
        dispatch.assert_awaited_once()
        self.assertEqual(entry, before)

    async def test_agent_recovery_preserves_active_tools_for_native_json_and_fallback(self):
        module = load_nodes()["agent"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        for mode in ("native", "json", "fallback"):
            with self.subTest(mode=mode):
                requests = []
                state = {"fallback": False, "issued": False, "overflow": False}
                async def turn(session, base, key, payload, **kwargs):
                    requests.append((bool(kwargs.get("compaction")), copy.deepcopy(payload)))
                    if kwargs.get("compaction"):
                        return "short summary", "", []
                    if mode == "fallback" and payload.get("tools") and not state["fallback"]:
                        state["fallback"] = True
                        raise RuntimeError("tools unsupported")
                    if not state["issued"]:
                        state["issued"] = True
                        if mode == "native":
                            return "", "", [{"id": "call1", "name": "list_local_models", "arguments": "{}"}]
                        return '{"tool":"list_local_models","args":{}}', "", []
                    if not state["overflow"]:
                        state["overflow"] = True
                        raise client.ContextOverflowError("context")
                    return ("done" if mode == "native" else '{"final":"done"}'), "", []

                entry = {"messages": [{"role": "user", "content": "OLD_MARKER " * 100},
                                      {"role": "assistant", "content": "old answer"}], "runs": []}
                with patch.object(aiohttp, "ClientSession", return_value=session), \
                     patch.object(client, "resolve_key", return_value=""), \
                     patch.object(agent, "chat_turn", side_effect=turn), \
                     patch.object(module.ToolRegistry, "dispatch", new_callable=AsyncMock,
                                  return_value="RESULT_MARKER") as dispatch, \
                     patch.object(rag, "extract_documents", return_value=[("x", [("", "FILE_MARKER")])]):
                    await module.LLMAgent._execute(
                        {"base_url": "http://invalid", "model": "m"}, "ACTIVE_MARKER",
                        {"tool_registration": "static", "assets_tool": True, "web_tool": False,
                         "tool_mode": "auto" if mode == "fallback" else mode},
                        {"max_context": -1, "max_output_tokens": 300}, "medium", -1, None, "auto",
                        entry, {"file_path": self.document_path}, {"enabled": True})
                dispatch.assert_awaited_once()
                summary = next(payload for compact, payload in requests if compact)
                retry = [payload for compact, payload in requests if not compact][-1]
                self.assertEqual(summary["max_tokens"], 300)
                self.assertIn("OLD_MARKER", json.dumps(summary))
                for marker in ("ACTIVE_MARKER", "RESULT_MARKER", "FILE_MARKER"):
                    self.assertNotIn(marker, json.dumps(summary))
                    self.assertIn(marker, json.dumps(retry))
                self.assertEqual(sum(compact for compact, _ in requests), 1)

    async def test_agent_active_tool_only_overflow_does_not_summarize_or_repeat_tool(self):
        module = load_nodes()["agent"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        calls = []
        async def turn(session, base, key, payload, **kwargs):
            calls.append(bool(kwargs.get("compaction")))
            if len(calls) == 1:
                return "", "", [{"id": "id", "name": "list_local_models", "arguments": "{}"}]
            raise client.ContextOverflowError("context")
        entry = {"messages": [], "runs": []}
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(agent, "chat_turn", side_effect=turn), \
             patch.object(module.ToolRegistry, "dispatch", new_callable=AsyncMock,
                          return_value="huge " * 10000) as dispatch:
            with self.assertRaises(client.ContextOverflowError):
                await module.LLMAgent._execute(
                    {"base_url": "http://invalid", "model": "m"}, "active",
                    {"tool_registration": "static", "assets_tool": True, "web_tool": False,
                     "tool_mode": "native"}, {"max_context": -1}, "medium", -1, None, "auto",
                    entry, None, {"enabled": True})
        self.assertEqual(calls, [False, False])
        dispatch.assert_awaited_once()
        self.assertEqual(entry, {"messages": [], "runs": []})

    async def test_closing_overflow_protects_active_native_and_json_turn(self):
        module = load_nodes()["agent"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        for mode in ("native", "json"):
            for older in (False, True):
                with self.subTest(mode=mode, older=older):
                    requests = []
                    async def turn(session, base, key, payload, **kwargs):
                        compact = bool(kwargs.get("compaction"))
                        requests.append((compact, copy.deepcopy(payload)))
                        if compact:
                            return "short summary", "", []
                        count = sum(not c for c, _ in requests)
                        if count == 1:
                            if mode == "native":
                                return "", "", [{"id": "call1", "name": "list_local_models",
                                                  "arguments": "{}"}]
                            return '{"tool":"list_local_models","args":{}}', "", []
                        if count == 2:
                            raise client.ContextOverflowError("context")
                        return ("done" if mode == "native" else '{"final":"done"}'), "", []

                    history = ([{"role": "user", "content": "OLD_MARKER " * 100},
                                {"role": "assistant", "content": "old answer"}] if older else [])
                    entry = {"messages": history, "runs": []}
                    before = copy.deepcopy(entry)
                    with patch.object(aiohttp, "ClientSession", return_value=session), \
                         patch.object(client, "resolve_key", return_value=""), \
                         patch.object(agent, "chat_turn", side_effect=turn), \
                         patch.object(module.ToolRegistry, "dispatch", new_callable=AsyncMock,
                                      return_value="RESULT_MARKER") as dispatch, \
                         patch.object(rag, "extract_documents", return_value=[("x", [("", "FILE_MARKER")])]):
                        args = ({"base_url": "http://invalid", "model": "m"}, "ACTIVE_MARKER",
                                {"tool_registration": "static", "assets_tool": True, "web_tool": False,
                                 "tool_mode": mode, "max_iterations": 1},
                                {"max_context": -1}, "medium", -1, None, "auto",
                                entry, {"file_path": self.document_path}, {"enabled": True})
                        if older:
                            await module.LLMAgent._execute(*args)
                        else:
                            with self.assertRaises(client.ContextOverflowError):
                                await module.LLMAgent._execute(*args)
                    dispatch.assert_awaited_once()
                    self.assertEqual([c for c, _ in requests],
                                     [False, False, True, False] if older else [False, False])
                    if not older:
                        self.assertEqual(entry, before)
                        continue
                    summary = json.dumps(requests[2][1])
                    retry = json.dumps(requests[-1][1])
                    self.assertIn("OLD_MARKER", summary)
                    for marker in ("ACTIVE_MARKER", "RESULT_MARKER", "FILE_MARKER",
                                   "Iteration budget exhausted"):
                        self.assertNotIn(marker, summary)
                        self.assertIn(marker, retry)
                    active_assistants = [m for m in requests[-1][1]["messages"]
                                         if m.get("role") == "assistant"]
                    self.assertTrue(any(m.get("tool_calls") if mode == "native"
                                        else '"tool":"list_local_models"' in (m.get("content") or "")
                                        for m in active_assistants))
                    self.assertEqual(entry["context_checkpoint"]["end"], 2)

    async def test_proactive_closing_compaction_keeps_the_active_exchange(self):
        for mode in ("native", "json"):
            with self.subTest(mode=mode):
                call = ({"role": "assistant", "tool_calls": [{"id": "call1"}]}
                        if mode == "native" else
                        {"role": "assistant", "content": '{"tool":"example","args":{}}'})
                result = ({"role": "tool", "tool_call_id": "call1", "content": "RESULT"}
                          if mode == "native" else
                          {"role": "user", "content": "TOOL_RESULT(example): RESULT"})
                messages = [{"role": "system", "content": "rules"},
                            {"role": "user", "content": "old " * 880},
                            {"role": "assistant", "content": "old answer"},
                            {"role": "user", "content": "ACTIVE"}, call, result,
                            {"role": "user", "content": "closing"}]
                source = context.RequestMessages(messages, (len(messages) - 1,))
                compactor = context.Compactor({"enabled": True, "keep_recent_tokens": 0},
                                              {"max_context": 1000})
                summarize = AsyncMock(return_value="short summary")
                prepared = await compactor.prepare(source, summarize)
                summarize.assert_awaited_once()
                self.assertEqual(prepared[-4:], messages[-4:])
                self.assertEqual(compactor.checkpoint["end"], 2)
                self.assertNotIn("ACTIVE", json.dumps(summarize.await_args.args[0]))

    async def test_provider_compatibility_retries_remain_correct_during_overflow_recovery(self):
        node = load_nodes()["chat"].LLMChat
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        bodies = []
        state = {"overflow": False}
        def post(url, json, headers, allow_redirects):
            body = copy.deepcopy(json)
            bodies.append(body)
            response = MagicMock()
            text = ""
            if "stream_options" in body:
                response.status = 400
                text = "stream_options not supported"
            elif any("reasoning_content" in m for m in body["messages"]):
                response.status = 400
                text = "unknown field reasoning_content"
            elif not state["overflow"]:
                response.status = 400
                state["overflow"] = True
                text = '{"error":{"code":"context_length_exceeded"}}'
            else:
                response.status = 200
                summary = any("Summarize the earlier conversation" in str(m.get("content", ""))
                              for m in body["messages"])
                output = "summary" if summary else "answer"
                response.content.__aiter__.return_value = [
                    ('data: {"choices":[{"delta":{"content":"%s"}}]}\n' % output).encode(),
                    b'data: {"choices":[],"usage":{"prompt_tokens":30,"completion_tokens":2}}\n',
                    b"data: [DONE]\n"]
            response.text = AsyncMock(return_value=text)
            cm = MagicMock()
            cm.__aenter__ = AsyncMock(return_value=response)
            cm.__aexit__ = AsyncMock(return_value=False)
            return cm
        session.post.side_effect = post
        entry = {"messages": [{"role": "user", "content": "old " * 100},
                              {"role": "assistant", "content": "answer", "reasoning_content": "secret"}],
                 "runs": []}
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""):
            await node._execute({"base_url": "http://invalid", "model": "m"}, "s", "CURRENT",
                                None, {"max_context": -1}, "auto", "medium", -1, entry,
                                {"enabled": True})
        self.assertTrue(state["overflow"])
        self.assertTrue(any("reasoning_content" in str(body) for body in bodies))
        self.assertIn("CURRENT", json.dumps(bodies[-1]))
        self.assertNotIn("reasoning_content", json.dumps(bodies[-1]))
        self.assertNotIn("stream_options", bodies[-1])
        self.assertEqual(entry["context_usage_anchor"]["tokens"], 30)
        self.assertEqual(entry["messages"][1]["reasoning_content"], "secret")

    async def test_large_file_reaches_provider_and_usage_becomes_next_anchor(self):
        nodes = load_nodes()
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        payloads = []
        text = 'a\n\\"' * 9000

        async def stream(session, base, key, payload, callback, **kwargs):
            self.assertFalse(kwargs.get("compaction", False))
            payloads.append(copy.deepcopy(payload))
            stats = kwargs["stats"]
            req = stats.start(payload)
            stats.chunk(req, {"usage": {"prompt_tokens": 4634, "completion_tokens": 50}})
            stats.finish(req)
            return "answer", ""

        entry = {"messages": [], "runs": []}
        model = {"base_url": "http://invalid", "model": "m"}
        management = {"enabled": True, "buffer": "10%"}
        documents = rag.DocumentCollection()
        documents.append(("x", [("", text)]))
        documents.skipped_pages.append(("x", (2,)))
        documents.excluded.append(("unreadable.pdf", "unreadable"))
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "chat_stream", side_effect=stream), \
             patch.object(rag, "extract_documents", return_value=documents):
            for prompt in ("first", "second"):
                await nodes["chat"].LLMChat._execute(
                    model, "system", prompt, None, {"max_context": 6000},
                    "auto", "medium", -1, entry, management, files={"file_path": self.document_path})
        self.assertEqual(len(payloads), 2)
        for payload in payloads:
            reference = next(m["content"] for m in payload["messages"]
                             if "<files>\n" in str(m.get("content", "")))
            self.assertIn("1 unavailable page(s), 1 excluded document(s)",
                          reference.split("<files>", 1)[0])
            records = json.loads(reference.split("<files>\n", 1)[1].split("\n</files>", 1)[0])
            self.assertEqual(records[0]["pages"][0]["text"], text)
        self.assertEqual(entry["context_usage_anchor"]["tokens"], 4634)
        self.assertNotIn(text, json.dumps(entry))

    async def test_chat_overflow_recovers_once_without_losing_file(self):
        nodes = load_nodes()
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        requests = []

        async def stream(session, base, key, payload, callback, **kwargs):
            requests.append((bool(kwargs.get("compaction")), copy.deepcopy(payload)))
            if kwargs.get("compaction"):
                return "short summary", ""
            if sum(not compact for compact, _ in requests) == 1:
                raise client.ContextOverflowError("provider overflow")
            return "answer", ""

        history = [{"role": "user", "content": "old " * 100},
                   {"role": "assistant", "content": "answer " * 100}]
        entry = {"messages": copy.deepcopy(history), "runs": []}
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "chat_stream", side_effect=stream), \
             patch.object(rag, "extract_documents", return_value=[("x", [("", "COMPLETE FILE")])]):
            await nodes["chat"].LLMChat._execute(
                {"base_url": "http://invalid", "model": "m"}, "system", "question",
                None, {"max_context": 10000}, "auto", "medium", -1, entry,
                {"enabled": True, "buffer": "15%", "keep_recent_tokens": 10},
                files={"file_path": self.document_path})
        self.assertEqual([compact for compact, _ in requests], [False, True, False])
        self.assertNotIn("COMPLETE FILE", json.dumps(requests[1][1]))
        for _, payload in (requests[0], requests[2]):
            self.assertIn("COMPLETE FILE", json.dumps(payload))
        self.assertEqual(entry["messages"][:2], history)

    async def test_overflow_retry_and_summary_failures_are_bounded_and_rollback(self):
        node = load_nodes()["chat"].LLMChat
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        for scenario in ("retry", "summary", "no_history", "disabled"):
            with self.subTest(scenario=scenario):
                calls = []
                history = ([] if scenario == "no_history" else
                           [{"role": "user", "content": "old " * 100},
                            {"role": "assistant", "content": "answer"}])
                entry = {"messages": copy.deepcopy(history), "runs": []}
                before = copy.deepcopy(entry)

                async def stream(session, base, key, payload, callback, **kwargs):
                    calls.append(bool(kwargs.get("compaction")))
                    if kwargs.get("compaction") and scenario != "summary":
                        return "summary", ""
                    raise client.ContextOverflowError("provider overflow")

                with patch.object(aiohttp, "ClientSession", return_value=session), \
                     patch.object(client, "resolve_key", return_value=""), \
                     patch.object(client, "chat_stream", side_effect=stream):
                    with self.assertRaises(client.ContextOverflowError):
                        await node._execute(
                            {"base_url": "http://invalid", "model": "m"}, "system", "question",
                            None, {"max_context": 10000}, "auto", "medium", -1, entry,
                            None if scenario == "disabled" else {"enabled": True, "buffer": "15%"})
                self.assertEqual(calls, {"retry": [False, True, False], "summary": [False, True],
                                         "no_history": [False], "disabled": [False]}[scenario])
                self.assertEqual(entry, before)

    async def test_failed_proactive_summary_does_not_prevent_provider_generation_or_repeat(self):
        node = load_nodes()["chat"].LLMChat
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        for generation_overflows in (False, True):
            with self.subTest(generation_overflows=generation_overflows):
                calls = []
                async def stream(session, base, key, payload, callback, **kwargs):
                    calls.append(bool(kwargs.get("compaction")))
                    if kwargs.get("compaction") or generation_overflows:
                        raise client.ContextOverflowError("context")
                    return "ok", ""
                entry = {"messages": [{"role": "user", "content": "old " * 700},
                                      {"role": "assistant", "content": "answer"}], "runs": []}
                with patch.object(aiohttp, "ClientSession", return_value=session), \
                     patch.object(client, "resolve_key", return_value=""), \
                     patch.object(client, "chat_stream", side_effect=stream):
                    args = ({"base_url": "http://invalid", "model": "m"}, "s", "q",
                            None, {"max_context": 1000}, "auto", "medium", -1, entry,
                            {"enabled": True, "buffer": "30%"})
                    if generation_overflows:
                        with self.assertRaises(client.ContextOverflowError):
                            await node._execute(*args)
                    else:
                        await node._execute(*args)
                self.assertEqual(calls, [True, False])

    async def test_images_files_memory_workflow_and_protected_compaction(self):
        nodes = load_nodes()
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        file_text = "ATTACHED_COMPLETE_EVIDENCE " * 100
        captured = []
        fallback = False

        async def stream(session, base, key, payload, callback, **kwargs):
            captured.append((kwargs.get("compaction", False), copy.deepcopy(payload)))
            return "summary" if kwargs.get("compaction") else "answer", ""

        async def turn(session, base, key, payload, **kwargs):
            captured.append((kwargs.get("compaction", False), copy.deepcopy(payload)))
            if fallback and payload.get("tools") and not kwargs.get("compaction"):
                raise RuntimeError("tools not supported")
            return ("summary" if kwargs.get("compaction") else
                    "answer" if payload.get("tools") else '{"final":"answer"}'), "", []

        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "chat_stream", side_effect=stream), \
             patch.object(agent, "chat_turn", side_effect=turn), \
             patch.object(rag, "extract_documents", return_value=[("a.txt", [("", file_text)])]), \
             patch.object(nodes["chat"].images, "encode_batch", return_value=(
                 [{"type": "image_url", "image_url": {"url": realistic_image_url()}}], [])), \
             patch.object(nodes["chat"].wc, "automatic_context", return_value="CURRENT_WORKFLOW_MARKER"):
            for mode in ("chat", "native", "json", "fallback"):
                for management in (None, {"enabled": False},
                                   {"enabled": True, "buffer": "40%", "keep_recent_tokens": 100}):
                    with self.subTest(mode=mode, management=management):
                        captured.clear()
                        fallback = mode == "fallback"
                        history = [{"role": "user", "content": "q" * 20000},
                                   {"role": "assistant", "content": "a" * 20000}]
                        entry = {"messages": copy.deepcopy(history), "runs": []}
                        model = {"base_url": "http://invalid", "model": "m"}
                        sampling = {"max_context": 18000, "max_output_tokens": 500}
                        if mode == "chat":
                            await nodes["chat"].LLMChat._execute(
                                model, "system", "current", [object()], sampling, "enabled", "medium", -1,
                                entry, management, workflow_context=True, files={"file_path": self.document_path})
                        else:
                            await nodes["agent"].LLMAgent._execute(
                                model, "current", {"tool_registration": "static", "assets_tool": True,
                                    "web_tool": False, "include_workflow_context": True,
                                    "tool_mode": "auto" if fallback else mode},
                                sampling, "medium", -1, [object()], "enabled", entry,
                                {"file_path": self.document_path}, management)
                        summaries = [p for summary, p in captured if summary]
                        regular = [p for summary, p in captured if not summary]
                        self.assertEqual(bool(summaries), bool(management and management["enabled"]))
                        for payload in summaries:
                            self.assertNotIn("ATTACHED_COMPLETE_EVIDENCE", json.dumps(payload))
                            self.assertNotIn("CURRENT_WORKFLOW_MARKER", json.dumps(payload))
                            self.assertNotIn(realistic_image_url(), json.dumps(payload))
                        for payload in regular:
                            self.assertIn(realistic_image_url(), json.dumps(payload))
                            self.assertIn("CURRENT_WORKFLOW_MARKER", json.dumps(payload))
                            self.assertEqual(json.dumps(payload).count("ATTACHED_COMPLETE_EVIDENCE"), 100)
                        self.assertEqual(entry["messages"][:2], history)
                        self.assertNotIn("ATTACHED_COMPLETE_EVIDENCE", json.dumps(entry))
                        self.assertNotIn("CURRENT_WORKFLOW_MARKER", json.dumps(entry))

    async def test_chat_agent_real_images_files_management_and_protocols(self):
        nodes = load_nodes()
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        text = "Complete evidence from a realistic attached document.\n" * 400
        captured = []
        fallback = False

        async def stream(session, base, key, payload, callback, **kwargs):
            captured.append(copy.deepcopy(payload))
            return "done", ""

        async def turn(session, base, key, payload, **kwargs):
            captured.append(copy.deepcopy(payload))
            if fallback and payload.get("tools"):
                raise RuntimeError("tools not supported")
            return ("done" if payload.get("tools") else '{"final":"done"}'), "", []

        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "chat_stream", side_effect=stream), \
             patch.object(agent, "chat_turn", side_effect=turn), \
             patch.object(rag, "extract_documents", return_value=[("notes.txt", [("", text)])]), \
             patch.object(rag, "load_index", side_effect=AssertionError("direct mode must not use RAG")), \
             patch.object(nodes["chat"].images, "encode_batch", return_value=(
                 [{"type": "image_url", "image_url": {"url": realistic_image_url()}}], [])):
            for files in (None, {"file_path": self.document_path}):
                for management in (None, {"enabled": False}, {"enabled": True, "buffer": "10%"}):
                    for mode in ("chat", "native", "json", "fallback"):
                        with self.subTest(files=bool(files), management=management, mode=mode):
                            captured.clear()
                            fallback = mode == "fallback"
                            common = dict(image=[object()], vision="enabled", files=files,
                                          model_config={"max_context": 20000, "max_output_tokens": 500},
                                          context_management=management)
                            model = {"base_url": "http://invalid", "model": "m"}
                            if mode == "chat":
                                await nodes["chat"].LLMChat.execute(model, "system", "question", **common)
                            else:
                                await nodes["agent"].LLMAgent.execute(model, "question", agent_config={
                                    "tool_registration": "static", "assets_tool": True, "web_tool": False,
                                    "tool_mode": "auto" if fallback else mode}, **common)
                            self.assertEqual(len(captured), 2 if fallback else 1)
                            for payload in captured:
                                images = [part["image_url"]["url"] for msg in payload["messages"]
                                          if isinstance(msg.get("content"), list)
                                          for part in msg["content"] if part.get("type") == "image_url"]
                                self.assertEqual(images, [realistic_image_url()])
                                rendered = json.dumps(payload)
                                self.assertNotIn("search_documents", rendered)
                                if files:
                                    self.assertEqual(rendered.count("Complete evidence"), 400)
                                else:
                                    self.assertNotIn("Complete evidence", rendered)

    async def test_nodes_do_not_relabel_compactor_state_or_summary_errors(self):
        nodes = load_nodes()
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        model = {"base_url": "http://invalid", "model": "m"}
        for kind in ("chat", "agent"):
            for message in ("Invalid context checkpoint.", "Compaction produced an empty summary.",
                            "Malformed state.", "Invalid configuration."):
                with self.subTest(kind=kind, error=message), \
                     patch.object(aiohttp, "ClientSession", return_value=session), \
                     patch.object(client, "resolve_key", return_value=""), \
                     patch.object(context.Compactor, "prepare", new=AsyncMock(side_effect=ValueError(message))), \
                     patch.object(client, "chat_stream", side_effect=AssertionError("must fail before generation")), \
                     patch.object(agent, "chat_turn", side_effect=AssertionError("must fail before generation")):
                    with self.assertRaises(ValueError) as error:
                        kwargs = dict(model_config={"max_context": 20000},
                                      context_management={"enabled": True, "buffer": "10%"})
                        if kind == "chat":
                            await nodes[kind].LLMChat.execute(model, "system", "q", **kwargs)
                        else:
                            await nodes[kind].LLMAgent.execute(model, "q", agent_config={
                                "assets_tool": False, "web_tool": False}, **kwargs)
                    self.assertEqual(str(error.exception), message)
                    self.assertNotIsInstance(error.exception, context.ContextBudgetError)
