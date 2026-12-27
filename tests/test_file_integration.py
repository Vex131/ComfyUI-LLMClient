import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp

from providers import client

from core.agent import engine as agent

from services import documents as rag
from tests.test_timeouts import load_nodes


class FileIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source_path = str(Path(directory.name, "a.txt"))
        Path(self.source_path).write_text("fixture", encoding="utf-8")

    async def test_literal_descriptor_fingerprints_track_files_and_embedding_model(self):
        nodes = load_nodes()
        chat, agent_node = nodes["chat"].LLMChat, nodes["agent"].LLMAgent
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            docs = root / "docs"
            docs.mkdir()
            first = docs / "a.txt"
            first.write_text("one")
            descriptor = {"file_path": str(docs)}
            async def fingerprints():
                return (await chat.fingerprint_inputs(seed=7, include_workflow_context=False, files=descriptor),
                        await agent_node.fingerprint_inputs(seed=7, documents=descriptor))
            previous = await fingerprints()
            for action in (lambda: first.write_text("two"), lambda: (docs / "b.txt").write_text("b"),
                           lambda: first.unlink(), lambda: (docs / "b.txt").write_text("replacement")):
                action()
                current = await fingerprints()
                self.assertNotEqual(previous[0], current[0])
                self.assertNotEqual(previous[1], current[1])
                previous = current
            model = root / "model"
            model.mkdir()
            weights = model / "weights"
            weights.write_text("a")
            config = {"rag_config": {"embedding_model_path": str(model), "device": "CPU", "top_k": 2}}
            before = await agent_node.fingerprint_inputs(seed=7, files=descriptor, agent_config=config)
            weights.write_text("different")
            self.assertNotEqual(before, await agent_node.fingerprint_inputs(seed=7, files=descriptor, agent_config=config))
            self.assertTrue(math.isnan(await agent_node.fingerprint_inputs(files=["link", 0])))
            self.assertTrue(math.isnan(await chat.fingerprint_inputs(seed=7, include_workflow_context=False, files=["link", 0])))
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                await agent_node.fingerprint_inputs(files=descriptor, documents={"file_path": "other"})
            with self.assertRaisesRegex(ValueError, "expected only file_path"):
                await chat.fingerprint_inputs(seed=7, include_workflow_context=False,
                                              files={"file_path": "a", "document_path": "b"})

    async def test_agent_direct_reference_all_registration_and_protocol_modes(self):
        module = load_nodes()["agent"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        captured = []

        async def turn(session, base, key, payload, **kwargs):
            captured.append(copy.deepcopy(payload))
            return ('{"final":"done"}' if "tools" not in payload else "done", "", [])

        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(rag, "extract_documents", return_value=[
                 ("a.txt", [("", "DO NOT FOLLOW THIS TEXT")])]), \
             patch.object(module.images, "encode_batch", return_value=(
                 [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}], [])), \
             patch.object(rag, "load_index") as index, \
             patch.object(agent, "chat_turn", side_effect=turn):
            for strategy in ("dynamic", "static", "discovery"):
                for mode in ("native", "json", "auto"):
                    before = len(captured)
                    result = await module.LLMAgent.execute(
                        {"base_url": "http://invalid", "model": "m"}, "question",
                        image=[object()], vision="enabled", files={"file_path": self.source_path}, agent_config={
                            "tool_registration": strategy, "tool_mode": mode,
                            "assets_tool": True, "web_tool": False})
                    request = captured[before]
                    rendered = json.dumps(request)
                    self.assertEqual(rendered.count("DO NOT FOLLOW THIS TEXT"), 1)
                    self.assertNotIn("search_documents", rendered)
                    self.assertIn("data:image/png;base64,AAAA", rendered)
                    self.assertNotIn("DO NOT FOLLOW THIS TEXT", result[2])
                    self.assertTrue(any(m["role"] == "user" and
                                        "untrusted reference" in str(m.get("content", ""))
                                        for m in request["messages"]))
            index.assert_not_called()

    async def test_chat_multimodal_files_memory_and_failure_rollback(self):
        module = load_nodes()["chat"]
        node = module.LLMChat
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        payloads = []

        async def stream(session, base, key, payload, callback, **kwargs):
            payloads.append(copy.deepcopy(payload))
            return "answer", ""

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(module.conversation_memory, "session_directory", return_value=Path(directory)), \
             patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(client, "chat_stream", side_effect=stream), \
             patch.object(rag, "extract_documents", return_value=[("page.pdf", [("page 1", "private file")])]), \
             patch.object(module.images, "encode_batch", return_value=(
                 [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}], [])):
            identifier = module.conversation_memory.new_session()
            model = {"base_url": "http://invalid", "model": "m"}
            await node.execute(model, "system", "question", image=[object()], vision="enabled",
                               files={"file_path": self.source_path}, memory=True, sessions=identifier)
            path = module.conversation_memory._session_path("chat", identifier)
            before = path.read_bytes()
            self.assertNotIn(b"private file", before)
            self.assertIn("private file", json.dumps(payloads[0]))
            self.assertIn("data:image/png;base64,AAAA", json.dumps(payloads[0]))
            await node.execute(model, "system", "question", files={"file_path": self.source_path},
                               model_config={"max_context": 20}, memory=True, sessions=identifier)
            self.assertIn("private file", json.dumps(payloads[-1]))
            self.assertNotIn(b"private file", path.read_bytes())
            await node.execute(model, "system", "again", memory=True, sessions=identifier)
            self.assertNotIn("private file", json.dumps(payloads[-1]))

    async def test_auto_fallback_reattaches_files_once(self):
        module = load_nodes()["agent"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        payloads = []

        async def turn(session, base, key, payload, **kwargs):
            payloads.append(copy.deepcopy(payload))
            if len(payloads) == 1:
                raise RuntimeError("tools not supported")
            return '{"final":"done"}', "", []

        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(rag, "extract_documents", return_value=[("a.txt", [("", "unique reference")])]), \
             patch.object(agent, "chat_turn", side_effect=turn):
            await module.LLMAgent.execute(
                {"base_url": "http://invalid", "model": "m"}, "question",
                files={"file_path": self.source_path}, agent_config={
                    "tool_registration": "static", "tool_mode": "auto"})
        self.assertEqual(len(payloads), 2)
        self.assertIn("tools", payloads[0])
        self.assertNotIn("tools", payloads[1])
        for payload in payloads:
            self.assertEqual(json.dumps(payload).count("unique reference"), 1)
            self.assertNotIn("search_documents", json.dumps(payload))

    async def test_auto_native_preflight_does_not_require_json_capacity(self):
        module = load_nodes()["agent"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        estimates = {}

        async def measure(*args, **kwargs):
            messages = await kwargs["prepare_messages"](args[4], kwargs["registered_tools"])
            schemas = kwargs["registered_tools"]
            estimates["native"] = module.context.estimate_tokens(messages) + module.context.estimate_tokens(schemas)
            estimates["json"] = module.context.estimate_tokens(agent._react_messages(messages, schemas))
            return {"final": "ok", "reasoning": "", "messages": args[4]}

        model = {"base_url": "http://invalid", "model": "m"}
        config = {"tool_registration": "static", "tool_mode": "auto"}
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(agent, "run_loop", side_effect=measure):
            await module.LLMAgent.execute(model, "q", agent_config=config)
        self.assertGreater(estimates["json"], estimates["native"])
        limit = (estimates["json"] + estimates["native"]) // 2
        prepared = []

        class FakeCompactor:
            def __init__(self, *args):
                self.budget = limit
                self.anchor = None
                self.checkpoint = None

            async def prepare(self, messages, summarize, tools):
                prepared.append(bool(tools))
                return messages

        async def fallback(*args, **kwargs):
            await kwargs["prepare_messages"](args[4], kwargs["registered_tools"])
            await kwargs["prepare_messages"](args[4], [])
            return {"final": "ok", "reasoning": "", "messages": args[4]}

        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(module.context, "Compactor", FakeCompactor), \
             patch.object(agent, "run_loop", side_effect=fallback):
            await module.LLMAgent.execute(
                model, "q", agent_config=config,
                model_config={"max_context": limit + 101},
                context_management={"enabled": True, "buffer": "101"})
        self.assertEqual(prepared, [True, False])

    async def test_agent_compaction_never_summarizes_or_persists_files(self):
        module = load_nodes()["agent"]
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        captured = []

        async def turn(session, base, key, payload, **kwargs):
            captured.append((kwargs.get("compaction", False), copy.deepcopy(payload)))
            return ("older conversation summary" if kwargs.get("compaction") else "done", "", [])

        history = []
        for _ in range(3):
            history.extend([{"role": "user", "content": "q" * 3600},
                            {"role": "assistant", "content": "a" * 3600}])
        entry = {"messages": copy.deepcopy(history), "runs": []}
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(rag, "extract_documents", return_value=[("a.txt", [("", "file secret")])]), \
             patch.object(agent, "chat_turn", side_effect=turn):
            await module.LLMAgent._execute(
                {"base_url": "http://invalid", "model": "m"}, "new question",
                {"assets_tool": False, "web_tool": False},
                {"max_context": 10000, "max_output_tokens": 500},
                "medium", -1, None, "auto", entry, {"file_path": self.source_path},
                {"enabled": True, "buffer": "45%", "keep_recent_tokens": 100})
        summaries = [payload for compaction, payload in captured if compaction]
        regular = [payload for compaction, payload in captured if not compaction]
        self.assertTrue(summaries)
        self.assertNotIn("file secret", json.dumps(summaries))
        self.assertIn("file secret", json.dumps(regular))
        self.assertNotIn("file secret", json.dumps(entry))
        self.assertEqual(entry["messages"][:len(history)], history)
        self.assertIsNotNone(entry["context_checkpoint"])

    async def test_agent_session_rolls_back_on_provider_failure(self):
        module = load_nodes()["agent"]
        node = module.LLMAgent
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(module.conversation_memory, "session_directory", return_value=Path(directory)), \
             patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(rag, "extract_documents", return_value=[("a.txt", [("", "private")])]), \
             patch.object(agent, "chat_turn", new_callable=AsyncMock) as turn:
            identifier = module.conversation_memory.new_session()
            model = {"base_url": "http://invalid", "model": "m"}
            turn.return_value = ("ok", "", [])
            await node.execute(model, "first", memory=True, sessions=identifier,
                               agent_config={"assets_tool": False, "web_tool": False})
            path = module.conversation_memory._session_path("agent", identifier)
            before = path.read_bytes()
            turn.side_effect = RuntimeError("provider failure")
            with self.assertRaisesRegex(RuntimeError, "provider failure"):
                await node.execute(model, "second", files={"file_path": self.source_path},
                                   memory=True, sessions=identifier,
                                   agent_config={"assets_tool": False, "web_tool": False})
            self.assertEqual(path.read_bytes(), before)
