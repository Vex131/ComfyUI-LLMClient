"""Promotion metadata and API-only identity regressions (no live provider)."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core import memory
from tests.test_timeouts import load_nodes


METADATA = {
    "context_checkpoint": {"end": 1, "summary": "earlier context", "pinned": []},
    "context_usage_anchor": {"count": 2, "digest": "a" * 64, "tokens": 123},
    "chat_schema_signature": "schema",
    "workflow_history_version": 2,
    "agent_representation_signature": "representation",
    "agent_authorization_signature": "authorization",
}


class SessionPromotionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.nodes = load_nodes()
        self.node = self.nodes["generate"].LLMGenerate
        self.model = {"base_url": "http://localhost", "model": "test"}
        self.seen = []

    async def direct(self, *args, **kwargs):
        return self.turn(args[8], args[2])

    async def agent(self, *args, **kwargs):
        return self.turn(args[8], args[1])

    def turn(self, entry, prompt):
        self.seen.append(copy.deepcopy(entry))
        entry["messages"].extend([{"role": "user", "content": prompt},
                                  {"role": "assistant", "content": "answer"}])
        entry.setdefault("runs", []).append({"model": "test"})
        entry.update(copy.deepcopy(METADATA))
        return ("answer", "", "", "fixture")

    async def test_monitoring_changes_preserve_all_memory_transitions(self):
        settings = ((True, True), (True, False), (False, True), (False, False))
        for modes in ((False, False), (False, True), (True, False),
                      (True, True), (True, False, True)):
            for offset in range(4):
                with self.subTest(memory=modes, monitoring_offset=offset), \
                        tempfile.TemporaryDirectory() as temp, \
                        patch.object(memory, "session_directory", return_value=Path(temp)), \
                        patch.object(self.nodes["chat"], "run", side_effect=self.direct):
                    identifier, result = memory.new_session(), None
                    for index, enabled in enumerate(modes):
                        live, logs = settings[(offset + index) % len(settings)]
                        result = await self.node.execute(
                            self.model, system_prompt="stable" if index == 0 else "", prompt=str(index),
                            memory=enabled, sessions=identifier, session=result[2] if result else None,
                            live_stats=live, debug=self.nodes["debug_config"].LLMDebugConfig.execute(console_logs=logs)[0])
                    entry = json.loads(result[2])["entry"]
                    self.assertEqual(len(entry["messages"]), 2 * len(modes))
                    self.assertEqual(entry["instructions"]["custom"], "stable")
                    path = memory._session_path("generate", identifier)
                    if not any(modes):
                        self.assertFalse(path.exists())
                    else:
                        stored = json.loads(path.read_text())
                        expected_turns = len(modes) if modes[-1] else len(modes) - 1
                        self.assertEqual(len(stored["messages"]), 2 * expected_turns)

    async def test_instruction_provenance_across_memory_matrix(self):
        for modes in ((False, False), (False, True), (True, False),
                      (True, True), (True, False, True)):
            with self.subTest(modes=modes), tempfile.TemporaryDirectory() as temp, \
                 patch.object(memory, "session_directory", return_value=Path(temp)), \
                 patch.object(self.nodes["chat"], "run", side_effect=self.direct):
                identifier = memory.new_session()
                result = await self.node.execute(self.model, system_prompt="initial",
                                                 memory=modes[0], sessions=identifier)
                for i, enabled in enumerate(modes[1:], 1):
                    result = await self.node.execute(
                        self.model, system_prompt="changed" if i == 1 else "",
                        memory=enabled, sessions=identifier, session=result[2])
                    entry = json.loads(result[2])["entry"]
                    self.assertEqual(entry["instructions"]["custom"], "changed")
                    self.assertEqual(entry["instructions"]["effective"], "changed")
                    if modes[0] and not enabled:
                        stored = json.loads(memory._session_path("generate", identifier).read_text())
                        self.assertEqual(stored["instructions"]["custom"], "initial")
                if modes[-1]:
                    stored = json.loads(memory._session_path("generate", identifier).read_text())
                    self.assertEqual(stored["instructions"]["custom"], "changed")
                    if len(modes) == 3:
                        self.assertNotIn("context_checkpoint", stored)
                        self.assertNotIn("context_usage_anchor", stored)

    async def test_connected_instruction_socket_precedence_and_inheritance(self):
        with patch.object(self.nodes["chat"], "run", side_effect=self.direct):
            first = await self.node.execute(self.model, system_prompt="first")
            second = await self.node.execute(self.model, session=first[2],
                                             system_prompt="ignored", system_prompt_input="socket")
            third = await self.node.execute(self.model, session=second[2],
                                            system_prompt="ignored", system_prompt_input="")
            self.assertEqual(json.loads(third[2])["entry"]["instructions"]["custom"], "socket")

    async def test_standalone_selected_saved_session_starts_fresh_with_memory_off(self):
        systems = []
        async def capture(*args, **kwargs):
            systems.append(args[1])
            return self.turn(args[8], args[2])
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(memory, "session_directory", return_value=Path(temp)), \
             patch.object(self.nodes["chat"], "run", side_effect=capture):
            identifier = memory.new_session()
            await self.node.execute(self.model, system_prompt="MOSS JSON instructions",
                                    prompt="first", memory=True, sessions=identifier)
            path = memory._session_path("generate", identifier)
            before = path.read_bytes()
            result = await self.node.execute(self.model, system_prompt="",
                                             prompt="second", memory=False, sessions=identifier)
            entry = json.loads(result[2])["entry"]
            self.assertEqual(systems, ["MOSS JSON instructions", ""])
            self.assertEqual(entry["instructions"]["custom"], "")
            self.assertEqual(entry["instructions"]["effective"], "")
            self.assertEqual([m["content"] for m in entry["messages"] if m["role"] == "user"],
                             ["second"])
            self.assertEqual(path.read_bytes(), before)

    async def test_legacy_standalone_persistence_does_not_inherit_run_instructions(self):
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(memory, "session_directory", return_value=Path(temp)), \
             patch.object(self.nodes["chat"], "run", side_effect=self.direct):
            identifier = memory.new_session()
            async with memory.conversation("generate", identifier) as stored:
                stored["messages"] = [{"role": "user", "content": "old"},
                                      {"role": "assistant", "content": "reply"}]
                stored["runs"] = [{"system_prompt": "legacy secret"}]
            result = await self.node.execute(self.model, memory=True, sessions=identifier)
            entry = json.loads(result[2])["entry"]
            self.assertEqual(entry["instructions"]["custom"], "")
            self.assertEqual(entry["messages"][0]["content"], "old")

    async def test_complete_temporary_chains_preserve_metadata_on_empty_promotion(self):
        for modes in ((False, False), (False, True), (False, False, True)):
            with self.subTest(memory=modes), tempfile.TemporaryDirectory() as temp, \
                 patch.object(memory, "session_directory", return_value=Path(temp)), \
                 patch.object(self.nodes["chat"], "run", side_effect=self.direct):
                self.seen.clear()
                result = None
                identifier = memory.new_session()
                for index, enabled in enumerate(modes):
                    result = await self.node.execute(
                        self.model, prompt=str(index), memory=enabled, sessions=identifier,
                        session=result[2] if result else None)
                    if index:
                        for key, value in METADATA.items():
                            self.assertEqual(self.seen[-1].get(key), value, key)
                history = json.loads(result[2])["entry"]["messages"]
                self.assertEqual(len(history), 2 * len(modes))
                if modes[-1]:
                    stored = json.loads(memory._session_path("generate", identifier).read_text())
                    self.assertEqual(len(stored["messages"]), len(history))
                    self.assertEqual(stored["context_checkpoint"], METADATA["context_checkpoint"])

    async def test_incompatible_receiving_request_invalidates_promoted_metadata(self):
        variations = (
            {"model": {"base_url": "http://localhost", "model": "other"}},
            {"system_prompt": "different instructions"},
            {"agent_config": {"assets_tool": False}},
            {"context_management": {"auto_compaction": True, "max_context": 4096}},
            {"output_format": "json", "json_schema": '{"type":"object"}'},
        )
        for variation in variations:
            with self.subTest(change=variation), tempfile.TemporaryDirectory() as temp, \
                 patch.object(memory, "session_directory", return_value=Path(temp)), \
                 patch.object(self.nodes["chat"], "run", side_effect=self.direct), \
                 patch.object(self.nodes["agent"], "run", side_effect=self.agent):
                self.seen.clear()
                first = await self.node.execute(self.model, prompt="first")
                options = dict(model=self.model, prompt="next", memory=True,
                               sessions=memory.new_session(), session=first[2])
                options.update(variation)
                await self.node.execute(**options)
                for key in ("context_checkpoint", "context_usage_anchor", "chat_schema_signature",
                            "agent_representation_signature", "agent_authorization_signature"):
                    self.assertNotIn(key, self.seen[-1], key)

    async def test_nonempty_target_keeps_destination_and_invalidates_inherited_metadata(self):
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(memory, "session_directory", return_value=Path(temp)), \
             patch.object(self.nodes["chat"], "run", side_effect=self.direct):
            identifier = memory.new_session()
            async with memory.conversation("generate", identifier) as stored:
                stored["messages"] = [{"role": "user", "content": "existing"},
                                      {"role": "assistant", "content": "existing answer"}]
            first = await self.node.execute(self.model, prompt="temporary")
            second = await self.node.execute(self.model, prompt="next", memory=True,
                                             sessions=identifier, session=first[2])
            self.assertEqual([m["content"] for m in self.seen[-1]["messages"] if m["role"] == "user"],
                             ["existing", "temporary"])
            self.assertNotIn("context_checkpoint", self.seen[-1])
            self.assertNotIn("context_usage_anchor", self.seen[-1])
            self.assertEqual(len(json.loads(second[2])["entry"]["messages"]), 6)

    async def test_mixed_memory_promotes_pending_turns_to_disk(self):
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(memory, "session_directory", return_value=Path(temp)), \
             patch.object(self.nodes["chat"], "run", side_effect=self.direct):
            identifier = memory.new_session()
            first = await self.node.execute(self.model, prompt="saved", memory=True, sessions=identifier)
            second = await self.node.execute(self.model, prompt="temporary", session=first[2])
            third = await self.node.execute(self.model, prompt="saved next", memory=True, session=second[2])
            stored = json.loads(memory._session_path("generate", identifier).read_text())
            self.assertEqual([m["content"] for m in stored["messages"] if m["role"] == "user"],
                              ["saved", "temporary", "saved next"])
            self.assertNotIn("context_checkpoint", stored)
            self.assertNotIn("context_usage_anchor", stored)
            self.assertIn("context_checkpoint", json.loads(third[2])["entry"])

    async def test_api_only_promotion_creates_fallback_and_persistent_identity_wins(self):
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(memory, "session_directory", return_value=Path(temp)), \
             patch.object(self.nodes["chat"], "run", side_effect=self.direct):
            first = await self.node.execute(self.model, prompt="temporary")
            promoted = await self.node.execute(self.model, prompt="promoted", memory=True, session=first[2])
            identifier = json.loads(promoted[2])["provenance"]["identifier"]
            memory.parse_session(identifier)
            continued = await self.node.execute(self.model, prompt="continued", memory=True,
                                                sessions="invalid fallback ignored", session=promoted[2])
            self.assertEqual(json.loads(continued[2])["provenance"]["identifier"], identifier)
            self.assertEqual(len(list(Path(temp).rglob("*.json"))), 1)
            with self.assertRaisesRegex(ValueError, "Choose a session"):
                await self.node.execute(self.model, memory=True, sessions="invalid")
