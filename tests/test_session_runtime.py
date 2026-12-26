"""Same-node memory toggles, global sharing, and temporary-state safety."""
import asyncio
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core import memory, session_runtime, session_transport
from tests.test_timeouts import load_nodes


class GenerateRuntimeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.nodes = load_nodes()
        self.node = self.nodes["generate"].LLMGenerate
        self.model = {"base_url": "http://localhost", "model": "fixture"}
        self.identifier = memory.new_session()
        self.owner = memory.new_session().split(":")[0]
        self.seen = []
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / "sessions"
        self.storage = patch.object(memory, "session_directory", return_value=self.directory)
        self.storage.start()
        self.addCleanup(self.storage.stop)
        self.runner = patch.object(self.nodes["chat"], "run", side_effect=self.direct)
        self.runner.start()
        self.addCleanup(self.runner.stop)
        session_runtime._states.clear()
        self.addCleanup(session_runtime._states.clear)

    async def direct(self, *args, **kwargs):
        entry, prompt = args[8], args[2]
        self.seen.append(copy.deepcopy(entry))
        entry["messages"].extend([{"role": "user", "content": prompt},
                                  {"role": "assistant", "content": "answer"}])
        entry.setdefault("runs", []).append({"model": "fixture"})
        return ("answer", "", "", "fixture")

    async def generate(self, prompt, *, enabled=False, owner=None, selection=None, **kwargs):
        return await self.node.execute(
            self.model, prompt=prompt, memory=enabled,
            sessions=self.identifier if selection is None else selection,
            session_owner=self.owner if owner is None else owner, **kwargs)

    def users(self, entry):
        return [item["content"] for item in entry["messages"] if item["role"] == "user"]

    async def stored(self):
        return await memory.load_session("generate", self.identifier)

    async def test_off_off_on_without_socket_drops_first_off_turn_and_instructions(self):
        await self.generate("first", system_prompt="first instructions")
        await self.generate("second")
        self.assertEqual(self.users(self.seen[1]), [])
        self.assertEqual(self.seen[1]["instructions"]["custom"], "")
        self.assertFalse(self.directory.exists())
        result = await self.generate("third", enabled=True)
        stored = await self.stored()
        self.assertEqual(self.users(stored), ["second", "third"])
        self.assertEqual(stored["instructions"]["custom"], "")
        self.assertEqual(self.users(session_transport.unpack(result[2])[0]), self.users(stored))
        self.assertNotIn(self.owner, session_runtime._states)

    async def test_on_off_off_on_starts_off_fresh_and_promotes_latest_off_turn(self):
        await self.generate("saved", enabled=True)
        path = memory._session_path("generate", self.identifier)
        before = path.read_bytes(), path.stat().st_mtime_ns
        await self.generate("temporary one")
        self.assertEqual(self.users(self.seen[-1]), [])
        await self.generate("temporary two")
        self.assertEqual(self.users(self.seen[-1]), [])
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)
        await self.generate("promoted", enabled=True)
        self.assertEqual(self.users(self.seen[-1]), ["saved", "temporary two"])
        self.assertEqual(self.users(await self.stored()),
                         ["saved", "temporary two", "promoted"])

    async def test_reload_node_class_keeps_temporary_state_and_restart_keeps_saved_state(self):
        await self.generate("before reload")
        self.nodes = load_nodes()
        self.node = self.nodes["generate"].LLMGenerate
        with patch.object(self.nodes["chat"], "run", side_effect=self.direct):
            await self.generate("after reload", enabled=True)
            session_runtime._states.clear()  # A server restart discards temporary history.
            await self.generate("after restart", enabled=True)
        self.assertEqual(self.users(await self.stored()),
                         ["before reload", "after reload", "after restart"])

    async def test_owner_and_selection_changes_do_not_leak_temporary_history(self):
        await self.generate("private temporary")
        other_owner = memory.new_session().split(":")[0]
        await self.generate("different node", owner=other_owner, enabled=True)
        self.assertEqual(self.users(await self.stored()), ["different node"])
        other_session = memory.new_session()
        await self.generate("different selection", selection=other_session, enabled=True)
        other = await memory.load_session("generate", other_session)
        self.assertEqual(self.users(other), ["different selection"])

    async def test_global_shared_selection_appends_without_replacing_another_nodes_history(self):
        await self.generate("node A", enabled=True)
        await self.generate("node B", enabled=True, owner="b" * 32)
        self.assertEqual(self.users(await self.stored()), ["node A", "node B"])
        self.assertEqual(self.users(self.seen[-1]), ["node A"])

    async def test_off_temporary_is_independent_of_saved_advances_and_promotes(self):
        await self.generate("saved", enabled=True)
        await self.generate("pending")
        before = session_runtime._states[self.owner]
        await self.generate("other writer", enabled=True, owner="b" * 32)
        self.assertEqual(session_runtime._states[self.owner], before)
        await self.generate("promoted", enabled=True)
        self.assertEqual(self.users(await self.stored()),
                         ["saved", "other writer", "pending", "promoted"])

    async def test_off_rejects_stale_or_deleted_explicit_sessions_while_implicit_off_starts_fresh(self):
        for deleted in (False, True):
            for explicit in (False, True):
                with self.subTest(deleted=deleted, explicit=explicit):
                    self.identifier = memory.new_session()
                    session_runtime._states.clear()
                    saved = await self.generate("saved", enabled=True)
                    if not explicit:
                        await self.generate("pending")
                    if deleted:
                        await memory.delete_session("generate", memory.new_session(), self.identifier)
                    else:
                        await self.generate("other writer", enabled=True, owner="b" * 32)
                    path = memory._session_path("generate", self.identifier)
                    if explicit:
                        calls = len(self.seen)
                        before = session_runtime._states.get(self.owner)
                        with self.assertRaisesRegex(ValueError, "deleted|stale"):
                            await self.generate("must not infer", session=saved[2])
                        self.assertEqual(len(self.seen), calls)
                        self.assertEqual(session_runtime._states.get(self.owner), before)
                    else:
                        before = path.read_bytes() if path.exists() else None
                        result = await self.generate("fresh implicit")
                        self.assertEqual(self.users(self.seen[-1]), [])
                        self.assertEqual(self.users(session_transport.unpack(result[2])[0]),
                                         ["fresh implicit"])
                        if before is None:
                            self.assertFalse(path.exists())
                        else:
                            self.assertEqual(path.read_bytes(), before)

    async def test_failed_generation_and_failed_commit_preserve_pending_state(self):
        await self.generate("pending")
        pending = session_runtime._states[self.owner]
        with patch.object(self.nodes["chat"], "run", side_effect=RuntimeError("fixture failure")):
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                await self.generate("failed")
        self.assertEqual(session_runtime._states[self.owner], pending)
        with patch.object(memory.os, "replace", side_effect=OSError("fixture commit failure")):
            with self.assertRaisesRegex(OSError, "fixture commit failure"):
                await self.generate("failed promotion", enabled=True)
        self.assertEqual(session_runtime._states[self.owner], pending)
        await self.generate("retry", enabled=True)
        self.assertEqual(self.users(await self.stored()), ["pending", "retry"])

    async def test_off_rejects_digest_changes_even_when_saved_revision_is_unchanged(self):
        saved = await self.generate("saved", enabled=True)
        before_revision = (await self.stored())["_session_revision"]
        async with memory.conversation("generate", self.identifier) as stored:
            stored["messages"].append({"role": "user", "content": "changed without new revision"})
        self.assertEqual((await self.stored())["_session_revision"], before_revision)
        calls = len(self.seen)
        with self.assertRaisesRegex(ValueError, "stale"):
            await self.generate("must not infer", session=saved[2])
        self.assertEqual(len(self.seen), calls)

    async def test_explicit_socket_overrides_local_temporary_state(self):
        await self.generate("local temporary")
        explicit = await self.generate("explicit upstream", owner="b" * 32, selection=memory.new_session())
        await self.generate("receiver", enabled=True, session=explicit[2])
        self.assertEqual(self.users(await self.stored()), ["explicit upstream", "receiver"])

    async def test_disconnecting_a_session_socket_with_memory_off_starts_fresh(self):
        await self.generate("local saved", enabled=True)
        upstream = await self.generate("upstream", owner="b" * 32, selection=memory.new_session())
        await self.generate("connected temporary", session=upstream[2])
        await self.generate("disconnected")
        self.assertEqual(self.users(self.seen[-1]), [])
        self.assertEqual(self.users(await self.stored()), ["local saved"])
        await self.generate("resumed", enabled=True)
        self.assertEqual(self.users(await self.stored()),
                         ["local saved", "disconnected", "resumed"])

    async def test_budget_failure_keeps_previous_state_and_can_promote_it(self):
        await self.generate("pending")
        pending = session_runtime._states[self.owner]
        with patch.object(session_runtime, "MAX_BYTES", 1):
            with self.assertRaisesRegex(ValueError, "Temporary session storage is full"):
                await self.generate("cannot retain")
        self.assertEqual(session_runtime._states[self.owner], pending)
        await self.generate("save pending", enabled=True)
        self.assertEqual(self.users(await self.stored()), ["pending", "save pending"])

    async def test_node_limit_never_evicts_existing_temporary_history(self):
        await self.generate("pending")
        before = copy.deepcopy(session_runtime._states)
        with patch.object(session_runtime, "MAX_NODES", 1):
            with self.assertRaisesRegex(ValueError, "Temporary session storage is full"):
                await self.generate("other node", owner="b" * 32)
        self.assertEqual(session_runtime._states, before)
        self.assertFalse(session_runtime._locks)

    async def test_parallel_off_runs_serialize_and_last_temporary_replaces_previous(self):
        original = self.direct
        async def delayed(*args, **kwargs):
            await asyncio.sleep(0)
            return await original(*args, **kwargs)
        with patch.object(self.nodes["chat"], "run", side_effect=delayed):
            await asyncio.gather(self.generate("one"), self.generate("two"))
        await self.generate("three", enabled=True)
        self.assertEqual(self.users(self.seen[0]), [])
        self.assertEqual(self.users(self.seen[1]), [])
        self.assertEqual(self.users(await self.stored()), ["two", "three"])
        self.assertFalse(session_runtime._locks)

    async def test_deleted_saved_history_is_not_resurrected_by_off_temporary(self):
        await self.generate("saved", enabled=True)
        await self.generate("pending")
        self.assertEqual(self.users(self.seen[-1]), [])
        await memory.delete_session("generate", memory.new_session(), self.identifier)
        with self.assertRaisesRegex(ValueError, "deleted"):
            await self.generate("must not resurrect", enabled=True)
        self.assertFalse(memory._session_path("generate", self.identifier).exists())

    async def test_legacy_saved_history_is_retained_when_promoting_off_temporary(self):
        async with memory.conversation("generate", self.identifier) as stored:
            stored["messages"] = [{"role": "user", "content": "legacy"}]
        await self.generate("pending")
        self.assertEqual(self.users(self.seen[-1]), [])
        await self.generate("promoted", enabled=True)
        self.assertEqual(self.users(await self.stored()), ["legacy", "pending", "promoted"])

    async def test_invalid_owner_rejected_without_writes_or_provider_call(self):
        with self.assertRaisesRegex(ValueError, "Invalid Generate session owner"):
            await self.generate("invalid", owner="../other")
        self.assertFalse(self.seen)
        self.assertFalse(self.directory.exists())
