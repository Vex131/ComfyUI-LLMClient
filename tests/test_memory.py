import asyncio
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core import memory


class MemoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = patch.object(memory, "session_directory", return_value=Path(self.tmp.name))
        self.directory.start()
        self.addCleanup(self.directory.stop)
        self.session = memory.new_session()

    async def test_persistence_and_isolation(self):
        async with memory.conversation("chat", self.session) as entry:
            memory.append(entry, [{"role": "user", "content": "hello"},
                                  {"role": "assistant", "content": "answer"}])
        async with memory.conversation("chat", self.session) as entry:
            self.assertEqual(memory.messages(entry)[0]["content"], "hello")
        async with memory.conversation("agent", self.session) as entry:
            self.assertEqual(memory.messages(entry), [])
        self.assertEqual(len(memory.list_sessions("chat", self.session)), 1)
        self.assertEqual(len(json.loads(memory._session_path("chat", self.session).read_text())["messages"]), 2)

    async def test_generate_namespace_preserves_legacy_sessions(self):
        for kind in ("chat", "agent"):
            async with memory.conversation(kind, self.session) as entry:
                memory.append(entry, [{"role": "user", "content": kind}])
        legacy = {kind: memory._session_path(kind, self.session).read_bytes()
                  for kind in ("chat", "agent")}
        async with memory.conversation("generate", self.session) as entry:
            self.assertEqual(memory.messages(entry), [])
            memory.append(entry, [{"role": "user", "content": "generate"}])
        async with memory.conversation("generate", self.session) as entry:
            self.assertEqual(memory.messages(entry)[0]["content"], "generate")
        self.assertEqual(len(memory.list_sessions("generate", self.session)), 1)
        for kind, original in legacy.items():
            self.assertEqual(memory._session_path(kind, self.session).read_bytes(), original)

    async def test_failed_run_does_not_save(self):
        with self.assertRaisesRegex(RuntimeError, "failure"):
            async with memory.conversation("chat", self.session) as entry:
                memory.append(entry, [{"role": "user", "content": "unsaved"}])
                raise RuntimeError("failure")
        self.assertFalse(memory._session_path("chat", self.session).exists())

    async def test_legacy_session_is_preserved(self):
        path = memory._session_path("chat", self.session)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"clear_version": 5, "messages": [{"role": "user", "content": "keep"}]}))
        async with memory.conversation("chat", self.session) as entry:
            self.assertEqual(memory.messages(entry)[0]["content"], "keep")
        stored = json.loads(path.read_text())
        self.assertEqual(stored["messages"][0]["content"], "keep")
        self.assertIn("created_at", stored)

    async def test_serializes_same_session(self):
        entered, release = asyncio.Event(), asyncio.Event()
        observed = []

        async def first():
            async with memory.conversation("chat", self.session) as entry:
                entered.set()
                await release.wait()
                memory.append(entry, [{"role": "user", "content": "first"}])

        async def second():
            await entered.wait()
            async with memory.conversation("chat", self.session) as entry:
                observed.extend(memory.messages(entry))

        a, b = asyncio.create_task(first()), asyncio.create_task(second())
        await entered.wait()
        await asyncio.sleep(0.1)
        self.assertEqual(observed, [])
        release.set()
        await asyncio.gather(a, b)
        self.assertEqual(observed[0]["content"], "first")

    async def test_fixed_seed_uses_normal_comfy_cache(self):
        before = memory.fingerprint(True, 7)
        async with memory.conversation("chat", self.session) as entry:
            memory.append(entry, [{"role": "user", "content": "first"}])
        self.assertEqual(before, memory.fingerprint(True, 7))
        self.assertTrue(math.isnan(memory.fingerprint(True, -1)))
        self.assertIs(memory.fingerprint(False), False)

    async def test_session_path_rejects_traversal(self):
        with self.assertRaises(ValueError):
            async with memory.conversation("chat", "../../outside"):
                pass

    async def test_session_listing_is_scoped_to_owner(self):
        owner = self.session.split(":")[0]
        other = memory.new_session()
        async with memory.conversation("chat", self.session):
            pass
        async with memory.conversation("chat", other):
            pass
        result = memory.list_sessions("chat", self.session)
        self.assertEqual([item["id"] for item in result], [self.session])
        self.assertIsInstance(result[0]["created_at"], float)
        self.assertIsInstance(result[0]["updated_at"], float)
        self.assertTrue(all(item["id"].startswith(owner + ":") for item in result))

    async def test_generate_listing_is_global_and_counts_actual_session_media(self):
        other = memory.new_session()
        url = "data:image/png;base64," + "abc" * 100
        async with memory.conversation("generate", self.session):
            pass
        async with memory.conversation("generate", other) as entry:
            entry["messages"] = [{"type": "image_url", "image_url": {"url": url}}]
        path = memory._session_path("generate", other)
        blob = next(path.with_suffix(".media").iterdir())
        result = memory.list_sessions("generate", memory.new_session())
        self.assertEqual({item["id"] for item in result}, {self.session, other})
        sizes = {item["id"]: item["size_bytes"] for item in result}
        self.assertEqual(sizes[other], path.stat().st_size + blob.stat().st_size)
        self.assertEqual(sizes[self.session], memory._session_path("generate", self.session).stat().st_size)

        invalid_owner = path.parent.parent / "invalid"
        invalid_owner.mkdir()
        (invalid_owner / path.name).write_text('{"messages":[]}')
        (path.parent / ("a" * 32 + ".json")).write_text("{")
        (path.parent / ("b" * 32 + ".json")).write_text('{"messages":[]}')
        (path.parent / ("b" * 32 + ".deleted")).touch()
        self.assertEqual({item["id"] for item in memory.list_sessions("generate", self.session)},
                         {self.session, other})

    async def test_generate_cross_owner_delete_waits_and_tombstones(self):
        other = memory.new_session()
        entered, release = asyncio.Event(), asyncio.Event()

        async def run():
            async with memory.conversation("generate", other) as entry:
                entered.set()
                await release.wait()
                entry["messages"].append({"role": "user", "content": "saved"})

        task = asyncio.create_task(run())
        await entered.wait()
        deleting = asyncio.create_task(memory.delete_session("generate", self.session, other))
        await asyncio.sleep(0.1)
        self.assertFalse(deleting.done())
        release.set()
        await asyncio.gather(task, deleting)
        self.assertEqual(memory.list_sessions("generate", self.session), [])
        with self.assertRaisesRegex(ValueError, "deleted"):
            await memory.load_session("generate", other)
        with self.assertRaisesRegex(ValueError, "deleted"):
            async with memory.conversation("generate", other):
                pass

    async def test_load_session_is_read_only_and_restores_media(self):
        self.assertIsNone(await memory.load_session("generate", self.session))
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])
        url = "data:image/png;base64," + "abc" * 100
        async with memory.conversation("generate", self.session) as entry:
            entry["messages"] = [{"type": "image_url", "image_url": {"url": url}}]
        path = memory._session_path("generate", self.session)
        files = [path, *path.with_suffix(".media").iterdir()]
        before = [(item.read_bytes(), item.stat().st_mtime_ns) for item in files]
        loaded = await memory.load_session("generate", self.session)
        self.assertEqual(loaded["messages"][0]["image_url"]["url"], url)
        self.assertEqual(before, [(item.read_bytes(), item.stat().st_mtime_ns) for item in files])
        self.assertIsNone(await memory.load_session("generate", memory.new_session()))
        with self.assertRaises(ValueError):
            await memory.load_session("generate", "../../outside")

    async def test_generate_listing_and_delete_reject_symlinks(self):
        other = memory.new_session()
        path = memory._session_path("generate", other)
        path.parent.parent.mkdir(parents=True)
        outside = Path(self.tmp.name) / "outside"
        outside.mkdir()
        try:
            path.parent.symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest("Directory symlinks unavailable")
        (outside / path.name).write_text('{"messages":[]}')
        self.assertEqual(memory.list_sessions("generate", self.session), [])
        with self.assertRaisesRegex(ValueError, "Invalid session path"):
            await memory.delete_session("generate", self.session, other)
        self.assertTrue((outside / path.name).exists())

    async def test_sessions_listed_by_last_activity(self):
        owner = self.session.split(":")[0]
        other = owner + ":" + memory.new_session().split(":")[1]
        async with memory.conversation("chat", self.session):
            pass
        async with memory.conversation("chat", other):
            pass
        os.utime(memory._session_path("chat", self.session), (10, 10))
        os.utime(memory._session_path("chat", other), (20, 20))
        self.assertEqual([item["id"] for item in memory.list_sessions("chat", self.session)],
                         [other, self.session])

    async def test_delete_removes_only_target_and_prevents_resurrection(self):
        owner = self.session.split(":")[0]
        other = owner + ":" + memory.new_session().split(":")[1]
        async with memory.conversation("chat", self.session) as entry:
            memory.append(entry, [{"role": "user", "content": "private"}])
        async with memory.conversation("chat", other) as entry:
            memory.append(entry, [{"role": "user", "content": "keep"}])
        await memory.delete_session("chat", self.session, self.session)
        self.assertFalse(memory._session_path("chat", self.session).exists())
        self.assertEqual([item["id"] for item in memory.list_sessions("chat", other)], [other])
        with self.assertRaisesRegex(ValueError, "deleted"):
            async with memory.conversation("chat", self.session):
                pass
        async with memory.conversation("chat", other) as entry:
            self.assertEqual(entry["messages"][0]["content"], "keep")
        await memory.delete_session("chat", other, self.session)

    async def test_delete_rejects_other_owners_and_unknown_sessions(self):
        other = memory.new_session()
        async with memory.conversation("chat", other):
            pass
        with self.assertRaisesRegex(ValueError, "different node"):
            await memory.delete_session("chat", self.session, other)
        self.assertTrue(memory._session_path("chat", other).exists())
        with self.assertRaises(ValueError):
            await memory.delete_session("chat", self.session, "../../outside")
        with self.assertRaises(FileNotFoundError):
            await memory.delete_session("chat", self.session, self.session)

    async def test_delete_waits_for_active_run(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def run():
            async with memory.conversation("agent", self.session) as entry:
                entered.set()
                await release.wait()
                memory.append(entry, [{"role": "user", "content": "running"}])

        task = asyncio.create_task(run())
        await entered.wait()
        deleting = asyncio.create_task(memory.delete_session("agent", self.session, self.session))
        await asyncio.sleep(0.1)
        self.assertFalse(deleting.done())
        release.set()
        await asyncio.gather(task, deleting)
        self.assertFalse(memory._session_path("agent", self.session).exists())
        with self.assertRaisesRegex(ValueError, "deleted"):
            async with memory.conversation("agent", self.session):
                pass

    async def test_failed_delete_leaves_session_available(self):
        async with memory.conversation("chat", self.session) as entry:
            memory.append(entry, [{"role": "user", "content": "keep"}])
        path = memory._session_path("chat", self.session)
        original_unlink = Path.unlink

        def fail_target(item, *args, **kwargs):
            if item == path:
                raise PermissionError("denied")
            return original_unlink(item, *args, **kwargs)

        with patch.object(Path, "unlink", fail_target):
            with self.assertRaises(PermissionError):
                await memory.delete_session("chat", self.session, self.session)
        self.assertTrue(path.exists())
        self.assertFalse(path.with_suffix(".deleted").exists())
        self.assertEqual([item["id"] for item in memory.list_sessions("chat", self.session)],
                         [self.session])

    async def test_media_restart_integrity_cleanup_and_revision(self):
        url = "data:image/png;base64," + "abc" * 1000
        part = {"type": "image_url", "image_url": {"url": url, "detail": "high"}}
        async with memory.conversation("generate", self.session) as entry:
            entry["_session_revision"] = "a" * 32
            entry["messages"] = [{"role": "user", "content": [part, part,
                {"type": "text", "text": "data:image/png;base64,ordinary text"}]}]
            digest = memory.entry_digest(entry)
        path = memory._session_path("generate", self.session)
        directory = path.with_suffix(".media")
        self.assertEqual(len(list(directory.iterdir())), 1)
        self.assertNotIn(url, path.read_text(encoding="utf-8"))
        self.assertEqual(len(memory.list_sessions("generate", self.session)), 1)
        script = (
            "import asyncio,sys; from pathlib import Path; from core import memory\n"
            "memory.session_directory=lambda:Path(sys.argv[1])\n"
            "async def check():\n"
            " async with memory.conversation('generate',sys.argv[2],sys.argv[3],sys.argv[4]) as entry:\n"
            "  assert entry['messages'][0]['content'][0]['image_url']['url'] == sys.argv[5]\n"
            "asyncio.run(check())\n"
        )
        process = subprocess.run([sys.executable, "-c", script, self.tmp.name, self.session,
                                  "a" * 32, digest, url], capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        async with memory.conversation("generate", self.session, "a" * 32, digest) as restored:
            self.assertEqual(restored["messages"][0]["content"][0], part)
            self.assertEqual(memory.entry_digest(restored), digest)
        with self.assertRaisesRegex(ValueError, "stale"):
            async with memory.conversation("generate", self.session, "b" * 32):
                pass
        blob = next(directory.iterdir())
        original = blob.read_bytes()
        blob.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            async with memory.conversation("generate", self.session):
                pass
        blob.write_bytes(original)
        await memory.delete_session("generate", self.session, self.session)
        self.assertFalse(directory.exists())

    async def test_invalid_media_reference_cannot_traverse(self):
        path = memory._session_path("chat", self.session)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"created_at": 1, "_session_media_format": 1,
            "messages": [{"role": "user", "content": [{"type": "image_url",
                "image_url": {"url": {"sha256": "../../outside"}}}]}]}))
        with self.assertRaisesRegex(ValueError, "Invalid session media reference"):
            async with memory.conversation("chat", self.session):
                pass

    async def test_failed_media_commit_keeps_old_content_and_cleans_new_blob(self):
        def message(char):
            return {"role": "user", "content": [{"type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + char * 100}}]}
        async with memory.conversation("chat", self.session) as entry:
            entry["messages"].append(message("a"))
        path = memory._session_path("chat", self.session)
        before = path.read_bytes()
        blobs = set(path.with_suffix(".media").iterdir())
        replace = os.replace
        def fail_commit(source, target):
            if Path(target) == path:
                raise OSError("commit failed")
            return replace(source, target)
        with patch.object(memory.os, "replace", side_effect=fail_commit):
            with self.assertRaisesRegex(OSError, "commit failed"):
                async with memory.conversation("chat", self.session) as entry:
                    entry["messages"].append(message("b"))
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(set(path.with_suffix(".media").iterdir()), blobs)
