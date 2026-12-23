"""Focused regressions for scoped ranking, expansion and operator storage."""
import json
import pathlib
import sqlite3
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

from tests.test_retrieval_storage import retrieval, embed
from tests.test_retrieval_native import FixtureEngine


class CorrectiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.store = retrieval.RetrievalStore(self.root / "db.sqlite")
        self.collection = self.store.create_collection("a", "first")
        self.store.put_document("a", self.collection, "file", [
            "apple first\n\napple second\n\napple third\n\napple fourth"])
        self.build(self.collection, "a")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def build(self, collection, owner):
        return retrieval.build_index(self.store, owner, collection, embed, "model",
                                     lambda text: len(text.split()), max_tokens=2, overlap_chars=0)

    def test_rerank_originals_then_primary_first_and_deduplicated(self):
        received = []
        def rerank(query, texts):
            received.extend(texts)
            return {"results": [{"index": i, "relevance_score": float(i)}
                                for i in reversed(range(len(texts)))]}
        hits = retrieval.search(self.store, "a", self.collection, "apple", mode="lexical",
                                limit=2, neighbors=2, passage_limit=3, rerank=rerank)
        self.assertEqual(len(received), 4)
        self.assertEqual([h["text"].strip() for h in hits], ["apple fourth", "apple third"])
        all_rows = [*hits, *(n for h in hits for n in h["neighbors"])]
        self.assertEqual(len(all_rows), 3)
        self.assertEqual(len({r["id"] for r in all_rows}), 3)
        neighbor = next(n for h in hits for n in h["neighbors"])
        self.assertEqual(neighbor["relationship"]["type"], "neighbor")
        with self.assertRaisesRegex(ValueError, "reranker"):
            retrieval.search(self.store, "a", self.collection, "apple", mode="lexical",
                             rerank=lambda q, texts: {"results": [{"index": 0, "relevance_score": 1}]})

    def test_other_owners_and_old_revisions_do_not_change_lexical_rank(self):
        def ranking():
            return [(r["text"], r["lexical_rank"]) for r in
                    retrieval.search(self.store, "a", self.collection, "apple second",
                                     mode="lexical", limit=10)]
        before = ranking()
        other = self.store.create_collection("b", "other")
        self.store.put_document("b", other, "foreign", ["apple " * 300, "second " * 200])
        self.build(other, "b")
        self.assertEqual(ranking(), before)
        doc = self.store.list_documents("a", self.collection)[0]
        original = doc["pages"]
        self.store.put_document("a", self.collection, "file", ["second " * 40], doc["id"])
        self.build(self.collection, "a")
        self.store.put_document("a", self.collection, "file", original, doc["id"])
        self.build(self.collection, "a")
        self.assertEqual(ranking(), before)
        self.assertEqual(retrieval.search(self.store, "a", self.collection, "apple second",
                                         mode="lexical", exact_phrase=True)[0]["text"].strip(), "apple second")
        with self.assertRaises(KeyError):
            retrieval.search(self.store, "b", self.collection, "apple", mode="lexical")

    def test_reopen_current_schema_does_not_execute_schema_writes(self):
        statements = []
        connect = sqlite3.connect
        def traced(*args, **kwargs):
            db = connect(*args, **kwargs)
            if str(args[0]) != ":memory:":
                db.set_trace_callback(statements.append)
            return db
        with patch("retrieval_test_package.storage.sqlite3.connect", traced):
            reopened = retrieval.RetrievalStore(self.root / "db.sqlite")
            try:
                retrieval.search(reopened, "a", self.collection, "apple", mode="lexical")
            finally:
                reopened.close()
        writes = [s for s in statements if s.lstrip().upper().startswith(
            ("CREATE ", "ALTER ", "DROP ", "INSERT ", "UPDATE ", "DELETE ", "REPLACE "))]
        self.assertEqual(writes, [])

    def test_storage_policy_and_explicit_cleanup(self):
        from services.retrieval.storage_policy import resolve_storage, resolve_native_storage
        settings = self.root / "settings.json"
        approved = self.root / "approved"
        settings.write_text(json.dumps({"storage": {"locations": {"archive": str(approved)},
                                                    "custom_roots": [str(approved)]}}), encoding="utf-8")
        with patch.dict("os.environ", {"COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS": str(settings)}):
            with self.assertRaisesRegex(ValueError, "unavailable"):
                resolve_storage("archive")
            self.assertFalse(approved.exists())
            approved.mkdir()
            self.assertEqual(resolve_storage("archive"), approved)
            self.assertEqual(resolve_native_storage({"persistence": {"storage": {
                "storage": "custom", "path": str(approved / "child")}}}), approved / "child")
            with self.assertRaises(ValueError):
                resolve_native_storage({"persistence": {"storage": {
                    "storage": "custom", "path": str(self.root / "outside")}}})
            with self.assertRaises(ValueError):
                resolve_storage("../outside")
        doc = self.store.list_documents("a", self.collection)[0]
        self.store.put_document("a", self.collection, "file", ["apple new"], doc["id"])
        self.build(self.collection, "a")
        self.assertEqual(len(self.store.list_builds("a", self.collection)), 2)
        with self.assertRaises(KeyError):
            self.store.cleanup_builds("b", self.collection, include_inactive_ready=True)
        self.assertEqual(self.store.cleanup_builds("a", self.collection, include_inactive_ready=True), 1)
        self.assertEqual(len(self.store.list_builds("a", self.collection)), 1)

    def test_storage_availability_scratch_reservation_and_links(self):
        from services.retrieval.storage_policy import (
            resolve_storage, scratch_directory, derived_media_directory,
            reserve_temporary_bytes)
        from retrieval_test_package.storage_policy import indexing_slot
        from services.retrieval.native import storage_path
        root = self.root / "drive"
        child = root / "child"
        settings = self.root / "settings.json"
        settings.write_text(json.dumps({
            "storage": {"locations": {"disk": str(root)}, "custom_roots": [str(root)],
                        "temp_dir": str(root), "derived_media_dir": str(root)},
            "quotas": {"temporary_bytes": 10, "indexing_concurrency": 1}}), encoding="utf-8")
        config = {"persistence": {"storage": {"storage": "custom", "path": str(child)}}}
        with patch.dict("os.environ", {"COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS": str(settings)}):
            with self.assertRaises(ValueError):
                storage_path(location="disk")
            with self.assertRaises(ValueError):
                storage_path(config)
            self.assertFalse(root.exists())
            root.mkdir()
            self.assertEqual(scratch_directory(), root)
            self.assertEqual(derived_media_directory(), root)
            self.assertEqual(storage_path(config), child / "collections.sqlite3")
            self.assertTrue(child.is_dir())
            with reserve_temporary_bytes(7):
                with self.assertRaisesRegex(ValueError, "temporary"):
                    with reserve_temporary_bytes(4):
                        pass
            with reserve_temporary_bytes(10):
                pass
            self.store.quotas["indexing_concurrency"] = 1
            with indexing_slot():
                with self.assertRaisesRegex(RuntimeError, "concurrency"):
                    self.build(self.collection, "a")
            with indexing_slot():
                pass
            with patch("pathlib.Path.is_junction", create=True,
                       new=lambda p: p == root):
                with self.assertRaisesRegex(ValueError, "linked"):
                    resolve_storage("disk")
            with patch("services.retrieval.storage_policy.os.access", return_value=False):
                with self.assertRaisesRegex(ValueError, "not writable"):
                    resolve_storage("disk")

    def test_owner_cleanup_is_conservative(self):
        active = self.store.get_collection("a", self.collection)["active_build"]
        with self.store.transaction():
            for ident, state, expires in (("failed", "failed", None),
                                          ("expired", "building", 1),
                                          ("live", "building", 9999999999)):
                self.store.db.execute("""INSERT INTO builds
                    (id,collection_id,revision,identity,state,expires)
                    VALUES(?,?,?,?,?,?)""", (ident, self.collection, 1, "[]", state, expires))
        result = self.store.cleanup("a")
        self.assertEqual(result["builds_deleted"], 2)
        self.assertIsNone(result["physical_bytes_reclaimed"])
        self.assertEqual(self.store.get_collection("a", self.collection)["active_build"], active)
        self.assertEqual({build["id"] for build in self.store.list_builds("a", self.collection)},
                         {active, "live"})
        self.assertEqual(self.store.cleanup("unknown")["collections_examined"], 0)

    def test_nested_transactions_rollback_and_outer_atomicity(self):
        initial = self.store.get_collection("a", self.collection)["revision"]
        with self.assertRaisesRegex(RuntimeError, "abort outer"):
            with self.store.transaction():
                self.store.put_document("a", self.collection, "outer", ["temporary"])
                raise RuntimeError("abort outer")
        self.assertEqual(self.store.get_collection("a", self.collection)["revision"], initial)
        self.assertEqual(len(self.store.list_documents("a", self.collection)), 1)
        with self.store.transaction():
            self.store.put_document("a", self.collection, "kept", ["yes"])
            try:
                with self.store.transaction():
                    self.store.put_document("a", self.collection, "discarded", ["no"])
                    raise RuntimeError("abort inner")
            except RuntimeError:
                pass
            self.assertTrue(self.store.db.in_transaction)
        self.assertEqual({d["source"] for d in self.store.list_documents("a", self.collection)},
                         {"file", "kept"})
        self.assertEqual(self.store.get_collection("a", self.collection)["revision"], initial + 1)

    def test_ephemeral_cache_operator_limits_and_ttl(self):
        from services.retrieval import native
        source = self.root / "cached.txt"
        source.write_text("apple", encoding="utf-8")
        settings = self.root / "cache-settings.json"
        settings.write_text(json.dumps({"storage": {
            "ephemeral_cache_entries": 1, "ephemeral_cache_bytes": 1048576,
            "ephemeral_cache_ttl": 2}}), encoding="utf-8")
        clock = [10.]
        config = {"retrieval": "lexical", "device": "CPU"}
        with patch.dict("os.environ", {"COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS": str(settings)}), \
                patch.object(native, "embedding_engine", return_value=FixtureEngine()), \
                patch.object(native, "time", types.SimpleNamespace(monotonic=lambda: clock[0])):
            native._INDEX_CACHE.clear()
            first = native.load_native_index(str(source), config)
            clock[0] += 1
            self.assertIs(native.load_native_index(str(source), config), first)
            clock[0] += 3
            second = native.load_native_index(str(source), config)
            self.assertIsNot(first, second)
            self.assertTrue(first.search_structured("apple")["results"])
            settings.write_text(json.dumps({"storage": {
                "ephemeral_cache_entries": 0}}), encoding="utf-8")
            third = native.load_native_index(str(source), config)
            fourth = native.load_native_index(str(source), config)
            self.assertIsNot(third, fourth)
            self.assertEqual(len(native._INDEX_CACHE), 0)
            native._INDEX_CACHE.clear()
            first._store.close()
            second._store.close()
            third._store.close()
            fourth._store.close()

    def test_temporary_reservations_across_threads(self):
        from services.retrieval.storage_policy import reserve_temporary_bytes
        settings = self.root / "quota.json"
        settings.write_text(json.dumps({"quotas": {"temporary_bytes": 8}}), encoding="utf-8")
        blocked = []
        def worker():
            try:
                with reserve_temporary_bytes(5):
                    pass
            except ValueError:
                blocked.append(True)
        with patch.dict("os.environ", {"COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS": str(settings)}):
            with reserve_temporary_bytes(4):
                thread = threading.Thread(target=worker)
                thread.start()
                thread.join()
            self.assertEqual(blocked, [True])
            with reserve_temporary_bytes(8):
                pass

    def test_unicode_phrase_scopes_and_retained_quota(self):
        other = self.store.create_collection("a", "unicode")
        self.store.put_document("a", other, "accent", ["café déjà vu", "café elsewhere"])
        self.build(other, "a")
        hits = retrieval.search(self.store, "a", other, "café déjà", mode="lexical",
                                exact_phrase=True, source="accent")
        self.assertEqual(len(hits), 1)
        self.assertIn("café déjà", hits[0]["text"])
        self.assertEqual(retrieval.search(self.store, "a", other, "café déjà", mode="lexical",
                                          exact_phrase=True, source="missing"), [])
        doc = self.store.list_documents("a", other)[0]
        self.store.put_document("a", other, "accent", ["café changed"], doc["id"])
        self.store.quotas["retained_chunks"] = self.store.db.execute(
            "SELECT count(*) FROM chunks").fetchone()[0]
        with self.assertRaisesRegex(ValueError, "retained chunk quota"):
            self.build(other, "a")
        self.assertEqual(len([b for b in self.store.list_builds("a", other) if b["state"] == "ready"]), 1)
        self.assertEqual(self.store.get_collection("a", other)["active_build"],
                         next(b["id"] for b in self.store.list_builds("a", other) if b["state"] == "ready"))

    def test_revision_quota_does_not_delete_active_or_collection(self):
        doc = self.store.list_documents("a", self.collection)[0]
        self.store.put_document("a", self.collection, "file", ["changed"], doc["id"])
        active = self.store.get_collection("a", self.collection)["active_build"]
        self.store.quotas["revisions"] = 1
        with self.assertRaisesRegex(ValueError, "revision quota"):
            self.build(self.collection, "a")
        self.assertEqual(self.store.get_collection("a", self.collection)["active_build"], active)
        self.assertEqual(len(self.store.list_builds("a", self.collection)), 1)

    def test_ephemeral_cache_reuses_and_invalidates_source(self):
        from services.retrieval import native
        source = self.root / "source.txt"
        source.write_text("apple", encoding="utf-8")
        config = {"retrieval": "lexical", "device": "CPU"}
        with patch.object(native, "embedding_engine", return_value=FixtureEngine()):
            first = native.load_native_index(str(source), config)
            self.assertIs(native.load_native_index(str(source), config), first)
            source.write_text("pear", encoding="utf-8")
            second = native.load_native_index(str(source), config)
            self.assertIsNot(second, first)
            self.assertTrue(first.search_structured("apple")["results"])
            self.assertTrue(second.search_structured("pear")["results"])
            source.write_text("orange", encoding="utf-8")
            third = native.load_native_index(str(source), config)
            self.assertLessEqual(len(native._INDEX_CACHE), 2)
            self.assertTrue(first.search_structured("apple")["results"])
            native._INDEX_CACHE.clear()
            first._store.close()
            second._store.close()
            third._store.close()

    def test_unchanged_persistent_native_lexical_is_write_free(self):
        from services.retrieval.native import NativeIndex
        source = self.root / "notes.txt"
        source.write_text("apple evidence", encoding="utf-8")
        config = {"retrieval": "lexical", "device": "CPU",
                  "persistence": {"persistence": "collection", "collection_name": "notes"}}
        statements = []
        connect = sqlite3.connect
        def traced(*args, **kwargs):
            db = connect(*args, **kwargs)
            if str(args[0]) != ":memory:":
                db.set_trace_callback(statements.append)
            return db
        (self.root / "native").mkdir()
        with patch.dict("os.environ", {"COMFYUI_LLMCLIENT_RETRIEVAL_DIR": str(self.root / "native")}):
            first = NativeIndex(str(source), config, FixtureEngine())
            with patch("sqlite3.connect", traced):
                second = NativeIndex(str(source), config, FixtureEngine())
                self.assertEqual(first.build_id, second.build_id)
                self.assertTrue(second.search_structured("apple")["results"])
        writes = [s for s in statements if s.lstrip().upper().startswith(
            ("CREATE ", "ALTER ", "DROP ", "INSERT ", "UPDATE ", "DELETE ", "REPLACE "))]
        self.assertEqual(writes, [])


if __name__ == "__main__":
    unittest.main()
