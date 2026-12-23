import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "tiered_storage_test_package", ROOT / "services" / "retrieval" / "__init__.py",
    submodule_search_locations=[str(ROOT / "services" / "retrieval")])
package = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = package
spec.loader.exec_module(package)

from tiered_storage_test_package.lexical_cache import LexicalCache
from tiered_storage_test_package import storage_policy, tier_cache, lexical_cache, maintenance


class StorageRegressionTests(unittest.TestCase):
    def test_ram_hits_coalesce_snapshot_access_and_expired_snapshot_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            key = ("db", "owner", "hot", "build", "fts-v1")
            policy = {"storage": {"performance_dir": str(directory),
                                  "performance_cache_bytes": 1024 * 1024,
                                  "performance_cache_ttl": 40}}
            cache = LexicalCache()
            try:
                with (patch.object(storage_policy, "load_settings", return_value=policy),
                      patch.dict(tier_cache._TOUCH_DUE, clear=True)):
                    with cache.scoped_index(key, [(1, "hello")]) as db:
                        size = db.execute("PRAGMA page_count").fetchone()[0] * db.execute("PRAGMA page_size").fetchone()[0]
                        self.assertTrue(tier_cache.promote(key, db, size, 100))
                    path = directory / tier_cache._name(key)
                    old = tier_cache.time.time() - 20
                    os.utime(path, (old, old))
                    with patch.object(tier_cache.os, "utime", wraps=os.utime) as touched:
                        for _ in range(3):
                            with cache.scoped_index(key, []):
                                pass
                        self.assertEqual(touched.call_count, 1)
                    self.assertGreater(path.stat().st_mtime, old)
                    os.utime(path, (1, 1))
                    destination = sqlite3.connect(":memory:")
                    try:
                        self.assertFalse(tier_cache.load(key, destination))
                        with cache.scoped_index(key, []) as db:
                            self.assertTrue(tier_cache.promote(key, db, size, 100))
                        self.assertTrue(tier_cache.load(key, destination))
                        self.assertEqual(destination.execute("SELECT text FROM passages").fetchone()[0], "hello")
                    finally:
                        destination.close()
            finally:
                cache.clear()

    def test_retention_preserves_snapshot_pins_current_and_originals(self):
        def embed(model, texts, **kwargs):
            return {"identity": "revision", "data": [{"embedding": [1.0, 2.0]} for _ in texts]}

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "store.sqlite"
            store = package.RetrievalStore(path)
            try:
                store.db.execute("PRAGMA journal_mode=WAL")
                collection = store.create_collection("owner", "name")
                document = store.put_document("owner", collection, "source", ["first"])
                first = package.build_index(store, "owner", collection, embed, "model", len,
                                            max_tokens=30, model_revision="revision")
                store.pin_build("owner", collection, first)
                store.put_document("owner", collection, "source", ["second"], document)
                second = package.build_index(store, "owner", collection, embed, "model", len,
                                             max_tokens=30, model_revision="revision")
                store.put_document("owner", collection, "source", ["current"], document)
                current = package.build_index(store, "owner", collection, embed, "model", len,
                                              max_tokens=30, model_revision="revision")
                store.db.execute("""INSERT INTO chunk_payloads(owner,identity,digest,text,vector,dimensions)
                                 VALUES('owner','orphan',?,'orphan',?,1)""", (b"digest", b"1234"))
                reader = sqlite3.connect(path, isolation_level=None)
                try:
                    reader.execute("BEGIN")
                    self.assertEqual(reader.execute("SELECT count(*) FROM builds").fetchone()[0], 3)
                    result = maintenance.maintain_once(path, 1)
                    self.assertEqual(result, {"builds_deleted": 1, "orphan_payloads_deleted": 1})
                    self.assertEqual(reader.execute("SELECT count(*) FROM builds").fetchone()[0], 3)
                    reader.commit()
                    self.assertEqual(reader.execute("SELECT count(*) FROM builds").fetchone()[0], 2)
                finally:
                    reader.close()
                self.assertEqual({row[0] for row in store.db.execute("SELECT id FROM builds")}, {first, current})
                self.assertEqual(store.get_document("owner", collection, document)["pages"],
                                 [{"page": 1, "text": "current"}])
                self.assertEqual(store.get_collection("owner", collection)["active_build"], current)
                store.pin_build("owner", collection, first, False)
                self.assertEqual(maintenance.maintain_once(path, 1)["builds_deleted"], 1)
                self.assertEqual(maintenance.maintain_once(path, 1)["builds_deleted"], 0)
            finally:
                store.close()
            with self.assertRaisesRegex(ValueError, "unavailable"):
                maintenance.maintain_once(Path(tmp) / "missing" / "store.sqlite", 1)
            self.assertFalse((Path(tmp) / "missing").exists())

    def test_optional_maintenance_registration_on_store_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = {"storage": {"retention_interval_seconds": 10, "retention_batch_size": 3}}
            with patch.object(storage_policy, "load_settings", return_value=settings), \
                    patch.object(maintenance, "start") as start:
                store = package.RetrievalStore(Path(tmp) / "store.sqlite")
                store.close()
            start.assert_called_once_with(str(Path(tmp) / "store.sqlite"), 10, 3)

    def test_maintenance_worker_runs_and_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "db.sqlite"
            path.touch()
            ran = threading.Event()
            with patch.object(maintenance, "_WORKERS", {}), \
                    patch.object(maintenance, "_STOPPING", False), \
                    patch.object(maintenance, "maintain_once", side_effect=lambda *_: ran.set()), \
                    patch.object(tier_cache, "cleanup"):
                maintenance.start(path, 1, 2)
                maintenance.start(path, 1, 2)
                worker = next(iter(maintenance._WORKERS.values()))[1]
                try:
                    self.assertTrue(ran.wait(4))
                    self.assertEqual(len(maintenance._WORKERS), 1)
                finally:
                    maintenance.stop()
                self.assertFalse(worker.is_alive())
                self.assertEqual(maintenance._WORKERS, {})

    def test_filesystem_accounting_and_free_space_admission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            cache.mkdir()
            (cache / ("lexical-" + "a" * 64 + ".sqlite")).write_bytes(b"cache")
            settings = {"storage": {"temp_dir": str(root), "derived_media_dir": str(root),
                                    "performance_dir": str(cache), "performance_cache_bytes": 1000,
                                    "minimum_free_bytes": 10}, "quotas": {"temporary_bytes": 100}}
            with patch.object(storage_policy, "load_settings", return_value=settings):
                usage = storage_policy.filesystem_usage(root)
                self.assertEqual(usage["snapshot_observed_bytes"], 5)
                self.assertEqual(len(usage["devices"]), 1)
                self.assertEqual(usage["devices"][0]["snapshot_observed_bytes"], 5)
                with patch.object(storage_policy.shutil, "disk_usage", return_value=SimpleNamespace(free=14)):
                    with self.assertRaisesRegex(ValueError, "free-space"):
                        with storage_policy.reserve_temporary_bytes(5):
                            pass
                    with storage_policy.reserve_temporary_bytes(4):
                        self.assertEqual(storage_policy._TEMPORARY_IN_USE, 4)
                        storage_policy.check_free_space(root)
                        with patch.object(storage_policy.shutil, "disk_usage",
                                          return_value=SimpleNamespace(free=13)):
                            with self.assertRaisesRegex(ValueError, "free-space"):
                                storage_policy.check_free_space(root)
                self.assertEqual(storage_policy._TEMPORARY_IN_USE, 0)

    def test_database_usage_and_quota_rejection_roll_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "store.sqlite"
            store = package.RetrievalStore(path)
            try:
                store.db.execute("PRAGMA journal_mode=WAL")
                store.db.execute("CREATE TABLE retrieval_media_assets(source BLOB)")
                store.db.execute("INSERT INTO retrieval_media_assets VALUES(?)", (b"media",))
                usage = store.resource_usage()
                actual = sum(Path(str(path) + suffix).stat().st_size for suffix in
                             ("", "-wal", "-shm", "-journal") if Path(str(path) + suffix).exists())
                self.assertEqual(usage["database_observed_bytes"], actual)
                self.assertEqual(usage["embedded_media_logical_bytes"], 5)
                self.assertGreaterEqual(usage["database_precommit_estimate_bytes"], actual)
                device = next(item for item in usage["filesystems"]["devices"]
                              if any(root["kind"] == "database" for root in item["roots"]))
                self.assertEqual(device["database_observed_bytes"], actual)
                with patch.object(store, "projected_disk_usage", return_value=store.quotas["disk_bytes"] + 1):
                    with self.assertRaisesRegex(ValueError, "disk quota"):
                        store.create_collection("owner", "rejected")
                self.assertEqual(store.list_collections("owner"), [])
                with patch.object(storage_policy.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
                    with patch.object(storage_policy, "load_settings",
                                      return_value={"storage": {"minimum_free_bytes": 1}}):
                        with self.assertRaisesRegex(ValueError, "free-space"):
                            store.create_collection("owner", "rejected")
                self.assertEqual(store.list_collections("owner"), [])
            finally:
                store.close()

    def test_store_initialization_failure_closes_connection(self):
        from tiered_storage_test_package import payloads, storage
        connections = []
        connect = sqlite3.connect

        def track(*args, **kwargs):
            connection = connect(*args, **kwargs)
            connections.append(connection)
            return connection

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(storage.sqlite3, "connect", side_effect=track), \
                    patch.object(payloads, "migrate", side_effect=RuntimeError("migration failed")):
                with self.assertRaisesRegex(RuntimeError, "migration failed"):
                    package.RetrievalStore(Path(tmp) / "store.sqlite")
            with self.assertRaises(sqlite3.ProgrammingError):
                connections[0].execute("SELECT 1")

    def test_admission_recovers_after_process_exit_and_respects_live_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            lock = directory / ".lexical-cache-admission"
            with sqlite3.connect(lock, isolation_level=None) as held:
                held.execute("BEGIN IMMEDIATE")
                with tier_cache._writer(directory) as acquired:
                    self.assertFalse(acquired)
                held.rollback()
            held.close()
            code = ("import os, sqlite3, sys; "
                    "db=sqlite3.connect(sys.argv[1], isolation_level=None); "
                    "db.execute('BEGIN IMMEDIATE'); os._exit(0)")
            subprocess.run([sys.executable, "-c", code, str(lock)], check=True)
            with tier_cache._writer(directory) as acquired:
                self.assertTrue(acquired)
            (directory / ".lexical-cache.lock").touch()
            with tier_cache._writer(directory) as acquired:
                self.assertFalse(acquired)

    def test_cache_clear_and_exception_do_not_close_active_reader(self):
        cache = LexicalCache()
        with patch("tiered_storage_test_package.lexical_cache.ephemeral_cache_limits",
                   return_value=(1, 1024 * 1024, 60)):
            with cache.scoped_index(("db", "owner", "c", "b", "fts-v1"), [(1, "one")]) as db:
                cache.clear()
                self.assertEqual(db.execute("SELECT count(*) FROM passages").fetchone()[0], 1)
            self.assertEqual(cache.stats()["entries"], 0)
            with self.assertRaisesRegex(RuntimeError, "failed"):
                with cache.scoped_index(("db", "owner", "c", "b", "fts-v1"), [(1, "one")]):
                    raise RuntimeError("failed")
            self.assertEqual(cache.stats()["entries"], 0)

    def test_cleanup_only_removes_owned_expired_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache, stage = Path(tmp) / "cache", Path(tmp) / "stage"
            cache.mkdir()
            stage.mkdir()
            owned = stage / (tier_cache._stage_prefix(cache) + "abcdefgh.sqlite")
            foreign = stage / ".lexical-stage-foreign-abcdefgh.sqlite"
            for path in (owned, foreign):
                path.write_bytes(b"stage")
                os.utime(path, (1, 1))
            policy = {"storage": {"performance_dir": str(cache), "temp_dir": str(stage),
                                  "performance_cache_bytes": 1024, "performance_cache_ttl": 1}}
            with patch.object(storage_policy, "load_settings", return_value=policy):
                tier_cache.cleanup(dry_run=False)
            self.assertFalse(owned.exists())
            self.assertTrue(foreign.exists())

    def test_admission_evicts_only_inactive_snapshots_within_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            db = sqlite3.connect(":memory:")
            try:
                db.execute("CREATE VIRTUAL TABLE passages USING fts5(text)")
                db.execute("INSERT INTO passages VALUES('hello')")
                db.commit()
                size = db.execute("PRAGMA page_count").fetchone()[0] * db.execute("PRAGMA page_size").fetchone()[0]
                active_key = ("db", "owner", "active", "build", "fts-v1")
                old_key = ("db", "owner", "old", "build", "fts-v1")
                new_key = ("db", "owner", "new", "build", "fts-v1")
                active = directory / tier_cache._name(active_key)
                old = directory / tier_cache._name(old_key)
                for path in (active, old):
                    path.write_bytes(b"x" * size)
                    os.utime(path, (1, 1))
                policy = {"storage": {"performance_dir": str(directory),
                                      "performance_cache_bytes": size * 2,
                                      "cleanup_batch_size": 1}}
                with patch.object(storage_policy, "load_settings", return_value=policy):
                    with tier_cache.active(active_key):
                        self.assertTrue(tier_cache.promote(new_key, db, size, 100))
                self.assertTrue(active.exists())
                self.assertFalse(old.exists())
                self.assertTrue((directory / tier_cache._name(new_key)).exists())
            finally:
                db.close()

    def test_concurrent_store_initialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "store.sqlite"
            barrier = threading.Barrier(2)
            errors = []
            def open_store():
                try:
                    barrier.wait()
                    store = package.RetrievalStore(path)
                    store.close()
                except Exception as exc:
                    errors.append(exc)
            threads = [threading.Thread(target=open_store) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])

    def test_revision_payload_reuse_pinning_and_quotas(self):
        def embed(model, texts, **kwargs):
            return {"identity": "revision", "data": [
                {"embedding": [float(len(text)), 1.0]} for text in texts]}

        with tempfile.TemporaryDirectory() as tmp:
            store = package.RetrievalStore(Path(tmp) / "store.sqlite",
                                           {"chunks": 10, "retained_chunks": 10})
            collection = store.create_collection("owner", "test")
            doc = store.put_document("owner", collection, "source", ["one", "two", "three"])
            def build():
                return package.build_index(store, "owner", collection, embed, "model", len,
                                           max_tokens=30, model_revision="revision")
            first = build()
            store.pin_build("owner", collection, first)
            store.put_document("owner", collection, "source", ["one", "TWO", "three", "four"], doc)
            second = build()
            self.assertNotEqual(first, second)
            self.assertEqual(store.db.execute("SELECT count(*) FROM chunks").fetchone()[0], 7)
            self.assertEqual(store.db.execute("SELECT count(*) FROM chunk_payloads").fetchone()[0], 5)
            self.assertEqual(store.preview_cleanup_builds(
                "owner", collection, include_inactive_ready=True)["builds"], [])
            self.assertEqual(store.cleanup_builds("owner", collection, include_inactive_ready=True), 0)
            store.pin_build("owner", collection, first, False)
            self.assertEqual(len(store.preview_cleanup_builds(
                "owner", collection, include_inactive_ready=True)["builds"]), 1)
            self.assertEqual(store.cleanup_builds("owner", collection, include_inactive_ready=True), 1)
            self.assertEqual(store.db.execute("SELECT count(*) FROM chunk_payloads").fetchone()[0], 4)
            with store.transaction():
                with self.assertRaisesRegex(ValueError, "active vector quota"):
                    store.check_vector_quota("owner", 0, 7)
            other = store.create_collection("other", "test")
            store.put_document("other", other, "source", ["one"])
            package.build_index(store, "other", other, embed, "model", len, max_tokens=30,
                                model_revision="revision")
            self.assertEqual(store.db.execute("SELECT count(*) FROM chunk_payloads").fetchone()[0], 5)
            scopes = store.db.execute("SELECT count(DISTINCT owner) FROM chunk_payloads WHERE text='one'").fetchone()[0]
            self.assertEqual(scopes, 2)
            incompatible = store.create_collection("owner", "different-model")
            store.put_document("owner", incompatible, "source", ["one"])
            package.build_index(store, "owner", incompatible, embed, "different-model", len,
                                max_tokens=30, model_revision="revision")
            self.assertEqual(store.db.execute("SELECT count(*) FROM chunk_payloads").fetchone()[0], 6)
            store.close()

    def test_combined_vector_quota_in_both_orders(self):
        def embed(model, texts, **kwargs):
            return {"data": [{"embedding": [1.0, 2.0]} for _ in texts]}
        with tempfile.TemporaryDirectory() as tmp:
            store = package.RetrievalStore(Path(tmp) / "store.sqlite",
                                           {"chunks": 1, "retained_chunks": 10})
            store.db.execute("CREATE TABLE retrieval_media_assets(id TEXT, collection_id TEXT, manifest TEXT)")
            store.db.execute("CREATE TABLE retrieval_media_vectors(asset_id TEXT)")
            for owner, media_first in (("alice", True), ("bob", False)):
                collection = store.create_collection(owner, "test")
                store.put_document(owner, collection, "source", ["text"])
                asset = owner + "-asset"
                store.db.execute("INSERT INTO retrieval_media_assets VALUES(?,?,?)",
                                 (asset, collection, json.dumps({"bytes": 0})))
                def media_insert():
                    with store.transaction():
                        store.check_vector_quota(owner, 1, 1)
                        store.db.execute("INSERT INTO retrieval_media_vectors VALUES(?)", (asset,))
                def text_build():
                    package.build_index(store, owner, collection, embed, "model", len, max_tokens=10)
                if media_first:
                    media_insert()
                    with self.assertRaisesRegex(ValueError, "active vector quota"):
                        text_build()
                else:
                    text_build()
                    with self.assertRaisesRegex(ValueError, "active vector quota"):
                        media_insert()
            store.close()

    def test_explicit_tier_paths_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "missing")
            for setting, resolver in (("long_term_dir", storage_policy.resolve_storage),
                                      ("performance_dir", storage_policy.performance_directory),
                                      ("temp_dir", storage_policy.scratch_directory)):
                with patch.object(storage_policy, "load_settings",
                                  return_value={"storage": {setting: missing}}):
                    with self.assertRaisesRegex(ValueError, "unavailable"):
                        resolver()
            with patch.object(storage_policy, "load_settings",
                              return_value={"storage": {"long_term_dir": tmp}}):
                self.assertEqual(storage_policy.resolve_storage(), Path(tmp).resolve())
            with patch.object(storage_policy, "load_settings",
                              return_value={"storage": {"long_term_dir": tmp, "performance_dir": tmp}}):
                with self.assertRaisesRegex(ValueError, "overlap"):
                    storage_policy.performance_directory()
            with patch.object(storage_policy, "load_settings", return_value={"storage": {}}), \
                    patch.dict(os.environ, {"COMFYUI_LLMCLIENT_RETRIEVAL_DIR": missing}):
                with self.assertRaisesRegex(ValueError, "unavailable"):
                    storage_policy.resolve_storage()

    def test_search_promotes_and_reuses_snapshot_without_warm_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dbdir, cachedir, staging = (base / part for part in ("db", "cache", "stage"))
            for path in (dbdir, cachedir, staging):
                path.mkdir()
            store = package.RetrievalStore(dbdir / "index.sqlite", {"chunks": 1000, "retained_chunks": 1000})
            collection = store.create_collection("private-owner", "test")
            store.put_document("private-owner", collection, "source",
                               ["apple passage %d" % i for i in range(300)])
            package.build_index(store, "private-owner", collection,
                                lambda model, texts, **kw: {"data": [
                                    {"embedding": [1.0, 2.0]} for text in texts]},
                                "model", len, max_tokens=100)
            settings = {"storage": {"performance_dir": str(cachedir), "temp_dir": str(staging),
                                    "performance_cache_bytes": 1024 * 1024, "performance_cache_ttl": 60}}
            original = tier_cache.promote
            lexical_cache._CACHE.clear()
            with patch.object(storage_policy, "load_settings", return_value=settings), \
                    patch.object(tier_cache, "promote",
                                 side_effect=lambda key, db, size, seconds: original(key, db, size, 100)):
                for _ in range(2):
                    self.assertTrue(package.search(store, "private-owner", collection, "apple", mode="lexical"))
                self.assertEqual(list(cachedir.glob("*.sqlite")), [])
                self.assertTrue(package.search(store, "private-owner", collection, "apple", mode="lexical"))
                snapshot, = cachedir.glob("*.sqlite")
                self.assertNotIn("private", snapshot.name)
                self.assertEqual(list(staging.iterdir()), [])
                before = snapshot.stat().st_mtime_ns
                self.assertTrue(package.search(store, "private-owner", collection, "apple", mode="lexical"))
                self.assertEqual(snapshot.stat().st_mtime_ns, before)
                lexical_cache._CACHE.clear()
                hits = lexical_cache.stats()["snapshot_hits"]
                self.assertTrue(package.search(store, "private-owner", collection, "apple", mode="lexical"))
                self.assertEqual(lexical_cache.stats()["snapshot_hits"], hits + 1)
                self.assertEqual(snapshot.stat().st_mtime_ns, before)
                os.utime(snapshot, (1, 1))
                key = (str((dbdir / "index.sqlite").resolve()).lower() if os.name == "nt"
                       else str((dbdir / "index.sqlite").resolve()), "private-owner", collection,
                       store.get_collection("private-owner", collection)["active_build"], "fts-v1")
                with tier_cache.active(key):
                    self.assertEqual(tier_cache.cleanup()["candidates"], [])
                self.assertEqual(len(tier_cache.cleanup()["candidates"]), 1)
                self.assertTrue(snapshot.exists())
                self.assertEqual(tier_cache.cleanup(dry_run=False)["deleted"], 1)
                self.assertFalse(snapshot.exists())
            lexical_cache._CACHE.clear()
            store.close()

    def test_snapshot_limits_and_staging_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            cache.mkdir()
            policy = {"storage": {"performance_dir": str(cache), "performance_cache_bytes": 1,
                                  "minimum_free_bytes": 10**20}}
            with patch.object(storage_policy, "load_settings", return_value=policy):
                db = sqlite3.connect(":memory:")
                db.execute("CREATE VIRTUAL TABLE passages USING fts5(text)")
                db.execute("INSERT INTO passages VALUES('test')")
                db.commit()
                self.assertFalse(tier_cache.promote(("db", "owner", "collection", "build", "fts-v1"),
                                                    db, 100, 10))
                self.assertEqual(list(cache.glob("lexical-*.sqlite")), [])
                policy["storage"]["performance_cache_bytes"] = 1024 * 1024
                self.assertFalse(tier_cache.promote(("db", "owner", "collection", "build", "fts-v1"),
                                                    db, 1024 * 1024, 10))
                self.assertEqual(list(cache.glob("lexical-*.sqlite")), [])
                db.close()
            policy["storage"]["cleanup_batch_size"] = 0
            with patch.object(storage_policy, "load_settings", return_value=policy):
                with self.assertRaisesRegex(ValueError, "limit"):
                    storage_policy.performance_cache_policy()

    def test_snapshot_cleanup_batch_and_corrupt_snapshot_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            cache.mkdir()
            policy = {"storage": {"performance_dir": str(cache), "performance_cache_bytes": 1024 * 1024,
                                  "performance_cache_ttl": 1, "cleanup_batch_size": 1}}
            with patch.object(storage_policy, "load_settings", return_value=policy):
                for digit in ("1", "2"):
                    file = cache / ("lexical-" + digit * 64 + ".sqlite")
                    file.write_bytes(b"corrupt")
                    os.utime(file, (1, 1))
                preview = tier_cache.cleanup()
                self.assertEqual(len(preview["candidates"]), 1)
                self.assertTrue(preview["truncated"])
                self.assertEqual(len(list(cache.iterdir())), 2)
                self.assertEqual(tier_cache.cleanup(dry_run=False)["deleted"], 1)
                key = ("db", "owner", "collection", "build", "fts-v1")
                corrupt = cache / tier_cache._name(key)
                corrupt.write_bytes(b"invalid")
                dest = sqlite3.connect(":memory:")
                try:
                    self.assertFalse(tier_cache.load(key, dest))
                finally:
                    dest.close()

    def test_failed_promotion_leaves_no_partial_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            stage = Path(tmp) / "stage"
            cache.mkdir()
            stage.mkdir()
            policy = {"storage": {"performance_dir": str(cache), "temp_dir": str(stage),
                                  "performance_cache_bytes": 1024 * 1024}}
            db = sqlite3.connect(":memory:")
            db.execute("CREATE VIRTUAL TABLE passages USING fts5(text)")
            db.execute("INSERT INTO passages VALUES('test')")
            db.commit()
            size = db.execute("PRAGMA page_count").fetchone()[0] * db.execute("PRAGMA page_size").fetchone()[0]
            try:
                with patch.object(storage_policy, "load_settings", return_value=policy):
                    key = ("db", "owner", "collection", "build", "fts-v1")
                    self.assertFalse(tier_cache.promote(key, db, size, 1e-12))
                    policy["quotas"] = {"temporary_bytes": size - 1}
                    self.assertFalse(tier_cache.promote(key, db, size, 100))
                    self.assertEqual(storage_policy._TEMPORARY_IN_USE, 0)
                    del policy["quotas"]
                    with patch.object(tier_cache.os, "replace", side_effect=OSError("injected")):
                        with self.assertRaisesRegex(OSError, "injected"):
                            tier_cache.promote(key, db, size, 100)
                    self.assertEqual(list(cache.glob("lexical-*.sqlite")), [])
                    self.assertEqual(list(stage.iterdir()), [])
            finally:
                db.close()

    def test_failed_payload_migration_rolls_back_legacy_rows(self):
        from tiered_storage_test_package import payloads
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "store.sqlite"
            store = package.RetrievalStore(path)
            collection = store.create_collection("owner", "test")
            store.put_document("owner", collection, "source", ["preserve me"])
            package.build_index(store, "owner", collection,
                                lambda model, texts, **kw: {"data": [
                                    {"embedding": [1.0, 2.0]} for text in texts]},
                                "model", len, max_tokens=30)
            store.db.execute("CREATE TABLE old_chunks AS SELECT * FROM chunks")
            store.db.execute("DROP VIEW chunks")
            store.db.execute("DROP TABLE build_pins")
            store.db.execute("DROP TABLE chunk_membership")
            store.db.execute("DROP TABLE chunk_payloads")
            store.db.execute("ALTER TABLE old_chunks RENAME TO chunks")
            store.db.execute("PRAGMA user_version=5")
            store.close()
            with patch.object(payloads, "payload_id", side_effect=RuntimeError("injected")):
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    package.RetrievalStore(path)
            db = sqlite3.connect(path)
            try:
                self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 5)
                self.assertEqual(db.execute("SELECT text FROM chunks").fetchone()[0], "preserve me")
                self.assertIsNone(db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='chunk_payloads'").fetchone())
            finally:
                db.close()
            barrier = threading.Barrier(2)
            results = []
            def migrate():
                try:
                    barrier.wait()
                    instance = package.RetrievalStore(path)
                    try:
                        results.append(instance.db.execute("SELECT text FROM chunks").fetchone()[0])
                    finally:
                        instance.close()
                except Exception as exc:
                    results.append(exc)
            threads = [threading.Thread(target=migrate) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(results, ["preserve me", "preserve me"])

    def test_cleanup_preview_and_deletion_are_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = package.RetrievalStore(Path(tmp) / "store.sqlite")
            collection = store.create_collection("owner", "test")
            for ident in ("failed-a", "failed-b"):
                store.db.execute("""INSERT INTO builds(id,collection_id,revision,identity,state)
                                    VALUES(?,?,0,'test','failed')""", (ident, collection))
            preview = store.preview_cleanup_builds("owner", collection, limit=1)
            self.assertEqual(len(preview["builds"]), 1)
            self.assertTrue(preview["truncated"])
            self.assertEqual(store.cleanup_builds("owner", collection, limit=1), 1)
            self.assertEqual(len(store.list_builds("owner", collection)), 1)
            store.close()

    def test_concurrent_text_and_media_source_quota(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "store.sqlite"
            store = package.RetrievalStore(path, {"documents": 1, "bytes": 20})
            collection = store.create_collection("owner", "test")
            store.db.execute("CREATE TABLE retrieval_media_assets(collection_id TEXT, manifest TEXT)")
            store.close()
            barrier = threading.Barrier(2)
            outcomes = []

            def insert(media):
                instance = package.RetrievalStore(path, {"documents": 1, "bytes": 20})
                try:
                    barrier.wait()
                    if media:
                        with instance.transaction():
                            instance.check_source_quota("owner", 1, 4)
                            instance.db.execute("INSERT INTO retrieval_media_assets VALUES(?,?)",
                                                (collection, json.dumps({"bytes": 4})))
                    else:
                        instance.put_document("owner", collection, "source", ["text"])
                    outcomes.append("inserted")
                except ValueError:
                    outcomes.append("quota")
                finally:
                    instance.close()

            threads = [threading.Thread(target=insert, args=(media,)) for media in (False, True)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertCountEqual(outcomes, ["inserted", "quota"])
            store = package.RetrievalStore(path)
            self.assertEqual(store.source_usage("owner"), (1, 4))
            store.close()

    def test_shared_connection_writers_serialize_quota(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = package.RetrievalStore(Path(tmp) / "store.sqlite", {"documents": 1},
                                           check_same_thread=False)
            collection = store.create_collection("owner", "test")
            barrier = threading.Barrier(2)
            outcomes = []
            def insert():
                barrier.wait()
                try:
                    store.put_document("owner", collection, "source", ["text"])
                    outcomes.append("inserted")
                except ValueError:
                    outcomes.append("quota")
            threads = [threading.Thread(target=insert) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertCountEqual(outcomes, ["inserted", "quota"])
            store.close()

    def test_combined_quota_and_retirement_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "store.sqlite"
            store = package.RetrievalStore(path, {"documents": 2, "bytes": 5})
            collection = store.create_collection("owner", "test")
            store.db.execute("CREATE TABLE retrieval_media_assets(collection_id TEXT, manifest TEXT)")
            store.db.execute("INSERT INTO retrieval_media_assets VALUES(?,?)",
                             (collection, json.dumps({"bytes": 3})))
            with self.assertRaisesRegex(ValueError, "quota"):
                store.put_document("owner", collection, "source", ["abc"])
            store.put_document("owner", collection, "source", ["ab"])
            package.build_index(store, "owner", collection,
                                lambda model, texts, **kw: {"data": [
                                    {"embedding": [1.0, 2.0]} for text in texts]},
                                "model", len, max_tokens=10)
            with store.transaction():
                with self.assertRaisesRegex(ValueError, "quota"):
                    store.check_source_quota("owner", 1, 0)
            with self.assertRaisesRegex(RuntimeError, "transaction"):
                store.check_source_quota("owner", 1, 1)
            store.db.execute("CREATE TABLE old_chunks AS SELECT * FROM chunks")
            store.db.execute("DROP VIEW chunks")
            store.db.execute("DROP TABLE build_pins")
            store.db.execute("DROP TABLE chunk_membership")
            store.db.execute("DROP TABLE chunk_payloads")
            store.db.execute("ALTER TABLE old_chunks RENAME TO chunks")
            store.db.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(text)")
            store.db.execute("PRAGMA user_version=4")
            store.close()
            store = package.RetrievalStore(path)
            self.assertEqual(store.db.execute("PRAGMA user_version").fetchone()[0], 6)
            self.assertIsNone(store.db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='chunks_fts'").fetchone())
            self.assertEqual(store.source_usage("owner"), (2, 5))
            self.assertEqual(store.db.execute("SELECT text FROM chunks").fetchone()[0], "ab")
            self.assertTrue(package.search(store, "owner", collection, "ab", mode="lexical"))
            store.close()

    def test_lexical_cache_scoping_eviction_and_oversize(self):
        cache = LexicalCache()
        with patch("tiered_storage_test_package.lexical_cache.ephemeral_cache_limits",
                   return_value=(1, 1024 * 1024, 60)):
            with cache.scoped_index(("db", "owner", "build"), [(1, "apple")]) as db:
                first = db
            with cache.scoped_index(("db", "owner", "build"), []) as db:
                self.assertIs(db, first)
                self.assertEqual(db.execute(
                    "SELECT rowid FROM passages WHERE passages MATCH 'apple'").fetchone()[0], 1)
            with cache.scoped_index(("db", "other", "build"), [(2, "pear")]) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM passages").fetchone()[0], 1)
            with self.assertRaises(sqlite3.ProgrammingError):
                first.execute("SELECT 1")
            self.assertEqual(cache.stats()["hits"], 1)
            self.assertEqual(cache.stats()["misses"], 2)
            self.assertEqual(cache.stats()["evictions"], 1)
        with patch("tiered_storage_test_package.lexical_cache.ephemeral_cache_limits",
                   return_value=(1, 1, 60)):
            with cache.scoped_index(("db", "owner", "large"), [(3, "text")]) as db:
                transient = db
            with self.assertRaises(sqlite3.ProgrammingError):
                transient.execute("SELECT 1")
            self.assertEqual(cache.stats()["entries"], 0)
        cache.clear()

    def test_lexical_cache_ttl_and_byte_eviction(self):
        cache = LexicalCache()
        with patch("tiered_storage_test_package.lexical_cache.time.monotonic") as clock:
            clock.return_value = 10
            with patch("tiered_storage_test_package.lexical_cache.ephemeral_cache_limits",
                       return_value=(4, 1024 * 1024, 5)):
                with cache.scoped_index(("a",), [(1, "apple")]):
                    pass
                size = cache.stats()["retained_bytes"]
                with patch("tiered_storage_test_package.lexical_cache.ephemeral_cache_limits",
                           return_value=(4, size, 5)):
                    with cache.scoped_index(("b",), [(2, "pear")]):
                        pass
                    self.assertEqual(cache.stats()["entries"], 1)
                clock.return_value = 16
                self.assertEqual(cache.stats()["entries"], 0)
                self.assertEqual(cache.stats()["evictions"], 2)


if __name__ == "__main__":
    unittest.main()
