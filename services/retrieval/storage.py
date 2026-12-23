"""SQLite persistence for retrieval. All public operations require an owner."""
import json
import hashlib
import itertools
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


SCHEMA_VERSION = 6
DEFAULT_QUOTAS = {"collections": 100, "documents": 500, "bytes": 100 * 1024 * 1024,
                  "chunks": 10000, "retained_chunks": 30000, "revisions": 1000,
                  "temporary_bytes": 512 * 1024 * 1024, "indexing_concurrency": 16,
                  "disk_bytes": 512 * 1024 * 1024}


class RetrievalStore:
    def __init__(self, path, quotas=None, *, check_same_thread=True):
        self.db = None
        try:
            self._initialize(path, quotas, check_same_thread=check_same_thread)
        except BaseException:
            if self.db is not None:
                self.db.close()
            raise

    def _initialize(self, path, quotas=None, *, check_same_thread=True):
        self.path = str(path)
        self.quotas = dict(DEFAULT_QUOTAS)
        from .settings import load_settings
        configured = load_settings()["quotas"]
        if set(configured) - set(self.quotas):
            raise ValueError("unknown quota")
        self.quotas.update(configured)
        if quotas:
            if set(quotas) - set(self.quotas):
                raise ValueError("unknown quota")
            self.quotas.update(quotas)
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in self.quotas.values()):
            raise ValueError("invalid quota")
        if self.quotas["indexing_concurrency"] < 1:
            raise ValueError("invalid quota")
        self.db = sqlite3.connect(self.path, timeout=30, isolation_level=None,
                                  check_same_thread=check_same_thread)
        self.db.row_factory = sqlite3.Row
        self._savepoints = itertools.count()
        self._transaction_lock = threading.RLock()
        self.db.execute("PRAGMA foreign_keys=ON")
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1, 2, 3, 4, 5, SCHEMA_VERSION):
            self.db.close()
            raise ValueError("unsupported retrieval schema version")
        page_size = self.db.execute("PRAGMA page_size").fetchone()[0]
        # Reserve half for rollback/WAL overhead. SQLite's cap covers only the
        # main file, not temporary journal growth or filesystem allocation.
        pages = self.quotas["disk_bytes"] // (2 * page_size)
        if pages < 1 or self.db.execute("PRAGMA page_count").fetchone()[0] > pages:
            self.db.close()
            raise ValueError("retrieval disk quota too small")
        self.db.execute("PRAGMA max_page_count=%d" % pages)
        self.db.execute("PRAGMA journal_size_limit=0")
        try:
            schema = """
        CREATE TABLE IF NOT EXISTS collections(
          id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL,
          revision INTEGER NOT NULL DEFAULT 0, active_build TEXT);
        CREATE INDEX IF NOT EXISTS collection_owner ON collections(owner);
        CREATE TABLE IF NOT EXISTS documents(
          id TEXT PRIMARY KEY, collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
          source TEXT NOT NULL, pages TEXT NOT NULL, bytes INTEGER NOT NULL);
        CREATE INDEX IF NOT EXISTS document_collection ON documents(collection_id);
        CREATE TABLE IF NOT EXISTS builds(
          id TEXT PRIMARY KEY, collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
          revision INTEGER NOT NULL, identity TEXT NOT NULL, state TEXT NOT NULL,
          lease TEXT, expires REAL, checkpoint INTEGER NOT NULL DEFAULT 0,
          fingerprint TEXT);
        CREATE INDEX IF NOT EXISTS builds_collection ON builds(collection_id);
        CREATE TABLE IF NOT EXISTS chunks(
          id INTEGER PRIMARY KEY, build_id TEXT NOT NULL REFERENCES builds(id) ON DELETE CASCADE,
          document_id TEXT NOT NULL, ordinal INTEGER NOT NULL, source TEXT NOT NULL,
          page INTEGER NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
          text TEXT NOT NULL, vector BLOB NOT NULL, dimensions INTEGER NOT NULL,
          UNIQUE(build_id, ordinal));
        CREATE INDEX IF NOT EXISTS chunks_build ON chunks(build_id, ordinal);
        CREATE INDEX IF NOT EXISTS chunks_reuse ON chunks(build_id, document_id, page, start, end);
        """
            if version == 0:
                with self.transaction():
                    if self.db.execute("PRAGMA user_version").fetchone()[0] == 0:
                        for statement in schema.split(";"):
                            if statement.strip():
                                self.db.execute(statement)
        except sqlite3.OperationalError as exc:
            self.db.close()
            if "fts5" in str(exc).lower():
                raise RuntimeError("SQLite FTS5 capability is required") from exc
            raise
        if version < 2:
            with self.transaction():
                if self.db.execute("PRAGMA user_version").fetchone()[0] < 2:
                    for sql in (
                        "ALTER TABLE documents ADD COLUMN revision INTEGER NOT NULL DEFAULT 1",
                        "ALTER TABLE documents ADD COLUMN content_hash TEXT NOT NULL DEFAULT ''",
                        "ALTER TABLE builds ADD COLUMN total INTEGER NOT NULL DEFAULT 0",
                        "ALTER TABLE builds ADD COLUMN error TEXT",
                        "ALTER TABLE chunks ADD COLUMN document_revision INTEGER NOT NULL DEFAULT 1",
                        "ALTER TABLE chunks ADD COLUMN passage_id TEXT NOT NULL DEFAULT ''",
                        "ALTER TABLE chunks ADD COLUMN section TEXT NOT NULL DEFAULT ''",
                    ):
                        self.db.execute(sql)
                    for row in self.db.execute("SELECT id,pages FROM documents").fetchall():
                        digest = hashlib.sha256(row["pages"].encode("utf-8")).hexdigest()
                        self.db.execute("UPDATE documents SET content_hash=? WHERE id=?", (digest, row["id"]))
                    self.db.execute("PRAGMA user_version=2")
        if version < 3:
            with self.transaction():
                if self.db.execute("PRAGMA user_version").fetchone()[0] < 3:
                    self.db.execute("ALTER TABLE chunks ADD COLUMN section_id TEXT NOT NULL DEFAULT ''")
                    self.db.execute("UPDATE collections SET active_build=NULL")
                    self.db.execute("PRAGMA user_version=3")
        if version < 4:
            with self.transaction():
                if self.db.execute("PRAGMA user_version").fetchone()[0] < 4:
                    self.db.execute("ALTER TABLE collections ADD COLUMN extraction_coverage TEXT NOT NULL DEFAULT ''")
                    self.db.execute("PRAGMA user_version=4")
        if version < 5:
            with self.transaction():
                if self.db.execute("PRAGMA user_version").fetchone()[0] < 5:
                    self.db.execute("DROP TRIGGER IF EXISTS chunk_fts_delete")
                    self.db.execute("DROP TABLE IF EXISTS chunks_fts")
                    self.db.execute("PRAGMA user_version=5")
        if version < 6:
            from .payloads import migrate
            try:
                migrate(self)
            except BaseException:
                self.db.close()
                raise
        from .storage_policy import retention_policy
        interval, batch = retention_policy()
        if interval and self.path != ":memory:":
            from .maintenance import start
            start(self.path, interval, batch)

    @contextmanager
    def transaction(self):
        with self._transaction_lock:
            nested = self.db.in_transaction
            savepoint = "retrieval_%d" % next(self._savepoints) if nested else None
            self.db.execute("SAVEPOINT " + savepoint if nested else "BEGIN IMMEDIATE")
            try:
                yield
                if self.projected_disk_usage() > self.quotas["disk_bytes"]:
                    raise ValueError("retrieval disk quota exceeded")
                if self.path != ":memory:":
                    from .storage_policy import check_free_space
                    check_free_space(Path(self.path).absolute().parent)
                if nested:
                    self.db.execute("RELEASE SAVEPOINT " + savepoint)
                else:
                    self.db.commit()
            except BaseException:
                if nested and self.db.in_transaction:
                    self.db.execute("ROLLBACK TO SAVEPOINT " + savepoint)
                    self.db.execute("RELEASE SAVEPOINT " + savepoint)
                elif not nested:
                    self.db.rollback()
                raise

    def disk_usage(self):
        if self.path == ":memory:":
            return self.db.execute("PRAGMA page_count").fetchone()[0] * self.db.execute("PRAGMA page_size").fetchone()[0]
        total = 0
        for suffix in ("", "-wal", "-shm", "-journal"):
            try:
                total += os.path.getsize(self.path + suffix)
            except FileNotFoundError:
                pass
        return total

    def projected_disk_usage(self):
        """Conservative main-page estimate plus observed sidecars before commit."""
        pages = (self.db.execute("PRAGMA page_count").fetchone()[0]
                 * self.db.execute("PRAGMA page_size").fetchone()[0])
        if self.path == ":memory:":
            return pages
        sidecars = 0
        for suffix in ("-wal", "-shm", "-journal"):
            try:
                sidecars += os.path.getsize(self.path + suffix)
            except FileNotFoundError:
                pass
        return max(self.disk_usage(), pages + sidecars)

    def resource_usage(self):
        """Report observed database/filesystem bytes separately from logical estimates."""
        from .storage_policy import filesystem_usage
        page_bytes = (self.db.execute("PRAGMA page_count").fetchone()[0]
                      * self.db.execute("PRAGMA page_size").fetchone()[0])
        media_blob_bytes = 0
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='retrieval_media_assets'").fetchone():
            media_blob_bytes = self.db.execute(
                "SELECT coalesce(sum(length(source)),0) FROM retrieval_media_assets").fetchone()[0]
        document_bytes = self.db.execute("SELECT coalesce(sum(bytes),0) FROM documents").fetchone()[0]
        root = None if self.path == ":memory:" else Path(self.path).absolute().parent
        observed = self.disk_usage()
        filesystems = filesystem_usage(root)
        for device in filesystems["devices"]:
            if any(item["kind"] == "database" for item in device["roots"]):
                device["database_observed_bytes"] = observed
                device["database_page_estimate_bytes"] = page_bytes
        return {"database_observed_bytes": observed,
                "database_page_estimate_bytes": page_bytes,
                "database_precommit_estimate_bytes": self.projected_disk_usage(),
                "embedded_media_logical_bytes": media_blob_bytes,
                "document_logical_bytes": document_bytes,
                "filesystems": filesystems}

    def close(self):
        self.db.close()

    def _collection(self, owner, collection_id):
        row = self.db.execute("SELECT * FROM collections WHERE owner=? AND id=?",
                              (owner, collection_id)).fetchone()
        if row is None:
            raise KeyError("collection not found")
        return row

    def create_collection(self, owner, name):
        if not owner or not isinstance(owner, str) or not isinstance(name, str):
            raise ValueError("owner and name required")
        with self.transaction():
            count = self.db.execute("SELECT count(*) FROM collections WHERE owner=?", (owner,)).fetchone()[0]
            if count >= self.quotas["collections"]:
                raise ValueError("collection quota exceeded")
            ident = uuid.uuid4().hex
            self.db.execute("INSERT INTO collections(id,owner,name) VALUES(?,?,?)", (ident, owner, name))
        return ident

    def list_collections(self, owner):
        return [dict(r) for r in self.db.execute(
            "SELECT id,name,revision,active_build FROM collections WHERE owner=? ORDER BY id", (owner,))]

    def get_collection(self, owner, collection_id):
        return dict(self._collection(owner, collection_id))

    def delete_collection(self, owner, collection_id):
        with self.transaction():
            self._collection(owner, collection_id)
            self.db.execute("DELETE FROM collections WHERE owner=? AND id=?", (owner, collection_id))

    def put_document(self, owner, collection_id, source, pages, document_id=None):
        if not isinstance(source, str) or not source or not isinstance(pages, list):
            raise ValueError("invalid document")
        normalized = []
        for i, item in enumerate(pages, 1):
            page = {"page": i, "text": item} if isinstance(item, str) else item
            if not isinstance(page, dict) or not isinstance(page.get("text"), str) or not isinstance(page.get("page"), int):
                raise ValueError("invalid page")
            normalized.append({"page": page["page"], "text": page["text"]})
        encoded = json.dumps(normalized, ensure_ascii=False)
        digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        size = sum(len(p["text"].encode("utf-8")) for p in normalized)
        with self.transaction():
            self._collection(owner, collection_id)
            old = None
            if document_id:
                old = self.db.execute("SELECT * FROM documents WHERE id=? AND collection_id=?",
                                      (document_id, collection_id)).fetchone()
                if old is None:
                    raise KeyError("document not found")
                if old["source"] == source and old["pages"] == encoded:
                    return document_id
            self.check_source_quota(owner, int(old is None), size - (old["bytes"] if old else 0))
            ident = document_id or uuid.uuid4().hex
            if old:
                self.db.execute("UPDATE documents SET source=?,pages=?,bytes=?,content_hash=?,revision=revision+1 WHERE id=?", (source, encoded, size, digest, ident))
            else:
                self.db.execute("INSERT INTO documents(id,collection_id,source,pages,bytes,content_hash) VALUES(?,?,?,?,?,?)", (ident, collection_id, source, encoded, size, digest))
            self.db.execute("UPDATE collections SET revision=revision+1 WHERE id=?", (collection_id,))
        return ident

    def source_usage(self, owner):
        """Combined logical source quota, independent of insertion order."""
        count, total = self.db.execute("""SELECT count(*),coalesce(sum(d.bytes),0)
            FROM documents d JOIN collections c ON c.id=d.collection_id WHERE c.owner=?""",
            (owner,)).fetchone()
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='retrieval_media_assets'").fetchone():
            for row in self.db.execute("""SELECT a.manifest FROM retrieval_media_assets a
                JOIN collections c ON c.id=a.collection_id WHERE c.owner=?""", (owner,)):
                count += 1
                total += json.loads(row["manifest"])["bytes"]
        return count, total

    def check_source_quota(self, owner, count_delta, bytes_delta):
        """Check combined source deltas under the caller's write transaction."""
        if not self.db.in_transaction:
            raise RuntimeError("source quota check requires a write transaction")
        if type(count_delta) is not int or type(bytes_delta) is not int:
            raise ValueError("invalid source quota delta")
        count, total = self.source_usage(owner)
        if count + count_delta > self.quotas["documents"] or total + bytes_delta > self.quotas["bytes"]:
            raise ValueError("document quota exceeded")

    def check_vector_quota(self, owner, retained_delta, active_delta=0):
        """Check logical text and media vector deltas under a write transaction."""
        if not self.db.in_transaction:
            raise RuntimeError("vector quota check requires a write transaction")
        if type(retained_delta) is not int or type(active_delta) is not int:
            raise ValueError("invalid vector quota delta")
        retained, active = self.db.execute("""SELECT count(*),
            coalesce(sum(CASE WHEN c.active_build=b.id THEN 1 ELSE 0 END),0)
            FROM chunk_membership m JOIN builds b ON b.id=m.build_id
            JOIN collections c ON c.id=b.collection_id WHERE c.owner=?""", (owner,)).fetchone()
        media = 0
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='retrieval_media_vectors'").fetchone():
            media = self.db.execute("""SELECT count(*) FROM retrieval_media_vectors v
                JOIN retrieval_media_assets a ON a.id=v.asset_id
                JOIN collections c ON c.id=a.collection_id WHERE c.owner=?""", (owner,)).fetchone()[0]
        if retained + media + retained_delta > self.quotas["retained_chunks"]:
            raise ValueError("retained chunk quota exceeded (text and media vectors); run explicit cleanup")
        if active + media + active_delta > self.quotas["chunks"]:
            raise ValueError("active vector quota exceeded")

    def media_document_ids(self, owner, collection_id):
        self._collection(owner, collection_id)
        result = set()
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='retrieval_media_assets'").fetchone():
            for row in self.db.execute(
                    "SELECT document_id,manifest FROM retrieval_media_assets WHERE collection_id=?", (collection_id,)):
                if row["document_id"]:
                    result.add(row["document_id"])
                result.update(item["document_id"] for item in json.loads(row["manifest"])["derivatives"]
                              if item.get("document_id"))
        return result

    def list_documents(self, owner, collection_id):
        self._collection(owner, collection_id)
        rows = self.db.execute("SELECT * FROM documents WHERE collection_id=? ORDER BY id", (collection_id,))
        return [dict(r, pages=json.loads(r["pages"])) for r in rows]

    def get_document(self, owner, collection_id, document_id):
        for item in self.list_documents(owner, collection_id):
            if item["id"] == document_id:
                return item
        raise KeyError("document not found")

    def delete_document(self, owner, collection_id, document_id):
        with self.transaction():
            self._collection(owner, collection_id)
            cur = self.db.execute("DELETE FROM documents WHERE collection_id=? AND id=?", (collection_id, document_id))
            if not cur.rowcount:
                raise KeyError("document not found")
            self.db.execute("UPDATE collections SET revision=revision+1 WHERE id=?", (collection_id,))

    def get_build(self, owner, collection_id, build_id):
        self._collection(owner, collection_id)
        row = self.db.execute("""SELECT id,revision,state,checkpoint,total,error,fingerprint
                               FROM builds WHERE id=? AND collection_id=?""",
                              (build_id, collection_id)).fetchone()
        if row is None:
            raise KeyError("build not found")
        return self._build_status(row)

    @staticmethod
    def _build_status(row):
        result = dict(row)
        result["coverage"] = {"indexed_chunks": result["checkpoint"],
                              "total_chunks": result["total"],
                              "complete": result["state"] == "ready" and result["checkpoint"] == result["total"]}
        return result

    def list_builds(self, owner, collection_id):
        self._collection(owner, collection_id)
        return [self._build_status(row) for row in self.db.execute("""SELECT id,revision,state,checkpoint,total,error,fingerprint
                          FROM builds WHERE collection_id=? ORDER BY rowid DESC""", (collection_id,))]

    def cleanup_builds(self, owner, collection_id, *, include_inactive_ready=False, limit=1000):
        """Explicitly delete inactive checkpoints and optionally inactive ready builds."""
        if type(include_inactive_ready) is not bool or type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("invalid cleanup option")
        with self.transaction():
            self._collection(owner, collection_id)
            cur = self.db.execute("""DELETE FROM builds WHERE id IN (SELECT id FROM builds WHERE collection_id=?
                AND id != coalesce((SELECT active_build FROM collections WHERE id=?), '')
                AND NOT EXISTS (SELECT 1 FROM build_pins WHERE build_id=builds.id)
                AND (state IN ('failed','cancelled') OR (state='building' AND expires<=?)
                     OR (? AND state='ready')) ORDER BY rowid LIMIT ?)""",
                                   (collection_id, collection_id, time.time(), include_inactive_ready, limit))
            return cur.rowcount

    def pin_build(self, owner, collection_id, build_id, pinned=True):
        if type(pinned) is not bool:
            raise ValueError("invalid pin option")
        with self.transaction():
            self._collection(owner, collection_id)
            row = self.db.execute("SELECT state FROM builds WHERE id=? AND collection_id=?",
                                  (build_id, collection_id)).fetchone()
            if row is None:
                raise KeyError("build not found")
            if pinned:
                if row["state"] != "ready":
                    raise ValueError("only ready builds can be pinned")
                self.db.execute("INSERT OR IGNORE INTO build_pins(build_id) VALUES(?)", (build_id,))
            else:
                self.db.execute("DELETE FROM build_pins WHERE build_id=?", (build_id,))

    def preview_cleanup_builds(self, owner, collection_id, *, include_inactive_ready=False, limit=100):
        if type(include_inactive_ready) is not bool or type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("invalid cleanup preview")
        self._collection(owner, collection_id)
        rows = self.db.execute("""SELECT id,state FROM builds WHERE collection_id=?
            AND id != coalesce((SELECT active_build FROM collections WHERE id=?), '')
            AND NOT EXISTS (SELECT 1 FROM build_pins WHERE build_id=builds.id)
            AND (state IN ('failed','cancelled') OR (state='building' AND expires<=?)
                 OR (? AND state='ready')) ORDER BY rowid LIMIT ?""",
            (collection_id, collection_id, time.time(), include_inactive_ready, limit + 1)).fetchall()
        return {"builds": [dict(row) for row in rows[:limit]], "truncated": len(rows) > limit}

    def cleanup(self, owner):
        """Remove only failed, cancelled and expired inactive checkpoints."""
        collections = self.list_collections(owner)
        deleted = sum(self.cleanup_builds(owner, item["id"]) for item in collections)
        return {"collections_examined": len(collections), "builds_deleted": deleted,
                "physical_bytes_reclaimed": None,
                "note": "Logical cleanup only; SQLite may reuse freed pages without shrinking the file."}
