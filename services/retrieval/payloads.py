"""Immutable payloads and per-build chunk membership."""
import hashlib
import json


def compatibility(identity, fingerprint, build_id):
    # Unknown fingerprints cannot establish compatibility across builds.
    return json.dumps([identity, fingerprint if fingerprint is not None else ["build", build_id]],
                      separators=(",", ":"), ensure_ascii=False)


def payload_digest(text, vector, dimensions):
    digest = hashlib.sha256()
    for part in (text.encode("utf-8"), bytes(vector), str(dimensions).encode("ascii")):
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.digest()


def payload_id(db, owner, identity, text, vector, dimensions):
    digest = payload_digest(text, vector, dimensions)
    db.execute("""INSERT OR IGNORE INTO chunk_payloads(owner,identity,digest,text,vector,dimensions)
                  VALUES(?,?,?,?,?,?)""", (owner, identity, digest, text, vector, dimensions))
    row = db.execute("""SELECT id,text,vector,dimensions FROM chunk_payloads
                        WHERE owner=? AND identity=? AND digest=?""",
                     (owner, identity, digest)).fetchone()
    if row["text"] != text or bytes(row["vector"]) != bytes(vector) or row["dimensions"] != dimensions:
        raise ValueError("chunk payload digest collision")
    return row["id"]


def migrate(store):
    db = store.db
    with store.transaction():
        if db.execute("PRAGMA user_version").fetchone()[0] >= 6:
            return
        db.execute("ALTER TABLE chunks RENAME TO legacy_chunks")
        db.execute("DROP INDEX IF EXISTS chunks_build")
        db.execute("DROP INDEX IF EXISTS chunks_reuse")
        db.execute("""CREATE TABLE chunk_payloads(
            id INTEGER PRIMARY KEY, owner TEXT NOT NULL, identity TEXT NOT NULL,
            digest BLOB NOT NULL, text TEXT NOT NULL, vector BLOB NOT NULL,
            dimensions INTEGER NOT NULL, UNIQUE(owner,identity,digest))""")
        db.execute("""CREATE TABLE chunk_membership(
            id INTEGER PRIMARY KEY, build_id TEXT NOT NULL REFERENCES builds(id) ON DELETE CASCADE,
            document_id TEXT NOT NULL, ordinal INTEGER NOT NULL, source TEXT NOT NULL,
            page INTEGER NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
            payload_id INTEGER NOT NULL REFERENCES chunk_payloads(id),
            document_revision INTEGER NOT NULL DEFAULT 1, passage_id TEXT NOT NULL DEFAULT '',
            section TEXT NOT NULL DEFAULT '', section_id TEXT NOT NULL DEFAULT '',
            UNIQUE(build_id,ordinal))""")
        db.execute("CREATE INDEX membership_build ON chunk_membership(build_id,ordinal)")
        db.execute("CREATE INDEX membership_reuse ON chunk_membership(build_id,document_id,page,start,end)")
        db.execute("CREATE INDEX membership_payload ON chunk_membership(payload_id)")
        db.execute("""CREATE TABLE build_pins(
            build_id TEXT PRIMARY KEY REFERENCES builds(id) ON DELETE CASCADE)""")
        rows = db.execute("""SELECT ch.*,c.owner,b.identity,b.fingerprint FROM legacy_chunks ch
            JOIN builds b ON b.id=ch.build_id JOIN collections c ON c.id=b.collection_id""")
        for row in rows:
            scope = compatibility(row["identity"], row["fingerprint"], row["build_id"])
            ident = payload_id(db, row["owner"], scope, row["text"], row["vector"], row["dimensions"])
            db.execute("""INSERT INTO chunk_membership VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                       (row["id"], row["build_id"], row["document_id"], row["ordinal"], row["source"],
                        row["page"], row["start"], row["end"], ident, row["document_revision"],
                        row["passage_id"], row["section"], row["section_id"]))
        if db.execute("SELECT count(*) FROM legacy_chunks").fetchone()[0] != db.execute(
                "SELECT count(*) FROM chunk_membership").fetchone()[0]:
            raise ValueError("cannot migrate orphaned chunk rows")
        db.execute("DROP TABLE legacy_chunks")
        db.execute("""CREATE VIEW chunks AS SELECT m.id,m.build_id,m.document_id,m.ordinal,m.source,
            m.page,m.start,m.end,p.text,p.vector,p.dimensions,m.document_revision,m.passage_id,
            m.section,m.section_id FROM chunk_membership m JOIN chunk_payloads p ON p.id=m.payload_id""")
        db.execute("""CREATE TRIGGER membership_payload_delete AFTER DELETE ON chunk_membership BEGIN
            DELETE FROM chunk_payloads WHERE id=old.payload_id AND NOT EXISTS
              (SELECT 1 FROM chunk_membership WHERE payload_id=old.payload_id);
            END""")
        # Keep legacy diagnostic vector updates isolated to the selected membership.
        db.execute("""CREATE TRIGGER chunks_vector_update INSTEAD OF UPDATE OF vector ON chunks BEGIN
            INSERT INTO chunk_payloads(owner,identity,digest,text,vector,dimensions)
              SELECT p.owner,p.identity,randomblob(32),p.text,new.vector,p.dimensions
              FROM chunk_membership m JOIN chunk_payloads p ON p.id=m.payload_id WHERE m.id=old.id;
            UPDATE chunk_membership SET payload_id=last_insert_rowid() WHERE id=old.id;
            DELETE FROM chunk_payloads WHERE id NOT IN (SELECT payload_id FROM chunk_membership);
            END""")
        db.execute("PRAGMA user_version=6")
