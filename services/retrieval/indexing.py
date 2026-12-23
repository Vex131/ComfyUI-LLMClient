"""Resumable, leased index building with transactional publication."""
import json
import hashlib
import math
import numbers
import struct
import time
import uuid

from .chunking import chunk_document


def _pack(vector):
    if any(isinstance(v, bool) or not isinstance(v, numbers.Real) for v in vector):
        raise ValueError("invalid embedding vector")
    values = [float(v) for v in vector]
    if not values or len(values) > 65536 or not all(math.isfinite(v) for v in values) or not any(values):
        raise ValueError("invalid embedding vector")
    try:
        blob = struct.pack("<%sf" % len(values), *values)
        if not any(struct.unpack("<%sf" % len(values), blob)):
            raise ValueError("invalid embedding vector")
        return blob, len(values)
    except (OverflowError, struct.error) as exc:
        raise ValueError("invalid embedding vector") from exc


def _vectors(result, count):
    data = result["data"]
    if len(data) != count:
        raise ValueError("embedding count mismatch")
    if any(isinstance(item, dict) and "index" in item for item in data):
        if any(not isinstance(item, dict) or isinstance(item.get("index"), bool)
               or not isinstance(item.get("index"), int) for item in data):
            raise ValueError("invalid embedding indices")
        indices = [item["index"] for item in data]
        if sorted(indices) != list(range(count)):
            raise ValueError("invalid embedding indices")
        data = sorted(data, key=lambda item: item["index"])
    return [item["embedding"] if isinstance(item, dict) else item for item in data]


def build_index(store, owner, collection_id, embed, model, token_count, max_tokens=256,
                overlap_tokens=0, batch_size=32, lease_seconds=300, device="CPU",
                dimensions=None, chunker_id="paragraph-v1", cancel=None,
                model_revision=None, target_chars=800, overlap_chars=150, before_publish=None):
    from .storage_policy import indexing_slot
    with indexing_slot(store.quotas["indexing_concurrency"]):
        return _admitted_build_index(store, owner, collection_id, embed, model, token_count,
                                     max_tokens, overlap_tokens, batch_size, lease_seconds, device,
                                     dimensions, chunker_id, cancel, model_revision, target_chars,
                                     overlap_chars, before_publish)


def _admitted_build_index(store, owner, collection_id, embed, model, token_count, max_tokens,
                          overlap_tokens, batch_size, lease_seconds, device, dimensions, chunker_id,
                          cancel, model_revision, target_chars, overlap_chars, before_publish):
    lease = []
    try:
        return _build_index(store, owner, collection_id, embed, model, token_count,
                            max_tokens, overlap_tokens, batch_size, lease_seconds, device,
                            dimensions, chunker_id, cancel, model_revision, target_chars,
                            overlap_chars, lease, before_publish)
    except BaseException:
        if lease:
            build_id, token = lease
            try:
                cancelled = cancel and (cancel.is_set() if hasattr(cancel, "is_set") else cancel())
                with store.transaction():
                    store.db.execute("""UPDATE builds SET state=?,lease=NULL,expires=NULL,error=?
                        WHERE id=? AND lease=? AND state='building' AND collection_id IN
                        (SELECT id FROM collections WHERE owner=?)""",
                        ("cancelled" if cancelled else "failed",
                         "cancelled" if cancelled else "build_failed", build_id, token, owner))
            except Exception:
                # Preserve the original error; e.g. a full disk can prevent status persistence.
                pass
        raise


def _build_index(store, owner, collection_id, embed, model, token_count, max_tokens,
                 overlap_tokens, batch_size, lease_seconds, device, dimensions, chunker_id,
                 cancel, model_revision, target_chars, overlap_chars, lease, before_publish):
    """Build/resume a revision. Returns build ID; an interrupted lease may expire.

    `embed` is called like EmbeddingEngine.embed; model/chunker settings are
    persisted as the reuse identity. Callers must change chunker_id when their
    token counter/model changes. `before_publish`, if supplied, runs with
    (store, build_id) inside the publication transaction, including when a
    ready build is reused. Raising aborts publication.
    """
    if batch_size < 1 or batch_size > 256 or lease_seconds <= 0:
        raise ValueError("invalid build bounds")
    identity = json.dumps([model, dimensions, max_tokens, overlap_tokens, chunker_id, model_revision,
                           target_chars, overlap_chars],
                          sort_keys=True, separators=(",", ":"))
    token = uuid.uuid4().hex
    validate_model = getattr(getattr(embed, "__self__", None), "validate", None)
    now = time.time()
    with store.transaction():
        collection = store._collection(owner, collection_id)
        ready = store.db.execute("""SELECT * FROM builds WHERE id=? AND state='ready'
                                  AND revision=? AND identity=?""",
                                 (collection["active_build"], collection["revision"], identity)).fetchone()
        if ready and (model_revision is not None or ready["fingerprint"] is None):
            if validate_model is not None:
                validate_model()
            if before_publish is not None:
                before_publish(store, ready["id"])
            return ready["id"]
        store.db.execute("""DELETE FROM builds WHERE collection_id=? AND state='building'
                            AND revision!=?""", (collection_id, collection["revision"]))
        live = store.db.execute("""SELECT 1 FROM builds WHERE collection_id=? AND state='building'
                                  AND expires>? LIMIT 1""", (collection_id, now)).fetchone()
        if live:
            raise RuntimeError("index build is leased")
        row = store.db.execute("""SELECT * FROM builds WHERE collection_id=? AND revision=?
          AND identity=? AND state IN ('building','failed','cancelled') ORDER BY rowid DESC LIMIT 1""",
          (collection_id, collection["revision"], identity)).fetchone()
        if row and row["state"] == "building" and row["expires"] and row["expires"] > now:
            raise RuntimeError("index build is leased")
        if row:
            build_id = row["id"]
            store.db.execute("UPDATE builds SET state='building',lease=?,expires=?,error=NULL WHERE id=?",
                             (token, now + lease_seconds, build_id))
        else:
            revisions = store.db.execute("""SELECT count(*) FROM builds b
                JOIN collections c ON c.id=b.collection_id WHERE c.owner=?""", (owner,)).fetchone()[0]
            if revisions >= store.quotas["revisions"]:
                raise ValueError("revision quota exceeded; run explicit cleanup")
            build_id = uuid.uuid4().hex
            store.db.execute("INSERT INTO builds(id,collection_id,revision,identity,state,lease,expires,checkpoint) VALUES(?,?,?,?,?,?,?,0)",
                             (build_id, collection_id, collection["revision"], identity,
                              "building", token, now + lease_seconds))
        store.db.execute("""DELETE FROM builds WHERE collection_id=? AND id!=?
            AND (state IN ('failed','cancelled') OR (state='building' AND expires<=?))""",
                         (collection_id, build_id, now))
    lease.extend((build_id, token))
    def check_lease():
        row = store.db.execute("""SELECT b.*,c.revision AS current_revision FROM builds b
          JOIN collections c ON c.id=b.collection_id WHERE b.id=? AND c.owner=?""",
          (build_id, owner)).fetchone()
        if (row is None or row["lease"] != token or row["state"] != "building"
                or row["expires"] <= time.time() or row["revision"] != row["current_revision"]):
            raise RuntimeError("index build lease or revision is stale")
        return row

    renewed = time.monotonic()
    def preparation_tick():
        nonlocal renewed
        if cancel and (cancel.is_set() if hasattr(cancel, "is_set") else cancel()):
            raise RuntimeError("index build cancelled")
        if time.monotonic() - renewed >= min(1., lease_seconds / 3):
            with store.transaction():
                check_lease()
                store.db.execute("UPDATE builds SET expires=? WHERE id=?",
                                 (time.time() + lease_seconds, build_id))
            renewed = time.monotonic()

    def counted(text):
        preparation_tick()
        result = token_count(text)
        preparation_tick()
        return result

    docs = store.list_documents(owner, collection_id)
    chunks = []
    for doc in docs:
        preparation_tick()
        for chunk in chunk_document(doc["pages"], counted, max_tokens, overlap_tokens,
                                    target_chars=target_chars, overlap_chars=overlap_chars):
            chunk["passage_id"] = hashlib.sha256(
                (doc["id"] + ":" + chunk["passage_id"]).encode("ascii")).hexdigest()
            chunks.append(dict(chunk, document_id=doc["id"], source=doc["source"],
                               document_revision=doc["revision"]))
            if len(chunks) > store.quotas["chunks"]:
                raise ValueError("chunk quota exceeded")
    if not chunks:
        raise ValueError("cannot index an empty collection")
    other_chunks = store.db.execute("""SELECT count(*) FROM chunks ch
        JOIN collections c ON c.active_build=ch.build_id
        WHERE c.owner=? AND c.id!=?""", (owner, collection_id)).fetchone()[0]
    if other_chunks + len(chunks) > store.quotas["chunks"]:
        raise ValueError("chunk quota exceeded")

    while True:
        if cancel and (cancel.is_set() if hasattr(cancel, "is_set") else cancel()):
            raise RuntimeError("index build cancelled")
        with store.transaction():
            row = check_lease()
            start = row["checkpoint"]
            store.db.execute("UPDATE builds SET expires=?,total=? WHERE id=?", (time.time() + lease_seconds, len(chunks), build_id))
        if start >= len(chunks):
            break
        batch = chunks[start:start + batch_size]
        packed = [None] * len(batch)
        # Only reuse vectors from a published index with identical configuration.
        for i, chunk in enumerate(batch) if model_revision is not None else ():
            existing = store.db.execute("""SELECT ch.vector,ch.dimensions FROM chunks ch
              JOIN builds b ON b.id=ch.build_id WHERE b.collection_id=? AND b.identity=?
              AND b.state='ready' AND b.fingerprint=? AND ch.document_id=? AND ch.page=? AND ch.start=?
              AND ch.end=? AND ch.text=? ORDER BY b.rowid DESC LIMIT 1""",
              (collection_id, identity, str(model_revision), chunk["document_id"], chunk["page"], chunk["start"],
               chunk["end"], chunk["text"])).fetchone()
            if existing:
                from .search import _unpack
                _unpack(existing["vector"], existing["dimensions"])
                packed[i] = (existing["vector"], existing["dimensions"])
        missing = [i for i, vector in enumerate(packed) if vector is None]
        fingerprint = row["fingerprint"]
        if missing:
            result = embed(model, [batch[i]["text"] for i in missing], purpose="document",
                           device=device, dimensions=dimensions, cancel=cancel)
            actual = result.get("identity", result.get("revision"))
            actual = str(actual) if actual is not None else None
            if model_revision is not None and actual != str(model_revision):
                raise ValueError("embedding model revision mismatch")
            if fingerprint is not None and actual != fingerprint:
                raise ValueError("embedding model changed during build")
            fingerprint = actual
            for i, vector in zip(missing, _vectors(result, len(missing))):
                packed[i] = _pack(vector)
        elif model_revision is not None:
            fingerprint = str(model_revision)
        sizes = {v[1] for v in packed}
        prior = store.db.execute("SELECT dimensions FROM chunks WHERE build_id=? LIMIT 1", (build_id,)).fetchone()
        if len(sizes) != 1 or (prior and prior[0] not in sizes) or (dimensions and dimensions not in sizes):
            raise ValueError("embedding dimensions mismatch")
        with store.transaction():
            check_lease()
            store.check_vector_quota(owner, len(batch))
            from .payloads import compatibility, payload_id
            scope = compatibility(identity, fingerprint, build_id)
            for offset, (chunk, vector) in enumerate(zip(batch, packed)):
                payload = payload_id(store.db, owner, scope, chunk["text"], *vector)
                store.db.execute("""INSERT INTO chunk_membership(build_id,document_id,ordinal,source,page,start,end,payload_id,
                  document_revision,passage_id,section,section_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""", (build_id, chunk["document_id"], start + offset,
                  chunk["source"], chunk["page"], chunk["start"], chunk["end"], payload,
                  chunk["document_revision"], chunk["passage_id"], chunk["section"], chunk["section_id"]))
            store.db.execute("UPDATE builds SET checkpoint=?,expires=?,fingerprint=? WHERE id=?",
                             (start + len(batch), time.time() + lease_seconds, fingerprint, build_id))
    with store.transaction():
        check_lease()
        previous_count = store.db.execute("""SELECT count(*) FROM chunk_membership WHERE build_id=
            (SELECT active_build FROM collections WHERE id=?)""", (collection_id,)).fetchone()[0]
        store.check_vector_quota(owner, 0, len(chunks) - previous_count)
        other_chunks = store.db.execute("""SELECT count(*) FROM chunks ch
            JOIN collections c ON c.active_build=ch.build_id
            WHERE c.owner=? AND c.id!=?""", (owner, collection_id)).fetchone()[0]
        if other_chunks + len(chunks) > store.quotas["chunks"]:
            raise ValueError("chunk quota exceeded")
        if validate_model is not None:
            validate_model()
        if before_publish is not None:
            before_publish(store, build_id)
        store.db.execute("UPDATE builds SET state='ready',lease=NULL,expires=NULL WHERE id=?", (build_id,))
        store.db.execute("UPDATE collections SET active_build=? WHERE id=?", (build_id, collection_id))
    return build_id
