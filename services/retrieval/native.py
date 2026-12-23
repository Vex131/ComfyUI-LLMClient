"""Native workflow adapter; extraction remains owned by documents."""

import hashlib
import json
import threading
import time
import copy
from collections import OrderedDict
from pathlib import Path

_NATIVE_OWNER = "__native_workflows__"
_ENGINE_LOCK = threading.Lock()
_ENGINE = None
_INDEX_LOCK = threading.Lock()
_INDEX_CACHE = OrderedDict()


def storage_path(config=None, location=None):
    """Operator-selected storage, never selected by an external request."""
    from .storage_policy import resolve_native_storage
    root = resolve_native_storage(config, location)
    persistence = (config or {}).get("persistence", {})
    selector = persistence.get("storage", {}) if isinstance(persistence, dict) else {}
    kind = selector.get("storage", "default") if isinstance(selector, dict) else "default"
    if location in (None, "default") and kind in ("default", "custom"):
        root.mkdir(parents=True, exist_ok=True)
        if kind == "custom":
            root = resolve_native_storage(config)
    return root / "collections.sqlite3"


def embedding_engine():
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            from .embeddings import EmbeddingEngine
            from .models import DEFAULT_REGISTRY
            from .runtime import SHARED_RUNTIME
            _ENGINE = EmbeddingEngine(registry=DEFAULT_REGISTRY, runtime=SHARED_RUNTIME)
        _ENGINE.registry.refresh()
        return _ENGINE


def normalize_config(config):
    """Validate native settings without granting filesystem or API authority."""
    if not isinstance(config, dict):
        raise ValueError("Invalid LLM RAG Config.")
    result = dict(config)
    for name, default, minimum, maximum in (
        ("top_k", 5, 1, 20), ("chunk_size", 800, 64, 16000),
        ("chunk_overlap", 150, 0, 2000), ("candidate_count", 40, 1, 200),
        ("context_bytes", 16000, 256, 100000), ("neighbor_count", 0, 0, 3),
        ("context_tokens", 4096, 1, 32768),
    ):
        value = result.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise ValueError("Invalid RAG {}.".format(name))
        result[name] = value
    if result["chunk_overlap"] >= result["chunk_size"]:
        raise ValueError("RAG chunk_overlap must be smaller than chunk_size.")
    if result.get("device", "GPU") not in ("CPU", "GPU"):
        raise ValueError("Embedding device must be GPU or CPU.")
    if "media_limit" in result and (type(result["media_limit"]) is not int
                                     or not 1 <= result["media_limit"] <= 16):
        raise ValueError("Invalid RAG media_limit.")
    for field in ("visual_model", "audio_model"):
        if field in result and (not isinstance(result[field], str) or not result[field].strip()
                                or len(result[field]) > 160):
            raise ValueError("Select a registered " + field + ".")
    for field, default, choices in (
        ("retrieval", "semantic", ("semantic", "lexical", "hybrid", "hybrid_rerank")),
        ("persistence", "ephemeral", ("ephemeral", "automatic", "collection")),
    ):
        raw = result.get(field, default)
        if isinstance(raw, str):
            raw = {field: raw}
        if not isinstance(raw, dict) or raw.get(field) not in choices:
            raise ValueError("Invalid RAG {}.".format(field))
        allowed = {field, "reranking_model"} if field == "retrieval" else {field, "collection_name", "storage"}
        if set(raw) - allowed:
            raise ValueError("Unknown RAG {} setting.".format(field))
        result[field] = dict(raw)
    if "storage" in result["persistence"]:
        from .storage_policy import resolve_native_storage
        resolve_native_storage(result)
    if result["retrieval"]["retrieval"] == "hybrid_rerank":
        model = result["retrieval"].get("reranking_model", "bge-reranker-v2-m3")
        if not isinstance(model, str) or not model.strip() or len(model) > 160:
            raise ValueError("Select a registered reranking model.")
        result["retrieval"]["reranking_model"] = model
    if result["persistence"]["persistence"] == "collection":
        name = result["persistence"].get("collection_name")
        if not isinstance(name, str) or not name.strip() or len(name) > 120:
            raise ValueError("Provide a native collection_name (1–120 characters).")
    return result


def config_identity(config):
    return json.dumps(normalize_config(config), sort_keys=True, allow_nan=False)


def index_config_identity(config):
    """Only representation-affecting settings belong to an index cache key.

    Query budgets, reranking and unrelated generation settings live on the
    adapter, not the immutable index. Bump this version on adapter/schema changes.
    """
    normalized = normalize_config(config)
    return json.dumps({
        "adapter": 2,
        "representation": "lexical" if normalized["retrieval"]["retrieval"] == "lexical" else "dense",
        "embedding_model_path": normalized.get("embedding_model_path", ""),
        "chunk_size": normalized["chunk_size"],
        "chunk_overlap": normalized["chunk_overlap"],
        "persistence": normalized["persistence"],
        "media_sources": normalized.get("media_sources"),
        "visual_model": normalized.get("visual_model"),
        "audio_model": normalized.get("audio_model"),
    }, sort_keys=True, allow_nan=False)


def configured_adapter(index, config):
    """Reuse index ownership/locks while keeping each caller's query settings."""
    adapter = copy.copy(index)
    adapter.config = normalize_config(config)
    adapter.device = adapter.config.get("device", "GPU")
    adapter.mode = adapter.config["retrieval"]["retrieval"]
    return adapter


def document_embedding_identity(config):
    """Content/profile/input-policy identity without loading model weights."""
    if config["retrieval"]["retrieval"] == "lexical":
        return None
    engine = embedding_engine()
    model = engine.register_local(config.get("embedding_model_path", ""))
    return engine.compatibility_identity(model, device=config.get("device", "GPU"))


def fingerprint(config):
    """Include retained source revision and reranker weights without inference."""
    from ..documents import model_fingerprint
    normalized = normalize_config(config)
    model = document_embedding_identity(normalized)
    reranker = None
    if normalized["retrieval"]["retrieval"] == "hybrid_rerank":
        profile = embedding_engine().registry.lookup(normalized["retrieval"]["reranking_model"], "reranking")
        reranker = model_fingerprint(profile.path)
    retained = None
    if normalized["persistence"]["persistence"] != "ephemeral":
        from .storage import RetrievalStore
        store = RetrievalStore(storage_path(normalized))
        try:
            retained = tuple((c["id"], c["revision"], c["active_build"])
                             for c in store.list_collections(_NATIVE_OWNER))
        finally:
            store.close()
    media_identity = None
    descriptor = normalized.get("media_sources")
    if descriptor is not None:
        from .native_media import source_fingerprint, source_files, EXTENSIONS
        from .multimodal import MediaEmbeddingEngine
        engine = embedding_engine()
        media_engine = MediaEmbeddingEngine(engine.registry, engine.runtime)
        kinds = {EXTENSIONS[path.suffix.lower()] for path in source_files(descriptor["source_path"])}
        models = []
        if kinds & {"image", "video"}:
            models.append(normalized.get("visual_model", "openai/clip-vit-base-patch32"))
        if "audio" in kinds:
            models.append(normalized.get("audio_model", "laion/clap-htsat-unfused"))
        media_identity = (
            source_fingerprint(descriptor["source_path"], descriptor["annotation"]),
            tuple(media_engine.compatibility_identity(item) for item in models))
    return config_identity(config), model, reranker, retained, media_identity


class NativeIndex:
    """Small adapter over shared services, not a second retrieval algorithm.

    Operations run on the existing dedicated document worker. Persistent SQLite
    connections are short-lived; ephemeral connections stay on that worker.
    """

    @classmethod
    def from_collection(cls, store, collection_id, config, engine=None):
        """Use textual derivatives in an existing mixed collection, without copies."""
        self = cls.__new__(cls)
        self.config = normalize_config(config)
        self.device = self.config.get("device", "GPU")
        self.engine = engine or embedding_engine()
        self.mode = self.config["retrieval"]["retrieval"]
        self.persistence = self.config["persistence"]["persistence"]
        self.collection_id = collection_id
        collection = store.get_collection(_NATIVE_OWNER, collection_id)
        self.coverage_notice = collection["extraction_coverage"]
        self.database = store.path
        self._operation_lock = threading.RLock()
        self._store = store if self.persistence == "ephemeral" else None
        if self._store is not None:
            from .connections import ConnectionOwner
            self._connection_owner = ConnectionOwner(store, self._operation_lock)
        self.model_id = (None if self.mode == "lexical" else
                         self.engine.register_local(self.config.get("embedding_model_path", "")))
        self._build(store)
        return self

    def __init__(self, path, config, engine=None, *, defer_build=False):
        from .. import documents
        from .storage import RetrievalStore
        self.config = normalize_config(config)
        self.device = self.config.get("device", "GPU")
        self.engine = engine or embedding_engine()
        self.mode = self.config["retrieval"]["retrieval"]
        self.persistence = self.config["persistence"]["persistence"]
        if path is None and self.persistence != "collection":
            raise ValueError("Attach source files or select an explicit retained collection.")
        self.coverage_notice = ""
        self._operation_lock = threading.RLock()
        self._store = None
        self.database = ":memory:" if self.persistence == "ephemeral" else str(storage_path(self.config))
        extracted = documents.extract_documents(path) if path else None
        if extracted is not None:
            self.coverage_notice = extracted.coverage_notice()
        key = (self.config["persistence"].get("collection_name") if self.persistence == "collection"
               else hashlib.sha256(str(Path(path).expanduser().resolve()).encode()).hexdigest())
        if not key:
            raise ValueError("Select a native collection or attach files.")
        name = "native:" + self.persistence + ":" + key
        store = RetrievalStore(self.database, check_same_thread=self.persistence != "ephemeral")
        try:
            matches = [c for c in store.list_collections(_NATIVE_OWNER) if c["name"] == name]
            if matches:
                self.collection_id = matches[0]["id"]
            elif extracted is None:
                raise ValueError("Native collection does not exist. Attach files to create it.")
            else:
                self.collection_id = store.create_collection(_NATIVE_OWNER, name)
            if extracted is not None:
                old = {d["source"]: d for d in store.list_documents(_NATIVE_OWNER, self.collection_id)}
                media_owned = store.media_document_ids(_NATIVE_OWNER, self.collection_id)
                retained = set()
                for source, pages in extracted:
                    retained.add(source)
                    prepared = [{"page": int(location[5:]) if location.startswith("page ") and location[5:].isdigit() else i,
                                 "text": text} for i, (location, text) in enumerate(pages, 1)]
                    existing = old.get(source)
                    if not existing or existing["pages"] != prepared:
                        store.put_document(_NATIVE_OWNER, self.collection_id, source, prepared,
                                           document_id=existing["id"] if existing else None)
                for source, old_doc in old.items():
                    if source not in retained and old_doc["id"] not in media_owned:
                        store.delete_document(_NATIVE_OWNER, self.collection_id, old_doc["id"])
                if store.get_collection(_NATIVE_OWNER, self.collection_id)["extraction_coverage"] != self.coverage_notice:
                    with store.transaction():
                        store.db.execute("UPDATE collections SET extraction_coverage=? WHERE id=? AND owner=?",
                                         (self.coverage_notice, self.collection_id, _NATIVE_OWNER))
            else:
                self.coverage_notice = store.get_collection(_NATIVE_OWNER, self.collection_id)["extraction_coverage"]
            self.model_id = None
            if self.mode != "lexical":
                self.model_id = self.engine.register_local(self.config.get("embedding_model_path", ""))
            if not defer_build:
                self._build(store)
            if self.persistence == "ephemeral":
                self._store = store
                from .connections import ConnectionOwner
                self._connection_owner = ConnectionOwner(store, self._operation_lock)
                store = None
        finally:
            if store is not None:
                store.close()

    def _build(self, store):
        from .indexing import build_index
        if self.mode == "lexical":
            # Lexical indexes have no inference dependency. A one-dimensional
            # constant is an internal storage marker, never a semantic model.
            model = "__lexical_only__"
            revision = "lexical-storage-v1"
            def encode(key, texts, **kwargs):
                return {"identity": revision, "data": [{"index": i, "embedding": [1.0]}
                                                     for i in range(len(texts))]}
            count = lambda text: len(text.encode("utf-8"))
            max_tokens = self.config["chunk_size"] * 4
            collection = store.get_collection(_NATIVE_OWNER, self.collection_id)
            ready = store.db.execute("SELECT * FROM builds WHERE id=? AND collection_id=?",
                                     (collection["active_build"], self.collection_id)).fetchone()
            identity = [model, None, max_tokens, 0, "native-structure-v1", revision,
                        self.config["chunk_size"], self.config["chunk_overlap"]]
            if (ready is not None and ready["state"] == "ready" and ready["revision"] == collection["revision"]
                    and ready["fingerprint"] == revision and json.loads(ready["identity"]) == identity):
                self.build_id = ready["id"]
                return
        else:
            model = self.model_id
            revision = self.engine.compatibility_identity(model, device=self.device)
            collection = store.get_collection(_NATIVE_OWNER, self.collection_id)
            ready = store.db.execute(
                "SELECT id,revision,identity,state,fingerprint FROM builds WHERE id=? AND collection_id=?",
                (collection["active_build"], self.collection_id)).fetchone()
            if ready is not None and ready["state"] == "ready" and ready["revision"] == collection["revision"]:
                identity = json.loads(ready["identity"])
                if (ready["fingerprint"] == revision and identity[0] == model and identity[1] is None
                        and identity[4:] == ["native-structure-v1", revision,
                                             self.config["chunk_size"], self.config["chunk_overlap"]]):
                    self.build_id = ready["id"]
                    return
            if hasattr(self.engine, "session"):
                with self.engine.session(model, device=self.device, purpose="document") as session:
                    self.build_id = build_index(
                        store, _NATIVE_OWNER, self.collection_id, session.embed, model, session.count,
                        max_tokens=session.max_tokens, device=self.device, model_revision=session.identity,
                        target_chars=self.config["chunk_size"], overlap_chars=self.config["chunk_overlap"],
                        chunker_id="native-structure-v1")
                return
            encode = self.engine.embed
            details = self.engine.token_count(model, [""], purpose="document", device=self.device)
            max_tokens = details["max_tokens"]
            count = lambda text: self.engine.token_count(
                model, [text], purpose="document", device=self.device)["counts"][0]
        self.build_id = build_index(
            store, _NATIVE_OWNER, self.collection_id, encode, model, count,
            max_tokens=max_tokens, device=self.device, model_revision=revision,
            target_chars=self.config["chunk_size"], overlap_chars=self.config["chunk_overlap"],
            chunker_id="native-structure-v1")

    def search_structured(self, query, top_k=5):
        with self._operation_lock:
            return self._search_structured(query, top_k)

    def _search_structured(self, query, top_k=5):
        from .storage import RetrievalStore
        from .search import search
        store = self._store or RetrievalStore(self.database)
        try:
            reranking = self.mode == "hybrid_rerank"
            callback = None
            if reranking:
                from .reranking import RerankingEngine
                ranker = RerankingEngine(registry=self.engine.registry, runtime=self.engine.runtime)
                callback = lambda q, texts: ranker.rerank(
                    self.config["retrieval"]["reranking_model"], q, texts,
                    top_n=len(texts), device=self.device)
            def count(text):
                if self.mode == "lexical":
                    return len(text.encode("utf-8"))
                return self.engine.token_count(self.model_id, [text], purpose="document",
                                               device=self.device)["counts"][0]
            source_diagnostics = {}
            rows = search(
                store, _NATIVE_OWNER, self.collection_id, query,
                mode="hybrid" if reranking else self.mode,
                limit=top_k,
                embed=self.engine.embed, model=self.model_id, device=self.device,
                candidate_limit=self.config["candidate_count"], neighbors=self.config["neighbor_count"],
                index_id=self.build_id, rerank=callback,
                rerank_candidates=self.config["candidate_count"],
                context_bytes=self.config["context_bytes"], context_tokens=self.config["context_tokens"],
                token_count=count, passage_limit=top_k, diagnostics=source_diagnostics)
            expanded = []
            values = [(row, False) for row in rows]
            values += [(near, True) for row in rows for near in row.get("neighbors", [])]
            revision = store.get_build(_NATIVE_OWNER, self.collection_id, self.build_id)["revision"]
            for candidate, is_neighbor in values:
                item = {key: value for key, value in candidate.items() if key != "neighbors"}
                if "rerank_score" in item:
                    item["relevance_score"] = item["rerank_score"]
                expanded.append(dict(item, expanded=is_neighbor, collection_id=self.collection_id,
                                     index_id=self.build_id, index_revision=revision,
                                     strategy=self.mode, location_kind="extracted_text"))
            return {"results": expanded, "strategy": self.mode, "index_ready": True,
                    "collection_id": self.collection_id, "index_id": self.build_id,
                    "source_coverage": source_diagnostics,
                    "coverage": self.coverage_notice or "Top-k selection is not comprehensive document coverage."}
        finally:
            if store is not self._store:
                store.close()

    async def search_async(self, query, top_k=5):
        from ..documents import run_cpu_task
        return await run_cpu_task(self.search_structured, query, top_k)


def load_native_index(path, config):
    from ..documents import document_fingerprint
    normalized = normalize_config(config)
    if normalized["persistence"]["persistence"] != "ephemeral":
        return NativeIndex(path, normalized)
    def key():
        document = document_fingerprint(path) if path else float("nan")
        model = document_embedding_identity(normalized)
        if isinstance(document, float) or isinstance(model, float):
            return None
        return (index_config_identity(normalized), document, model)
    ident = key()
    if ident is None:
        return NativeIndex(path, normalized)
    from .storage_policy import ephemeral_cache_limits
    max_entries, max_bytes, ttl = ephemeral_cache_limits()
    with _INDEX_LOCK:
        now = time.monotonic()
        for old_key, (_, used) in list(_INDEX_CACHE.items()):
            if not ttl or now - used >= ttl:
                del _INDEX_CACHE[old_key]
        while (len(_INDEX_CACHE) > max_entries or
               sum(item._store.disk_usage() for item, _ in _INDEX_CACHE.values()) > max_bytes):
            _INDEX_CACHE.popitem(last=False)
        if ident in _INDEX_CACHE:
            index, _ = _INDEX_CACHE[ident]
            _INDEX_CACHE[ident] = (index, now)
            _INDEX_CACHE.move_to_end(ident)
            return configured_adapter(index, normalized) if index.config != normalized else index
        index = NativeIndex(path, normalized)
        if key() != ident:
            index._store.close()
            raise ValueError("Documents or embedding model changed during indexing. Run again.")
        size = index._store.disk_usage()
        if max_entries and max_bytes and ttl and size <= max_bytes:
            _INDEX_CACHE[ident] = (index, time.monotonic())
            while (len(_INDEX_CACHE) > max_entries or
                   sum(item._store.disk_usage() for item, _ in _INDEX_CACHE.values()) > max_bytes):
                # Existing callers retain their own reference; do not close a
                # connection that may be serving an active search.
                _INDEX_CACHE.popitem(last=False)
        return index
