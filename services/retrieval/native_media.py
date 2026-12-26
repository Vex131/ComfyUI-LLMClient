"""Typed native media adapter over the existing collection and inference services."""
import asyncio
import hashlib
import json
import threading
import os
import time
import math
from pathlib import Path

from .. import documents
from .media import DEFAULT_LIMITS, source_bytes, source_signature
from .multimodal import MultimodalService, MediaEmbeddingEngine
from .native import (NativeIndex, _NATIVE_OWNER, embedding_engine, normalize_config, storage_path,
                     index_config_identity, configured_adapter,
                     document_embedding_identity, _execution_kwargs, verify_result,
                     _INDEX_CACHE as _CACHE, _INDEX_LOCK as _CACHE_LOCK)
from .settings import load_settings
from .storage import RetrievalStore

EXTENSIONS = {
    ".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image",
    ".bmp": "image", ".mp4": "video", ".mkv": "video", ".webm": "video",
    ".mov": "video", ".avi": "video", ".wav": "audio",
}


def source_files(source_path):
    resolved = documents.resolve_document_path(source_path)
    if resolved is None:
        raise ValueError("Media source is unavailable.")
    path = Path(resolved)
    if not path.exists():
        raise ValueError("Media source is unavailable.")
    if path.is_file():
        values = [path]
    else:
        values = []
        visited = 0
        for directory, folders, files in os.walk(path, followlinks=False):
            visited += 1 + len(folders) + len(files)
            if visited > 10000:
                raise ValueError("Media folder traversal exceeds its entry limit.")
            folders.sort()
            for name in folders:
                if documents._link_or_junction(Path(directory) / name):
                    raise ValueError("Media source links are not permitted.")
            values.extend(Path(directory) / name for name in sorted(files))
    result = []
    limits = {**DEFAULT_LIMITS, **load_settings()["media"]}
    total = 0
    for item in values:
        if documents._link_or_junction(item):
            raise ValueError("Media source links are not permitted.")
        if not item.is_file() or item.suffix.lower() not in EXTENSIONS:
            continue
        size = item.stat().st_size
        total += size
        if len(result) >= limits["assets"] or size > limits["source_bytes"] or total > limits["source_bytes"] * limits["assets"]:
            raise ValueError("Media source workload exceeds configured limits.")
        result.append(item)
    if not result:
        raise ValueError("No supported image, video or PCM WAV sources were found.")
    return result


def source_fingerprint(source_path, annotation=""):
    digest = hashlib.sha256(annotation.encode("utf-8"))
    limits = {**DEFAULT_LIMITS, **load_settings()["media"]}
    policy = limits.get("source_policy", "strict")
    for path in source_files(source_path):
        digest.update(str(path).encode("utf-8"))
        if policy == "strict":
            digest.update(source_bytes(path, limits["source_bytes"]))
        elif policy in ("metadata", "immutable_revision"):
            # A workflow change detector, not exact content verification.
            # Ingestion and selected delivery enforce their own source policy.
            digest.update(json.dumps(source_signature(path)).encode("ascii"))
            if policy == "immutable_revision":
                pin = limits.get("immutable_revisions", {}).get(str(path.absolute()))
                if not isinstance(pin, str):
                    raise ValueError("Media source lacks an immutable revision pin.")
                digest.update(pin.encode("ascii"))
        else:
            raise ValueError("Invalid media source policy.")
    digest.update(json.dumps(limits, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


class NativeMediaIndex:
    """One mixed collection; no reinterpretation of document/image/video sockets."""
    def __init__(self, path, config):
        self.config = normalize_config(config)
        descriptor = self.config.get("media_sources")
        if (not isinstance(descriptor, dict) or set(descriptor) != {"source_path", "annotation"}
                or not all(isinstance(value, str) for value in descriptor.values())):
            raise ValueError("Connect a valid LLM Media Sources descriptor.")
        self.device = self.config.get("device", "CPU")
        self._lock = threading.RLock()
        self.text = NativeIndex(path, config, defer_build=True) if path is not None else None
        self.engine = embedding_engine()
        self.engine.registry.refresh()
        self.media_engine = MediaEmbeddingEngine(registry=self.engine.registry, runtime=self.engine.runtime)
        self.limits = load_settings()["media"]
        mode = self.config["persistence"]["persistence"]
        self.database = (self.text.database if self.text else
                         ":memory:" if mode == "ephemeral" else str(storage_path(self.config)))
        self._store = self.text._store if self.text else None
        store = self._store or RetrievalStore(self.database, check_same_thread=mode != "ephemeral")
        try:
            if self.text:
                self.collection_id = self.text.collection_id
            else:
                key = self.config["persistence"].get("collection_name") or str(
                    documents.resolve_document_path(descriptor["source_path"]))
                name = "native:" + mode + ":media:" + key
                found = [c for c in store.list_collections(_NATIVE_OWNER) if c["name"] == name]
                self.collection_id = found[0]["id"] if found else store.create_collection(_NATIVE_OWNER, name)
            service = MultimodalService(store, self.media_engine, limits=self.limits)
            self.asset_ids = []
            self.kinds = set()
            sources = source_files(descriptor["source_path"])
            selected_paths = {os.path.abspath(source) for source in sources}
            # Reconcile before admission so replacement works at quota. Roll
            # back the entire media update if preparation or inference fails.
            with store.transaction():
                if service._has_schema():
                    for old in list(store.db.execute(
                            "SELECT id,source_path FROM retrieval_media_assets WHERE collection_id=?",
                            (self.collection_id,))):
                        if old["source_path"] not in selected_paths:
                            service.delete(_NATIVE_OWNER, self.collection_id, old["id"])
                for source in sources:
                    kind = EXTENSIONS[source.suffix.lower()]
                    manifest = service.ingest_local(
                        _NATIVE_OWNER, self.collection_id, source, kind, descriptor["annotation"])
                    model = self.config.get("audio_model", "laion/clap-htsat-unfused") if kind == "audio" else self.config.get(
                        "visual_model", "openai/clip-vit-base-patch32")
                    service.index(_NATIVE_OWNER, self.collection_id, manifest["asset_id"], model, device=self.device)
                    self.asset_ids.append(manifest["asset_id"])
                    self.kinds.add(kind)
            if self.text:
                self.text._build(store)
            elif store.list_documents(_NATIVE_OWNER, self.collection_id):
                self.text = NativeIndex.from_collection(store, self.collection_id, self.config, self.engine)
            if mode == "ephemeral":
                self._store = store
                if self.text:
                    # Text and media views share the same connection and lock.
                    self._connection_owner = self.text._connection_owner
                    self._lock = self.text._operation_lock
                else:
                    from .connections import ConnectionOwner
                    self._connection_owner = ConnectionOwner(store, self._lock)
                store = None
        finally:
            if store is not None and store is not self._store:
                store.close()

    def search_structured(self, query, top_k=5, *, intent="mixed", supporting_text=False):
        if not isinstance(query, str) or not query:
            raise ValueError("Provide a text retrieval query.")
        if intent not in ("mixed", "text", "image", "audio", "video"):
            raise ValueError("Unsupported retrieval intent.")
        if type(supporting_text) is not bool:
            raise ValueError("Invalid supporting text policy.")
        with self._lock:
            # Intent plans inference; support policy is an explicit opt-in for
            # caption/transcript/text search alongside a media-only branch.
            use_text = intent in ("mixed", "text") or supporting_text
            text = self.text.search_structured(query, top_k) if self.text and use_text else {
                "results": [], "strategy": "multimodal", "collection_id": self.collection_id}
            store = self._store or RetrievalStore(self.database)
            try:
                queries = []
                if ((intent == "mixed" and self.kinds & {"image", "video"})
                        or (intent in ("image", "video") and intent in self.kinds)):
                    queries.append({"model": self.config.get("visual_model", "openai/clip-vit-base-patch32"),
                                    "modality": "text", "input": query})
                if intent in ("mixed", "audio") and "audio" in self.kinds:
                    queries.append({"model": self.config.get("audio_model", "laion/clap-htsat-unfused"),
                                    "modality": "text", "input": query})
                service = MultimodalService(store, self.media_engine, limits=self.limits)
                filters = {}
                if intent in ("image", "audio", "video"):
                    filters["kind"] = intent
                media = service.search(
                    _NATIVE_OWNER, self.collection_id, queries,
                    limit=min(top_k, self.config.get("media_limit", 4)), device=self.device,
                    max_context_bytes=self.config["context_bytes"],
                    filters=filters, asset_scope=frozenset(self.asset_ids)) if queries else []
                # Native evidence carries opaque scoped handles, never inline media.
                from .evidence import select_evidence
                def count(value):
                    if self.text and self.text.mode != "lexical":
                        return self.engine.token_count(
                            self.text.model_id, [value], purpose="document",
                            device=self.device, **_execution_kwargs(self.config))["counts"][0]
                    # Conservative UTF-8 envelope, not a provider token estimate.
                    return len(value.encode("utf-8"))
                base = {key: value for key, value in text.items() if key != "results"}
                base.update(media_mode="compatible_cross_modal",
                            coverage="Sampled/selected evidence is not comprehensive media coverage.")
                return select_evidence(
                    text["results"], media,
                    collection_id=self.collection_id, limit=top_k,
                    context_bytes=self.config["context_bytes"],
                    context_tokens=self.config["context_tokens"], token_count=count,
                    media_limit=self.config.get("media_limit", 4), base=base, intent=intent)
            finally:
                if store is not self._store:
                    store.close()

    async def search_async(self, query, top_k=5, *, intent="mixed"):
        from functools import partial
        if self.config.get("verification"):
            if intent != "text":
                raise ValueError("Verification of media evidence is not supported; search text only.")
            if self.text:
                return await self.text.search_async(query, top_k)
            return await verify_result(query, {"results": [], "collection_id": self.collection_id}, self.config)
        return await documents.run_cpu_task(partial(self.search_structured, intent=intent), query, top_k)

    def resolve_media_evidence(self, reference):
        """Resolve an execution-scoped handle, never a model-supplied local path."""
        if (not isinstance(reference, dict)
                or reference.get("collection_id") != self.collection_id
                or reference.get("asset_id") not in self.asset_ids
                or not isinstance(reference.get("source_revision"), str)):
            raise ValueError("Media evidence is outside the current retrieval scope.")
        with self._lock:
            store = self._store or RetrievalStore(self.database)
            try:
                service = MultimodalService(store, self.media_engine, limits=self.limits)
                manifest = service.manifest(_NATIVE_OWNER, self.collection_id, reference["asset_id"])
                if (manifest["fingerprint"] != reference["source_revision"]
                        or manifest["kind"] != reference.get("kind")):
                    raise ValueError("Media evidence revision changed; search again.")
                if manifest["kind"] in ("audio", "video"):
                    matches = reference.get("matches")
                    if not isinstance(matches, list) or not 1 <= len(matches) <= 4:
                        raise ValueError("Temporal evidence requires indexed matches.")
                    for match in matches:
                        stamp = match.get("timestamp") if isinstance(match, dict) else None
                        segment = match.get("segment") if isinstance(match, dict) else None
                        if (type(stamp) not in (int, float) or not math.isfinite(stamp)
                                or not isinstance(segment, dict)
                                or segment.get("start") != stamp
                                or type(segment.get("end")) not in (int, float)
                                or not math.isfinite(segment["end"])
                                or not 0 <= stamp < segment["end"] <= manifest["details"]["duration"]
                                or not store.db.execute(
                                    "SELECT 1 FROM retrieval_media_vectors WHERE asset_id=? "
                                    "AND identity=? AND timestamp=?",
                                    (reference["asset_id"], match.get("identity"), stamp)).fetchone()):
                            raise ValueError("Temporal evidence is not an indexed source segment.")
                # get_asset enforces ownership and source integrity again at the
                # delivery boundary; a previously returned handle is not a grant.
                if manifest["kind"] == "video":
                    # Internal bounded reconstruction only. The public content
                    # endpoint continues to reject whole-video delivery.
                    data = service._read_source(service._asset(
                        _NATIVE_OWNER, self.collection_id, reference["asset_id"]))
                else:
                    data, _ = service.get_asset(_NATIVE_OWNER, self.collection_id, reference["asset_id"])
                return {"data": data, "kind": manifest["kind"],
                        "source_revision": manifest["fingerprint"],
                        "manifest": manifest}
            finally:
                if store is not self._store:
                    store.close()

    def prepare_audio_evidence(self, reference, *, cancel=None):
        """Typed bounded handoff for a future Audio Config, not provider support."""
        resolved = self.resolve_media_evidence(reference)
        if resolved["kind"] != "audio":
            raise ValueError("Expected indexed audio evidence.")
        segment = reference["matches"][0]["segment"]
        from ..audio import prepare_audio_evidence
        prepared = prepare_audio_evidence(
            resolved["data"], segment["start"], segment["end"],
            max_duration=self.limits.get("duration_seconds", DEFAULT_LIMITS["duration_seconds"]),
            max_source_bytes=self.limits.get("source_bytes", DEFAULT_LIMITS["source_bytes"]),
            cancel=cancel)
        return {"collection_id": self.collection_id, "asset_id": reference["asset_id"],
                "source_revision": reference["source_revision"],
                "start": prepared.start, "end": prepared.end,
                "sample_rate": prepared.sample_rate, "samples": prepared.samples,
                "native_provider_dispatch": "unsupported"}


def load_native_media_index(path, config):
    normalized = normalize_config(config)
    if normalized["persistence"]["persistence"] != "ephemeral":
        return NativeMediaIndex(path, normalized)
    descriptor = normalized["media_sources"]
    engine = embedding_engine()
    media_engine = MediaEmbeddingEngine(engine.registry, engine.runtime)
    kinds = {EXTENSIONS[p.suffix.lower()] for p in source_files(descriptor["source_path"])}
    models = []
    if kinds & {"image", "video"}:
        models.append(normalized.get("visual_model", "openai/clip-vit-base-patch32"))
    if "audio" in kinds:
        models.append(normalized.get("audio_model", "laion/clap-htsat-unfused"))
    key = (documents.document_fingerprint(path) if path else None,
           source_fingerprint(descriptor["source_path"], descriptor["annotation"]),
           index_config_identity(normalized),
           document_embedding_identity(normalized),
           tuple(media_engine.compatibility_identity(model) for model in models))
    from .storage_policy import ephemeral_cache_limits
    entries, budget, ttl = ephemeral_cache_limits()
    with _CACHE_LOCK:
        now = time.monotonic()
        for old_key, (_, stamp) in list(_CACHE.items()):
            if now - stamp >= ttl:
                _CACHE.pop(old_key)
        cached = _CACHE.get(key)
        if cached:
            _CACHE[key] = (cached[0], now)
            _CACHE.move_to_end(key)
            index = cached[0]
            if index.config == normalized:
                return index
            import copy
            adapter = copy.copy(index)
            adapter.config = normalized
            adapter.device = normalized.get("device", "GPU")
            if index.text:
                adapter.text = configured_adapter(index.text, normalized)
            return adapter
        index = NativeMediaIndex(path, normalized)
        size = index._store.disk_usage()
        if entries and ttl and size <= budget:
            _CACHE[key] = (index, now)
            while len(_CACHE) > entries or sum(value[0]._store.disk_usage() for value in _CACHE.values()) > budget:
                _CACHE.popitem(last=False)
        return index
