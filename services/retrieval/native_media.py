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
from .. import file_sources
from .media import DEFAULT_LIMITS, source_bytes, source_signature
from .multimodal import MultimodalService, MediaEmbeddingEngine
from .native import (NativeIndex, _NATIVE_OWNER, embedding_engine, normalize_config, storage_path,
                     index_config_identity, configured_adapter,
                     document_embedding_identity, _execution_kwargs, verify_result,
                     _INDEX_CACHE as _CACHE, _INDEX_LOCK as _CACHE_LOCK)
from .settings import load_settings
from .storage import RetrievalStore

EXTENSIONS = file_sources.MEDIA_EXTENSIONS


class _ConfiguredMediaEngine:
    """Apply native modality execution choices without changing public queries."""

    def __init__(self, engine, config):
        self.engine = engine
        self.config = config

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def embed(self, model, modality, inputs, device=None, cancel=None, config=None):
        profile = self.engine.registry.lookup(model)
        key = "audio_execution" if profile.backend == "clap" else "visual_execution"
        execution = self.config.get(key)
        if execution is None:
            return self.engine.embed(model, modality, inputs, device=device, cancel=cancel, config=config)
        options = {name: value for name, value in execution.items() if name != "device"}
        return self.engine.embed(model, modality, inputs, device=execution["device"],
                                 cancel=cancel, config=options)


def _native_media_engine(engine, config):
    registry = engine.registry
    if config.get("native_media_models"):
        from .models import native_media_registry
        registry = native_media_registry(registry, config["native_media_models"])
    media_engine = MediaEmbeddingEngine(registry=registry, runtime=engine.runtime)
    if config.get("visual_execution") or config.get("audio_execution"):
        return _ConfiguredMediaEngine(media_engine, config)
    return media_engine


def split_file_sources(files, config, *, sources=None):
    """Return (document path or None, config) for an explicit Load Files input."""
    path = documents.resolve_document_path(documents.descriptor_path(files))
    sources = file_sources.discover(files) if sources is None else sources
    result = dict(config)
    # Missing modality markers mean historical document RAG, not all-modality RAG.
    enabled = result.get("native_modalities", ["document"])
    selected = [source for source in sources if source.modality != "document"
                and source.modality in enabled]
    if selected:
        descriptor = dict(result.get("media_sources") or {"source_path": "", "annotation": ""})
        paths = list(descriptor.get("extra_paths", []))
        names = dict(descriptor.get("source_names", {}))
        for source in selected:
            value = str(source.path)
            if value != descriptor["source_path"] and value not in paths:
                paths.append(value)
            names[os.path.abspath(value)] = source.name
        revisions = dict(descriptor.get("source_revisions", {}))
        revisions.update((os.path.abspath(source.path), list(source.revision)) for source in selected)
        descriptor.update(extra_paths=paths, source_names=names, source_revisions=revisions)
        if not descriptor["source_path"]:
            descriptor["source_root"] = os.path.abspath(path)
        result["media_sources"] = descriptor
        _descriptor_sources(descriptor, result.get("native_modalities"))
    has_docs = "document" in enabled and any(source.modality == "document" for source in sources)
    return (path if has_docs else None), result


def file_sources_fingerprint(path):
    """Track document and media revisions, including mixed-folder membership."""
    try:
        return file_sources.fingerprint({"file_path": path})
    except (OSError, ValueError):
        return float("nan")


def _descriptor_sources(descriptor, modalities=None):
    if (not isinstance(descriptor, dict)
            or set(descriptor) - {"source_path", "annotation", "items", "extra_paths", "source_names", "source_root", "source_revisions"}
            or not isinstance(descriptor.get("source_path"), str)
            or not isinstance(descriptor.get("annotation"), str)
            or not isinstance(descriptor.get("extra_paths", []), list)
            or any(not isinstance(path, str) or not path.strip() for path in descriptor.get("extra_paths", []))):
        raise ValueError("Invalid native media descriptor.")
    names = descriptor.get("source_names", {})
    revisions = descriptor.get("source_revisions", {})
    if (("source_root" in descriptor and (
            not isinstance(descriptor["source_root"], str) or not descriptor["source_root"]))
            or not isinstance(names, dict) or len(names) > documents.MAX_FILES
            or any(not isinstance(key, str) or not isinstance(value, str)
                   or len(value) > 4096 or Path(value).is_absolute()
                   or ".." in Path(value).parts for key, value in names.items())):
        raise ValueError("Invalid relative media source names.")
    if (not isinstance(revisions, dict) or len(revisions) > documents.MAX_FILES
            or any(not isinstance(key, str) or not isinstance(value, (list, tuple))
                   or len(value) != 5 or any(type(part) is not int for part in value)
                   for key, value in revisions.items())):
        raise ValueError("Invalid attachment source revisions.")
    result, seen = [], {}
    paths = [(descriptor["source_path"], descriptor["annotation"])] if descriptor["source_path"] else []
    paths.extend((path, "") for path in descriptor.get("extra_paths", []))
    for path, annotation in paths:
        for source in source_files(path, modalities=modalities):
            key = os.path.abspath(source)
            expected = revisions.get(key)
            if expected is not None and tuple(expected) != file_sources.signature(source):
                raise ValueError("Attached media source changed after discovery.")
            if key in seen:
                if annotation and seen[key] != annotation:
                    raise ValueError("Conflicting annotations for the same media source.")
                continue
            seen[key] = annotation
            result.append((source, annotation))
    limits = {**DEFAULT_LIMITS, **load_settings()["media"]}
    if len(result) > limits["assets"]:
        raise ValueError("Media source workload exceeds configured limits.")
    return result


def attach_native_media(config, sources):
    """Attach bounded encoded native media to the existing mixed-index config.

    In-memory source bytes are retained only in an ephemeral collection. Callers
    remain responsible for converting host inputs into supported encoded media.
    """
    normalized = normalize_config(config)
    if normalized["persistence"]["persistence"] != "ephemeral":
        raise ValueError("In-memory media requires ephemeral retrieval.")
    if not isinstance(sources, (list, tuple)):
        raise ValueError("Invalid native media sources.")
    descriptor = normalized.get("media_sources")
    if descriptor is None:
        descriptor = {"source_path": "", "annotation": ""}
    if (not isinstance(descriptor, dict) or set(descriptor) - {"source_path", "annotation", "items", "extra_paths", "source_names", "source_root", "source_revisions"}
            or not isinstance(descriptor.get("source_path"), str)
            or not isinstance(descriptor.get("annotation"), str)
            or not isinstance(descriptor.get("items", []), list)):
        raise ValueError("Invalid native media descriptor.")
    limits = {**DEFAULT_LIMITS, **load_settings()["media"]}
    items = []
    seen = set()
    for item in [*descriptor.get("items", []), *sources]:
        if (not isinstance(item, dict) or set(item) - {"kind", "data", "annotation", "name",
                                                     "source_revision", "start", "end", "extraction_method",
                                                     "original_video_identity"}
                or item.get("kind") not in ("image", "video", "audio")
                or not isinstance(item.get("data"), bytes) or not item["data"]
                or len(item["data"]) > limits["source_bytes"]
                or not isinstance(item.get("annotation", ""), str)
                or len(item.get("annotation", "").encode("utf-8")) > limits["annotation_bytes"]):
            raise ValueError("Invalid or oversized native media source.")
        provenance = {key: item[key] for key in ("name", "source_revision", "start", "end",
                                                  "extraction_method", "original_video_identity")
                      if key in item}
        for key in ("name", "source_revision", "extraction_method", "original_video_identity"):
            if key in provenance and (not isinstance(provenance[key], str) or len(provenance[key]) > 256):
                raise ValueError("Invalid native media provenance.")
        for key in ("start", "end"):
            if key in provenance and (type(provenance[key]) not in (int, float)
                                      or not math.isfinite(provenance[key]) or provenance[key] < 0):
                raise ValueError("Invalid native media provenance.")
        if "start" in provenance and "end" in provenance and provenance["end"] <= provenance["start"]:
            raise ValueError("Invalid native media provenance interval.")
        key = (item["kind"], hashlib.sha256(item["data"]).digest(), item.get("annotation", ""),
               json.dumps(provenance, sort_keys=True))
        if key not in seen:
            seen.add(key)
            items.append({"kind": item["kind"], "data": item["data"],
                          "annotation": item.get("annotation", ""), **provenance})
    paths = _descriptor_sources(descriptor, normalized.get("native_modalities"))
    if len(items) + len(paths) > limits["assets"]:
        raise ValueError("Media source workload exceeds configured limits.")
    if not items and not paths:
        raise ValueError("No native media sources were supplied.")
    normalized["media_sources"] = dict(descriptor, items=items)
    return normalized


def source_files(source_path, *, modalities=None):
    resolved = documents.resolve_document_path(source_path)
    if resolved is None:
        raise ValueError("Media source is unavailable.")
    path = Path(resolved)
    if any(documents._link_or_junction(part) for part in (path, *path.parents)):
        raise ValueError("Media source links are not permitted.")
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
        if modalities is not None and EXTENSIONS[item.suffix.lower()] not in modalities:
            continue
        size = item.stat().st_size
        total += size
        if len(result) >= limits["assets"] or size > limits["source_bytes"] or total > limits["source_bytes"] * limits["assets"]:
            raise ValueError("Media source workload exceeds configured limits.")
        result.append(item)
    if not result and modalities is None:
        raise ValueError("No supported image, video or PCM WAV sources were found.")
    return result


def source_fingerprint(source_path, annotation="", *, modalities=None):
    digest = hashlib.sha256(annotation.encode("utf-8"))
    limits = {**DEFAULT_LIMITS, **load_settings()["media"]}
    policy = limits.get("source_policy", "strict")
    for path in source_files(source_path, modalities=modalities):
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


def descriptor_fingerprint(descriptor, modalities=None):
    _descriptor_sources(descriptor, modalities)
    base = (source_fingerprint(descriptor["source_path"], descriptor["annotation"], modalities=modalities)
            if descriptor["source_path"] else hashlib.sha256(descriptor["annotation"].encode("utf-8")).hexdigest())
    if not descriptor.get("extra_paths"):
        return base
    digest = hashlib.sha256(base.encode("ascii"))
    for path in descriptor["extra_paths"]:
        digest.update(source_fingerprint(path, "", modalities=modalities).encode("ascii"))
    digest.update(json.dumps(descriptor.get("source_names", {}), sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def native_image_sources(image, *, interrupt=None):
    """Encode a bounded Comfy IMAGE batch with the existing PNG pipeline."""
    import base64
    from ..images import encode_batch
    limits = {**DEFAULT_LIMITS, **load_settings()["media"]}
    shape = getattr(image, "shape", ())
    if len(shape) != 4 or not 1 <= int(shape[0]) <= limits["assets"]:
        raise ValueError("Native image batch exceeds the media asset limit.")
    parts, _ = encode_batch(image, {"image_config": {"max_megapixels": 0.0,
                                                      "image_labels": False,
                                                      "include_metadata": False}},
                            interrupt=interrupt)
    result = []
    for part in parts:
        url = part["image_url"]["url"]
        prefix = "data:image/png;base64,"
        if not url.startswith(prefix):
            raise ValueError("Unexpected native image encoding.")
        data = base64.b64decode(url[len(prefix):], validate=True)
        if len(data) > limits["source_bytes"]:
            raise ValueError("Native image exceeds the media source byte limit.")
        result.append({"kind": "image", "data": data, "extraction_method": "native_image_png"})
    return result


def native_video_sources(video, video_config=None, *, interrupt=None):
    """Sample host VIDEO as image assets; provenance identifies original frame times."""
    from .. import video as video_service
    from ..video_content import source_identity
    limits = {**DEFAULT_LIMITS, **load_settings()["media"]}
    prepared = video_service.prepare_video(video, video_config, available_frames=limits["video_frames"],
                                           available_bytes=limits["source_bytes"], interrupt=interrupt)
    identity = source_identity(video, {}, interrupt)
    if not isinstance(identity, str) or not identity:
        raise ValueError("Cannot establish native video source identity.")
    result = []
    for frame in prepared.frames:
        if len(frame.png_bytes) > limits["source_bytes"]:
            raise ValueError("Native video frame exceeds the media source byte limit.")
        result.append({"kind": "image", "data": frame.png_bytes,
                       "original_video_identity": identity, "start": frame.timestamp,
                       "extraction_method": "video_sampled_frame"})
    return result


class NativeMediaIndex:
    """One mixed collection; no reinterpretation of document/image/video sockets."""
    def __init__(self, path, config):
        self.config = normalize_config(config)
        descriptor = self.config.get("media_sources")
        if (not isinstance(descriptor, dict) or set(descriptor) - {"source_path", "annotation", "items", "extra_paths", "source_names", "source_root", "source_revisions"}
                or not isinstance(descriptor.get("source_path"), str)
                or not isinstance(descriptor.get("annotation"), str)):
            raise ValueError("Connect a valid LLM Media Sources descriptor.")
        if "items" in descriptor:
            self.config = attach_native_media(self.config, [])
            descriptor = self.config["media_sources"]
        self.device = self.config.get("device", "CPU")
        self._lock = threading.RLock()
        self.text = NativeIndex(path, config, defer_build=True) if path is not None else None
        self.engine = embedding_engine()
        self.engine.registry.refresh()
        self.media_engine = _native_media_engine(self.engine, self.config)
        self.limits = load_settings()["media"]
        mode = self.config["persistence"]["persistence"]
        self.database = (self.text.database if self.text else
                         ":memory:" if mode == "ephemeral" else str(storage_path(self.config)))
        self._store = self.text._store if self.text else None
        store = self._store or RetrievalStore(self.database, check_same_thread=mode != "ephemeral")
        published = False
        try:
            if self.text:
                self.collection_id = self.text.collection_id
            else:
                key = self.config["persistence"].get("collection_name") or descriptor.get("source_root") or str(
                    documents.resolve_document_path(descriptor["source_path"])
                    if descriptor["source_path"] else "in-memory")
                name = "native:" + mode + ":media:" + key
                found = [c for c in store.list_collections(_NATIVE_OWNER) if c["name"] == name]
                self.collection_id = found[0]["id"] if found else store.create_collection(_NATIVE_OWNER, name)
            service = MultimodalService(store, self.media_engine, limits=self.limits)
            self.asset_ids = []
            self.kinds = set()
            self.video_asset_ids = set()
            admitted = {}
            sources = _descriptor_sources(descriptor, self.config.get("native_modalities"))
            selected_paths = {os.path.abspath(source) for source, _ in sources}
            # Reconcile before admission so replacement works at quota. Roll
            # back the entire media update if preparation or inference fails.
            with store.transaction():
                if service._has_schema():
                    for old in list(store.db.execute(
                            "SELECT id,source_path,kind FROM retrieval_media_assets WHERE collection_id=?",
                            (self.collection_id,))):
                        enabled = self.config.get("native_modalities")
                        if (old["source_path"] not in selected_paths
                                and (enabled is None or old["kind"] in enabled)):
                            service.delete(_NATIVE_OWNER, self.collection_id, old["id"])
                for source, annotation in sources:
                    kind = EXTENSIONS[source.suffix.lower()]
                    manifest = service.ingest_local(
                        _NATIVE_OWNER, self.collection_id, source, kind, annotation)
                    expected = descriptor.get("source_revisions", {}).get(os.path.abspath(source))
                    if expected is not None and tuple(expected) != file_sources.signature(source):
                        raise ValueError("Attached media source changed during ingestion.")
                    relative_name = descriptor.get("source_names", {}).get(os.path.abspath(source))
                    if relative_name:
                        provenance = {"name": relative_name, "source_revision": manifest["fingerprint"]}
                        row = store.db.execute(
                            "SELECT manifest FROM retrieval_media_assets WHERE id=? AND collection_id=?",
                            (manifest["asset_id"], self.collection_id)).fetchone()
                        stored = json.loads(row["manifest"])
                        if stored.get("native_provenance") != [provenance]:
                            stored["native_provenance"] = [provenance]
                            store.db.execute(
                                "UPDATE retrieval_media_assets SET manifest=? WHERE id=? AND collection_id=?",
                                (json.dumps(stored), manifest["asset_id"], self.collection_id))
                    model = self.config.get("audio_model", "laion/clap-htsat-unfused") if kind == "audio" else self.config.get(
                        "visual_model", "openai/clip-vit-base-patch32")
                    service.index(_NATIVE_OWNER, self.collection_id, manifest["asset_id"], model, device=self.device)
                    self.asset_ids.append(manifest["asset_id"])
                    self.kinds.add(kind)
                    if kind == "video":
                        self.video_asset_ids.add(manifest["asset_id"])
                    admitted[(kind, manifest["fingerprint"], annotation)] = manifest["asset_id"]
                for item in descriptor.get("items", []):
                    kind = item["kind"]
                    digest = hashlib.sha256(item["data"]).hexdigest()
                    key = (kind, digest, item["annotation"])
                    if key in admitted:
                        manifest = service.manifest(_NATIVE_OWNER, self.collection_id, admitted[key])
                    else:
                        manifest = service.ingest_bytes(
                            _NATIVE_OWNER, self.collection_id, item["data"], kind, item["annotation"])
                        admitted[key] = manifest["asset_id"]
                    provenance = {key: item[key] for key in ("name", "source_revision", "start", "end",
                                                              "extraction_method", "original_video_identity")
                                  if key in item}
                    if provenance:
                        row = store.db.execute("SELECT manifest FROM retrieval_media_assets WHERE id=? AND collection_id=?",
                                               (manifest["asset_id"], self.collection_id)).fetchone()
                        stored = json.loads(row["manifest"])
                        values = stored.setdefault("native_provenance", [])
                        if provenance not in values:
                            values.append(provenance)
                            store.db.execute("UPDATE retrieval_media_assets SET manifest=? WHERE id=? AND collection_id=?",
                                             (json.dumps(stored), manifest["asset_id"], self.collection_id))
                    model = self.config.get("audio_model", "laion/clap-htsat-unfused") if kind == "audio" else self.config.get(
                        "visual_model", "openai/clip-vit-base-patch32")
                    service.index(_NATIVE_OWNER, self.collection_id, manifest["asset_id"], model, device=self.device)
                    if manifest["asset_id"] not in self.asset_ids:
                        self.asset_ids.append(manifest["asset_id"])
                    self.kinds.add(kind)
                    if kind == "video" or provenance.get("extraction_method") == "video_sampled_frame":
                        self.video_asset_ids.add(manifest["asset_id"])
                        self.kinds.add("video")
            if self.text:
                self.text._build(store)
            elif (("native_modalities" not in self.config or "document" in self.config["native_modalities"])
                  and store.list_documents(_NATIVE_OWNER, self.collection_id)):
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
            published = True
        finally:
            if not published and self._store is not None:
                self._store.close()
            elif store is not None and store is not self._store:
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
                if intent in ("image", "audio"):
                    filters["kind"] = intent
                scope = frozenset(self.video_asset_ids if intent == "video" else self.asset_ids)
                media = service.search(
                    _NATIVE_OWNER, self.collection_id, queries,
                    limit=min(top_k, self.config.get("media_limit", 4)), device=self.device,
                    max_context_bytes=self.config["context_bytes"],
                    filters=filters, asset_scope=scope) if queries else []
                for hit in media:
                    manifest = service.manifest(_NATIVE_OWNER, self.collection_id, hit["asset_id"])
                    provenance = manifest.get("native_provenance", [])
                    if provenance:
                        hit["native_provenance"] = provenance
                        if hit["kind"] == "image" and any(
                                item.get("extraction_method") == "video_sampled_frame" for item in provenance):
                            hit["logical_modality"] = "video"
                        original_segments = []
                        for source in provenance:
                            if "start" not in source:
                                continue
                            for match in hit.get("matches", []):
                                segment = match.get("segment")
                                if segment is not None:
                                    start = source["start"] + segment["start"]
                                    end = min(source.get("end", float("inf")), source["start"] + segment["end"])
                                    if end > start:
                                        original_segments.append({"source_revision": source.get("source_revision"),
                                                                  "original_video_identity": source.get("original_video_identity"),
                                                                  "start": start, "end": end})
                        if original_segments:
                            hit["original_segments"] = original_segments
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
    if "items" in normalized.get("media_sources", {}):
        return NativeMediaIndex(path, normalized)
    if normalized["persistence"]["persistence"] != "ephemeral":
        return NativeMediaIndex(path, normalized)
    descriptor = normalized["media_sources"]
    engine = embedding_engine()
    media_engine = _native_media_engine(engine, normalized)
    sources = _descriptor_sources(descriptor, normalized.get("native_modalities"))
    kinds = {EXTENSIONS[p.suffix.lower()] for p, _ in sources}
    models = []
    if kinds & {"image", "video"}:
        models.append(normalized.get("visual_model", "openai/clip-vit-base-patch32"))
    if "audio" in kinds:
        models.append(normalized.get("audio_model", "laion/clap-htsat-unfused"))
    key = (documents.document_fingerprint(path) if path else None,
           descriptor_fingerprint(descriptor, normalized.get("native_modalities")),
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
            adapter.media_engine = media_engine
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
