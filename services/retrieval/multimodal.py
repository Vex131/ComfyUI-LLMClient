"""Local multimodal retrieval; media spaces are never compared across identities."""
import io
import json
import math
import uuid
import functools
import heapq
import os
import threading
from collections import OrderedDict

from . import media
from .models import DEFAULT_REGISTRY, ModelProfile, cached_model_identity as model_identity, profile_identity
from .runtime import SHARED_RUNTIME, check_cancel, resolve_device


MEDIA_PROFILES = {
    p.id: p for p in (
        ModelProfile("openai/clip-vit-base-patch32", "multimodal", "clip", 512, 77),
        ModelProfile("google/siglip-base-patch16-224", "multimodal", "siglip", 768, 64),
        ModelProfile("laion/clap-htsat-unfused", "multimodal", "clap", 512, 77),
        ModelProfile("openai/whisper-tiny", "transcription", "whisper", max_tokens=448),
    )
}

_SOURCE_CACHE = OrderedDict()
_SOURCE_CACHE_LOCK = threading.Lock()
_SOURCE_CACHE_ENTRIES = 256


def _index_operation(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        from .storage_policy import indexing_slot
        with indexing_slot():
            return function(*args, **kwargs)
    return wrapped


def _load(profile, device, actual_device=None):
    from transformers import AutoProcessor, CLIPModel, SiglipModel, ClapModel
    cls = {"clip": CLIPModel, "siglip": SiglipModel, "clap": ClapModel}[profile.backend]
    processor = AutoProcessor.from_pretrained(profile.path, local_files_only=True, trust_remote_code=False)
    model = cls.from_pretrained(profile.path, local_files_only=True, trust_remote_code=False)
    return processor, model.to(actual_device or resolve_device(device)).eval()


def _load_whisper(profile, device, actual_device=None):
    from transformers import AutoProcessor, WhisperForConditionalGeneration, pipeline
    processor = AutoProcessor.from_pretrained(profile.path, local_files_only=True, trust_remote_code=False)
    model = WhisperForConditionalGeneration.from_pretrained(
        profile.path, local_files_only=True, trust_remote_code=False)
    return pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
                    feature_extractor=processor.feature_extractor, device=actual_device or resolve_device(device))


def _normalized(row, expected=None):
    row = [float(x) for x in row]
    if not row or len(row) > 4096 or (expected and len(row) != expected) or any(not math.isfinite(x) for x in row):
        raise ValueError("Invalid embedding vector.")
    norm = math.sqrt(sum(x * x for x in row))
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("Invalid embedding vector.")
    return [x / norm for x in row]


class MediaEmbeddingEngine:
    max_batch_size = 16
    def __init__(self, registry=None, runtime=None, backend_factory=None):
        self.registry = registry or DEFAULT_REGISTRY
        self.runtime = runtime or SHARED_RUNTIME
        self.backend_factory = backend_factory or _load

    def compatibility_identity(self, model):
        profile = self.registry.lookup(model)
        if profile.kind != "multimodal" or profile.backend not in ("clip", "siglip", "clap"):
            raise ValueError("Model is not a multimodal embedding model.")
        return profile_identity(model_identity(profile.path), profile, {"normalized": True, "media_policy": 1})

    def _execution(self, profile, device, config):
        from .settings import merge_execution_config, resolve_execution
        selection = resolve_execution(profile, profile.kind, merge_execution_config(config or {}, device))
        if selection["precision"] != "model-default":
            raise ValueError("Explicit media precision is unsupported.")
        name = selection.get("execution_profile")
        actual = self.runtime.resolve_model_device(profile, selection["device"], name)
        return selection["device"], name, actual

    def embed(self, model, modality, inputs, device=None, cancel=None, config=None):
        profile = self.registry.lookup(model)
        if profile.kind != "multimodal" or profile.backend not in ("clip", "siglip", "clap"):
            raise ValueError("Model is not a multimodal embedding model.")
        if modality not in (("text", "audio") if profile.backend == "clap" else ("text", "image")):
            raise ValueError("Modality is incompatible with model.")
        if not isinstance(inputs, (list, tuple)) or not 1 <= len(inputs) <= self.max_batch_size:
            raise ValueError("Invalid multimodal batch.")
        if modality == "text" and any(not isinstance(t, str) or not t or len(t.encode("utf-8")) > 32768 for t in inputs):
            raise ValueError("Invalid text input.")
        revision = model_identity(profile.path)
        identity = profile_identity(revision, profile, {"normalized": True, "media_policy": 1})
        device, name, actual = self._execution(profile, device, config)
        key = (profile.source or profile.id, revision, device, "multimodal", actual, profile.backend)
        loader = (lambda p, d: _load(p, d, actual)) if self.backend_factory is _load else self.backend_factory
        with self.runtime.lease(key, profile, device, loader, cancel, execution_profile=name) as backend:
            check_cancel(cancel)
            processor, network = backend
            import torch
            if modality == "text":
                counts = processor.tokenizer(list(inputs), add_special_tokens=True, truncation=False)["input_ids"]
                if any(len(ids) > profile.max_tokens for ids in counts):
                    raise ValueError("Text exceeds model token limit.")
                batch = processor(text=list(inputs), return_tensors="pt",
                                  padding="max_length" if profile.backend == "siglip" else True,
                                  truncation=False)
            elif modality == "image":
                batch = processor(images=list(inputs), return_tensors="pt")
            else:
                # Segments are at most 10 seconds, avoiding random long-audio crops.
                if any(len(a) == 0 or len(a) > 480000 for a in inputs):
                    raise ValueError("Audio segment exceeds 10 seconds.")
                batch = processor(audio=list(inputs), sampling_rate=48000, return_tensors="pt")
            batch = {k: v.to(actual) for k, v in batch.items()}
            with torch.inference_mode():
                output = getattr(network, "get_" + modality + "_features")(**batch)
            if hasattr(output, "pooler_output"):
                output = output.pooler_output
            rows = output.detach().cpu().tolist()
            if len(rows) != len(inputs):
                raise ValueError("Incomplete embedding output.")
            vectors = [_normalized(row, profile.dimensions) for row in rows]
            check_cancel(cancel)
            if model_identity(profile.path) != revision:
                raise ValueError("Model changed during multimodal inference.")
        return {"model": model, "identity": identity, "dimensions": len(vectors[0]), "vectors": vectors,
                "device": actual}

    def transcribe(self, model, samples, device=None, cancel=None, config=None):
        profile = self.registry.lookup(model)
        if profile.kind != "transcription" or profile.backend != "whisper":
            raise ValueError("Model is not a transcription model.")
        if not 0 < len(samples) <= 16000 * 120:
            raise ValueError("Invalid transcription duration.")
        revision = model_identity(profile.path)
        identity = profile_identity(revision, profile, {"media_policy": 1, "timestamps": True})
        device, name, actual = self._execution(profile, device, config)
        with self.runtime.lease((profile.source or profile.id, revision, device, "transcription", actual),
                                profile, device, lambda p, d: _load_whisper(p, d, actual),
                                cancel, execution_profile=name) as transcriber:
            check_cancel(cancel)
            result = transcriber({"array": samples, "sampling_rate": 16000},
                                 return_timestamps=True, chunk_length_s=30)
            check_cancel(cancel)
        if model_identity(profile.path) != revision:
            raise ValueError("Model changed during transcription.")
        segments = []
        for chunk in result.get("chunks", []):
            start, end = chunk.get("timestamp", (None, None))
            text = chunk.get("text")
            if (not isinstance(text, str) or not isinstance(start, (int, float))
                    or not isinstance(end, (int, float)) or not math.isfinite(start)
                    or not math.isfinite(end) or start < 0 or end < start
                    or end > len(samples) / 16000 + 0.1):
                raise ValueError("Invalid transcription timestamps.")
            segments.append({"start": float(start), "end": float(end), "text": text})
        if len(segments) > 10000 or sum(len(s["text"].encode("utf-8")) for s in segments) > 1024 * 1024:
            raise ValueError("Transcription exceeds output budget.")
        return {"model": model, "identity": identity, "segments": segments}


class MultimodalService:
    def __init__(self, store, engine=None, limits=None, extractors=None):
        self.store = store
        self.engine = engine or MediaEmbeddingEngine()
        from .media_extraction import validate_adapters
        self.extractors = validate_adapters(extractors or {})
        if limits is None:
            from .settings import load_settings
            limits = load_settings()["media"]
        limits = dict(limits)
        self.source_policy = limits.pop("source_policy", "strict")
        self.immutable_revisions = limits.pop("immutable_revisions", {})
        if self.source_policy not in ("strict", "metadata", "immutable_revision"):
            raise ValueError("Invalid media source policy.")
        if (not isinstance(self.immutable_revisions, dict) or any(
                not isinstance(path, str) or not os.path.isabs(path)
                or not isinstance(revision, str) or len(revision) != 64
                or any(c not in "0123456789abcdef" for c in revision)
                for path, revision in self.immutable_revisions.items())):
            raise ValueError("Invalid media immutable revisions.")
        self.limits = dict(media.DEFAULT_LIMITS)
        if limits:
            if set(limits) - set(self.limits):
                raise ValueError("Unknown media limit.")
            self.limits.update(limits)
        if any(type(v) is not int or v <= 0 for v in self.limits.values()):
            raise ValueError("Invalid media limits.")
    def _has_schema(self):
        return self.store.db.execute(
            "SELECT count(*) FROM sqlite_master WHERE type='table' AND name IN (?,?)",
            ("retrieval_media_assets", "retrieval_media_vectors")).fetchone()[0] == 2

    def _ensure_schema(self):
        if self._has_schema():
            return
        # Independent additive schema; no user_version change or data backfill.
        with self.store.transaction():
            self.store.db.execute("""CREATE TABLE IF NOT EXISTS retrieval_media_assets(
                id TEXT PRIMARY KEY, collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
                kind TEXT NOT NULL, mime TEXT NOT NULL, fingerprint TEXT NOT NULL,
                source BLOB, source_path TEXT, manifest TEXT NOT NULL, document_id TEXT)""")
            self.store.db.execute("""CREATE TABLE IF NOT EXISTS retrieval_media_vectors(
                asset_id TEXT NOT NULL REFERENCES retrieval_media_assets(id) ON DELETE CASCADE,
                identity TEXT NOT NULL, ordinal INTEGER NOT NULL, timestamp REAL,
                vector TEXT NOT NULL, PRIMARY KEY(asset_id,identity,ordinal))""")
            self.store.db.execute("CREATE INDEX IF NOT EXISTS retrieval_media_collection ON retrieval_media_assets(collection_id)")

    def _asset(self, owner, collection_id, asset_id):
        self.store._collection(owner, collection_id)
        if not self._has_schema():
            raise KeyError("media asset not found")
        row = self.store.db.execute("SELECT * FROM retrieval_media_assets WHERE id=? AND collection_id=?",
                                    (asset_id, collection_id)).fetchone()
        if row is None:
            raise KeyError("media asset not found")
        return row

    def manifest(self, owner, collection_id, asset_id):
        row = self._asset(owner, collection_id, asset_id)
        return dict(json.loads(row["manifest"]), asset_id=row["id"], document_id=row["document_id"])

    def get_asset(self, owner, collection_id, asset_id):
        row = self._asset(owner, collection_id, asset_id)
        if row["kind"] == "video":
            raise ValueError("Whole-video attachments are not supported.")
        return self._read_source(row), row["mime"]

    def validate_document_sources(self, owner, collection_id, document_ids):
        """Return provenance for requested media documents, or None when stale.

        Non-media documents are omitted. Only selected sources are read; callers
        must exclude entries mapped to None, including neighboring passages.
        """
        self.store._collection(owner, collection_id)
        if not self._has_schema() or not document_ids:
            return {}
        result = {}
        cache = {}
        verified_bytes = 0
        for document_id in set(document_ids):
            document = self.store.db.execute(
                "SELECT source,content_hash FROM documents WHERE collection_id=? AND id=?",
                (collection_id, document_id)).fetchone()
            if document is None or not document["source"].startswith("media:"):
                continue
            parts = document["source"].split(":")
            if len(parts) not in (2, 3) or (len(parts) == 3 and parts[2] not in
                                           ("transcript", "callback_transcript", "ocr", "caption")):
                result[document_id] = None
                continue
            asset_id = parts[1]
            if asset_id not in cache:
                try:
                    asset = self._asset(owner, collection_id, asset_id)
                    verified_bytes += json.loads(asset["manifest"])["bytes"]
                    if (verified_bytes > self.limits["verification_bytes"]
                            or len(cache) >= self.limits["verification_assets"]):
                        raise RuntimeError("Media source verification limit exceeded; incomplete source coverage.")
                    self._verify_source(asset)
                    cache[asset_id] = (asset, json.loads(asset["manifest"]))
                except (KeyError, ValueError, OSError):
                    cache[asset_id] = None
            entry = cache[asset_id]
            result[document_id] = None
            if entry is None:
                continue
            asset, manifest = entry
            if manifest.get("fingerprint") != asset["fingerprint"]:
                continue
            base = {"asset_id": asset_id, "modality": asset["kind"],
                    "source_revision": asset["fingerprint"]}
            if len(parts) == 2 and asset["document_id"] == document_id:
                if manifest.get("annotation_document_hash", document["content_hash"]) == document["content_hash"]:
                    result[document_id] = dict(base, derivative_type="human_annotation", generated=False)
            elif len(parts) == 3:
                derivative = next((d for d in manifest.get("derivatives", [])
                                   if d.get("document_id") == document_id
                                   and d.get("source_fingerprint") == asset["fingerprint"]), None)
                if derivative and derivative.get("document_hash", document["content_hash"]) == document["content_hash"]:
                    dtype = {"ocr": "ocr", "caption": "caption"}.get(parts[2], "speech_transcription")
                    result[document_id] = dict(base, derivative_type=dtype,
                                               generated=True, model=derivative["model"],
                                               revision=derivative["identity"])
        return result

    def _read_source(self, row):
        if row["source_path"] is not None:
            try:
                data = media.source_bytes(row["source_path"], self.limits["source_bytes"])
            except OSError as exc:
                raise ValueError("Media source is unavailable.") from exc
        else:
            data = bytes(row["source"])
        if media.fingerprint(data) != row["fingerprint"]:
            raise ValueError("Media source changed; re-ingest and re-index.")
        return data

    def _verify_source(self, row):
        """Verify an evidence source under the configured trusted policy."""
        path = row["source_path"]
        if self.source_policy == "strict" or path is None:
            self._read_source(row)
            return
        path = os.path.abspath(path)
        if (self.source_policy == "immutable_revision"
                and self.immutable_revisions.get(path) != row["fingerprint"]):
            raise ValueError("Media source lacks its immutable revision pin.")
        before = media.source_signature(path)
        if before[2] > self.limits["source_bytes"]:
            raise ValueError("Media source exceeds the byte limit.")
        key = (path, row["fingerprint"], before)
        with _SOURCE_CACHE_LOCK:
            cached = key in _SOURCE_CACHE
            if cached:
                _SOURCE_CACHE.move_to_end(key)
        if not cached:
            self._read_source(row)
        if media.source_signature(path) != before:
            raise ValueError("Media source changed during verification.")
        if not cached:
            with _SOURCE_CACHE_LOCK:
                _SOURCE_CACHE[key] = None
                _SOURCE_CACHE.move_to_end(key)
                while len(_SOURCE_CACHE) > _SOURCE_CACHE_ENTRIES:
                    _SOURCE_CACHE.popitem(last=False)

    def ingest_local(self, owner, collection_id, path, kind, annotation="", copy_source=False):
        import os
        self.store._collection(owner, collection_id)
        path = os.path.abspath(os.fspath(path))
        if self.source_policy != "strict" and not copy_source and self._has_schema():
            annotation_digest = media.fingerprint(annotation.encode("utf-8")) if isinstance(annotation, str) else None
            for row in self.store.db.execute(
                    "SELECT * FROM retrieval_media_assets WHERE collection_id=? AND source_path=? AND kind=?",
                    (collection_id, path, kind)):
                manifest = json.loads(row["manifest"])
                if manifest.get("annotation_fingerprint") == annotation_digest:
                    try:
                        self._verify_source(row)
                    except (ValueError, OSError):
                        break
                    return self.manifest(owner, collection_id, row["id"])
        data = media.source_bytes(path, self.limits["source_bytes"])
        return self._ingest(owner, collection_id, data, kind, annotation, None if copy_source else path)

    def ingest_bytes(self, owner, collection_id, data, kind, annotation=""):
        if not isinstance(data, bytes) or not data or len(data) > self.limits["source_bytes"]:
            raise ValueError("Invalid media source.")
        return self._ingest(owner, collection_id, data, kind, annotation, None)

    def replace_bytes(self, owner, collection_id, asset_id, data, kind, expected_revision=None):
        """Atomically replace an asset without touching a referenced original."""
        if not isinstance(data, bytes) or not data or len(data) > self.limits["source_bytes"]:
            raise ValueError("Invalid media source.")
        with self.store.transaction():
            old = self._asset(owner, collection_id, asset_id)
            if expected_revision is not None and expected_revision != old["fingerprint"]:
                raise ValueError("Media revision mismatch.")
            self.delete(owner, collection_id, asset_id)
            return self._ingest(owner, collection_id, data, kind, "", None)

    def _ingest(self, owner, collection_id, data, kind, annotation, path):
        self.store._collection(owner, collection_id)
        if kind not in ("image", "audio", "video") or not isinstance(annotation, str):
            raise ValueError("Invalid media request.")
        if len(annotation.encode("utf-8")) > self.limits["annotation_bytes"]:
            raise ValueError("Annotation exceeds byte limit.")
        digest = media.fingerprint(data)
        annotation_digest = media.fingerprint(annotation.encode("utf-8"))
        self._ensure_schema()
        prior = None
        for candidate in self.store.db.execute(
                "SELECT id,source_path,fingerprint,manifest,document_id FROM retrieval_media_assets "
                "WHERE collection_id=? AND kind=?", (collection_id, kind)):
            old_manifest = json.loads(candidate["manifest"])
            if (candidate["fingerprint"] == digest and candidate["source_path"] == path
                    and old_manifest.get("annotation_fingerprint") == annotation_digest):
                return self.manifest(owner, collection_id, candidate["id"])
            if path is not None and candidate["source_path"] == path:
                prior = dict(candidate)
        if kind == "image":
            decoded = media.image(data, self.limits)
            details = {"width": decoded.width, "height": decoded.height}
            mime = "application/octet-stream"
        elif kind == "audio":
            from ..audio import iter_segments
            duration = 0
            for segment in iter_segments(data, max_duration=self.limits["duration_seconds"],
                                         max_source_bytes=self.limits["source_bytes"]):
                duration = segment.end
            if not duration:
                raise ValueError("Audio source is empty.")
            details = {"duration": duration}
            mime = "audio/wav" if data.startswith(b"RIFF") and data[8:12] == b"WAVE" else "application/octet-stream"
        else:
            frames, duration, coverage = media.video(data, self.limits, with_coverage=True)
            details, mime = {"duration": duration, "frame_count": len(frames), "temporal": False,
                             "coverage": coverage}, "application/octet-stream"
        ident = uuid.uuid4().hex
        manifest = {"kind": kind, "fingerprint": digest, "source_revision": digest, "bytes": len(data),
                    "details": details, "derivatives": [], "annotation": bool(annotation),
                    "annotation_source_revision": digest if annotation else None,
                    "annotation_fingerprint": annotation_digest}
        with self.store.transaction():
            self.store._collection(owner, collection_id)
            if prior is not None:
                self.delete(owner, collection_id, prior["id"])
            owned = list(self.store.db.execute("""SELECT a.id,a.manifest FROM retrieval_media_assets a
                JOIN collections c ON c.id=a.collection_id WHERE c.owner=?""", (owner,)))
            count = len(owned)
            if count >= self.limits["assets"]:
                raise ValueError("Media asset quota exceeded.")
            self.store.check_source_quota(owner, 1, len(data))
            self.store.db.execute("INSERT INTO retrieval_media_assets VALUES(?,?,?,?,?,?,?,?,NULL)",
                                  (ident, collection_id, kind, mime, manifest["fingerprint"],
                                   data if path is None else None, path, json.dumps(manifest)))
            if annotation:
                document_id = self.store.put_document(owner, collection_id, "media:" + ident, [annotation])
                manifest["annotation_document_hash"] = self.store.db.execute(
                    "SELECT content_hash FROM documents WHERE id=?", (document_id,)).fetchone()[0]
                self.store.db.execute("UPDATE retrieval_media_assets SET document_id=?,manifest=? WHERE id=?",
                                      (document_id, json.dumps(manifest), ident))
        return self.manifest(owner, collection_id, ident)

    def delete(self, owner, collection_id, asset_id):
        """Remove an asset and only its owned annotation/transcript documents."""
        with self.store.transaction():
            row = self._asset(owner, collection_id, asset_id)
            documents = {d["document_id"] for d in json.loads(row["manifest"])["derivatives"]
                         if d.get("document_id")}
            if row["document_id"]:
                documents.add(row["document_id"])
            for document in documents:
                if self.store.db.execute("SELECT 1 FROM documents WHERE id=? AND collection_id=?",
                                         (document, collection_id)).fetchone():
                    self.store.delete_document(owner, collection_id, document)
            self.store.db.execute("DELETE FROM retrieval_media_assets WHERE id=? AND collection_id=?",
                                  (asset_id, collection_id))

    @_index_operation
    def index(self, owner, collection_id, asset_id, model, device="CPU", cancel=None, before_publish=None,
              force=False):
        check_cancel(cancel)
        row = self._asset(owner, collection_id, asset_id)
        data, kind = self._read_source(row), row["kind"]
        identity = self.engine.compatibility_identity(model)
        existing = next((d for d in json.loads(row["manifest"])["derivatives"]
                         if d["identity"] == identity and d["modality"] in ("image", "audio")), None)
        if existing and not force:
            count = self.store.db.execute("SELECT count(*) FROM retrieval_media_vectors WHERE asset_id=? AND identity=?",
                                          (asset_id, identity)).fetchone()[0]
            if count == existing["count"]:
                if before_publish is not None:
                    with self.store.transaction():
                        current = self._asset(owner, collection_id, asset_id)
                        self._read_source(current)
                        check_cancel(cancel)
                        if self.engine.compatibility_identity(model) != identity:
                            raise ValueError("Model changed during indexing.")
                        if self.store.db.execute("SELECT count(*) FROM retrieval_media_vectors WHERE asset_id=? AND identity=?",
                                                 (asset_id, identity)).fetchone()[0] != existing["count"]:
                            raise ValueError("Media index changed before publication.")
                        before_publish(self.store, asset_id)
                return self.manifest(owner, collection_id, asset_id)
        timestamps = []
        if kind == "image":
            inputs, modality, timestamps = [media.image(data, self.limits)], "image", [None]
        elif kind == "video":
            frames, _ = media.video(data, self.limits)
            modality = "image"
            # Sampling limits describe coverage, not an inference batch limit.
            batch_size = getattr(self.engine, "max_batch_size", 16)
            if type(batch_size) is not int or batch_size < 1:
                raise ValueError("Invalid media embedding batch limit.")
            batch_size = min(16, batch_size)
            vectors, dimensions = [], None
            for offset in range(0, len(frames), batch_size):
                check_cancel(cancel)
                if self.engine.compatibility_identity(model) != identity:
                    raise ValueError("Model changed during indexing.")
                batch = frames[offset:offset + batch_size]
                inputs = []
                try:
                    for _, raw in batch:
                        inputs.append(media.image(raw, self.limits))
                    part = self.engine.embed(model, modality, inputs, device=device, cancel=cancel)
                finally:
                    for image in inputs:
                        image.close()
                check_cancel(cancel)
                if (part["identity"] != identity or len(part["vectors"]) != len(batch)
                        or (dimensions is not None and part["dimensions"] != dimensions)):
                    raise ValueError("Inconsistent media vectors.")
                dimensions = part["dimensions"]
                vectors.extend(_normalized(v, dimensions) for v in part["vectors"])
                timestamps.extend(stamp for stamp, _ in batch)
            if not vectors:
                raise ValueError("Video source has no selected frames.")
            result = {"identity": identity, "dimensions": dimensions, "vectors": vectors}
        else:
            from ..audio import iter_segments
            audio_vectors = []
            dimensions = None
            for segment in iter_segments(data, max_duration=self.limits["duration_seconds"],
                                         max_source_bytes=self.limits["source_bytes"], cancel=cancel):
                part = self.engine.embed(model, "audio", [segment.samples], device=device, cancel=cancel)
                if (part["identity"] != identity or len(part["vectors"]) != 1
                        or (dimensions is not None and part["dimensions"] != dimensions)):
                    raise ValueError("Inconsistent media vectors.")
                dimensions = part["dimensions"]
                audio_vectors.append(part["vectors"][0])
                timestamps.append(segment.start)
            if not audio_vectors:
                raise ValueError("Audio source is empty.")
            result = {"identity": identity, "dimensions": dimensions, "vectors": audio_vectors}
            modality = "audio"
        check_cancel(cancel)
        if kind == "image":
            try:
                result = self.engine.embed(model, modality, inputs, device=device, cancel=cancel)
            finally:
                for image in inputs:
                    image.close()
        if result["identity"] != identity or self.engine.compatibility_identity(model) != identity:
            raise ValueError("Model changed during indexing.")
        if len(result["vectors"]) != len(timestamps):
            raise ValueError("Incomplete media vectors.")
        vectors = [_normalized(v, result["dimensions"]) for v in result["vectors"]]
        derivative = {"model": model, "identity": result["identity"], "modality": modality,
                      "count": len(vectors), "temporal": False if kind == "video" else None,
                      "timestamps": timestamps, "source_fingerprint": row["fingerprint"]}
        with self.store.transaction():
            current = self._asset(owner, collection_id, asset_id)
            self._read_source(current)
            check_cancel(cancel)
            if self.engine.compatibility_identity(model) != identity:
                raise ValueError("Model changed during indexing.")
            if before_publish is not None:
                before_publish(self.store, asset_id)
            previous = self.store.db.execute(
                "SELECT count(*) FROM retrieval_media_vectors WHERE asset_id=? AND identity=?",
                (asset_id, result["identity"])).fetchone()[0]
            delta = len(vectors) - previous
            self.store.check_vector_quota(owner, delta, delta)
            manifest = json.loads(current["manifest"])
            manifest["derivatives"] = [d for d in manifest["derivatives"] if d["identity"] != result["identity"]] + [derivative]
            self.store.db.execute("DELETE FROM retrieval_media_vectors WHERE asset_id=? AND identity=?",
                                  (asset_id, result["identity"]))
            self.store.db.executemany("INSERT INTO retrieval_media_vectors VALUES(?,?,?,?,?)",
                [(asset_id, result["identity"], i, timestamps[i], self._pack_vector(v))
                 for i, v in enumerate(vectors)])
            self.store.db.execute("UPDATE retrieval_media_assets SET manifest=? WHERE id=?",
                                  (json.dumps(manifest), asset_id))
        return self.manifest(owner, collection_id, asset_id)

    def reindex(self, owner, collection_id, asset_id, model, device="CPU", cancel=None, before_publish=None):
        return self.index(owner, collection_id, asset_id, model, device=device, cancel=cancel,
                          before_publish=before_publish, force=True)

    def extraction_capabilities(self):
        from .media_extraction import CAPABILITIES
        return {name: {"available": name in self.extractors, "kind": kind}
                for name, kind in CAPABILITIES.items()}

    @_index_operation
    def extract(self, owner, collection_id, asset_id, capability, cancel=None):
        """Extract bounded text with an explicitly supplied trusted local adapter."""
        from .media_extraction import CAPABILITIES, run
        if capability not in CAPABILITIES or capability not in self.extractors:
            raise ValueError("Extraction capability unavailable.")
        row = self._asset(owner, collection_id, asset_id)
        if row["kind"] != CAPABILITIES[capability]:
            raise ValueError("Extraction capability is incompatible with the asset.")
        data = self._read_source(row)
        adapter = self.extractors[capability]
        identity = adapter.identity
        manifest = json.loads(row["manifest"])
        prior = next((d for d in manifest["derivatives"]
                      if d.get("adapter_capability") == capability), None)
        if prior and prior.get("identity") == identity and prior.get("source_fingerprint") == row["fingerprint"]:
            cached = self.store.db.execute("SELECT content_hash FROM documents WHERE id=? AND collection_id=?",
                                           (prior["document_id"], collection_id)).fetchone()
            if cached and cached["content_hash"] == prior.get("document_hash"):
                return self.manifest(owner, collection_id, asset_id)
        check_cancel(cancel)
        prepared = (media.image(data, self.limits) if row["kind"] == "image"
                    else media.audio(data, self.limits, target_rate=16000)[0])
        text = run(adapter, prepared, self.limits["annotation_bytes"])
        check_cancel(cancel)
        suffix = "callback_transcript" if capability == "transcript" else capability
        with self.store.transaction():
            current = self._asset(owner, collection_id, asset_id)
            self._read_source(current)
            if current["fingerprint"] != row["fingerprint"] or adapter.identity != identity:
                raise ValueError("Extraction source or adapter changed.")
            check_cancel(cancel)
            manifest = json.loads(current["manifest"])
            prior = next((d for d in manifest["derivatives"]
                          if d.get("adapter_capability") == capability), None)
            document = self.store.put_document(
                owner, collection_id, "media:" + asset_id + ":" + suffix, [text],
                document_id=prior["document_id"] if prior else None)
            document_hash = self.store.db.execute(
                "SELECT content_hash FROM documents WHERE id=?", (document,)).fetchone()[0]
            manifest["derivatives"] = [d for d in manifest["derivatives"] if d is not prior]
            manifest["derivatives"].append({
                "modality": capability, "adapter_capability": capability,
                "model": "configured-local", "identity": identity, "document_id": document,
                "source_fingerprint": row["fingerprint"], "document_hash": document_hash})
            self.store.db.execute("UPDATE retrieval_media_assets SET manifest=? WHERE id=?",
                                  (json.dumps(manifest), asset_id))
        return self.manifest(owner, collection_id, asset_id)

    @staticmethod
    def _pack_vector(vector):
        from .indexing import _pack
        return _pack(vector)[0]

    @_index_operation
    def transcribe(self, owner, collection_id, asset_id, model, device="CPU", cancel=None, before_publish=None):
        check_cancel(cancel)
        row = self._asset(owner, collection_id, asset_id)
        if row["kind"] != "audio":
            raise ValueError("Transcription requires an audio asset.")
        if json.loads(row["manifest"])["details"].get("duration", 0) > 120:
            raise ValueError("Transcription supports at most 120 seconds; long-audio segmentation is deferred.")
        samples, _ = media.audio(self._read_source(row), self.limits, target_rate=16000)
        result = self.engine.transcribe(model, samples, device=device, cancel=cancel)
        segments = result["segments"]
        if not segments:
            raise ValueError("No timestamped transcription returned.")
        check_cancel(cancel)
        pages = [{"page": i + 1, "text": item["text"]} for i, item in enumerate(segments)]
        with self.store.transaction():
            current = self._asset(owner, collection_id, asset_id)
            self._read_source(current)
            check_cancel(cancel)
            manifest = json.loads(current["manifest"])
            prior = next((d for d in manifest["derivatives"]
                          if d["modality"] == "transcript" and d.get("model") == model), None)
            document_id = self.store.put_document(
                owner, collection_id, "media:" + asset_id + ":transcript", pages,
                document_id=prior["document_id"] if prior else None)
            if before_publish is not None:
                before_publish(self.store, asset_id)
            manifest["derivatives"] = [d for d in manifest["derivatives"] if d is not prior]
            manifest["derivatives"].append({"modality": "transcript", "model": model,
                "identity": result["identity"], "document_id": document_id,
                "source_fingerprint": row["fingerprint"], "segments": segments})
            self.store.db.execute("UPDATE retrieval_media_assets SET manifest=? WHERE id=?",
                                  (json.dumps(manifest), asset_id))
        return self.manifest(owner, collection_id, asset_id)

    def search(self, owner, collection_id, queries, limit=10, candidate_limit=1000,
               device="CPU", filters=None, max_context_bytes=65536, max_duration=120,
               asset_scope=None):
        self.store._collection(owner, collection_id)
        if asset_scope is not None and (not isinstance(asset_scope, frozenset)
                                       or any(not isinstance(value, str) for value in asset_scope)):
            raise ValueError("Invalid internal media scope.")
        if (not isinstance(queries, list) or not 1 <= len(queries) <= 4
                or type(limit) is not int or not 1 <= limit <= 100
                or type(candidate_limit) is not int or not 1 <= candidate_limit <= 1000
                or type(max_context_bytes) is not int or not 256 <= max_context_bytes <= 1024 * 1024
                or type(max_duration) not in (int, float) or not math.isfinite(max_duration) or max_duration <= 0):
            raise ValueError("Invalid search budget.")
        filters = filters or {}
        if not isinstance(filters, dict) or set(filters) - {"kind", "asset_ids", "start", "end"}:
            raise ValueError("Invalid media filters.")
        if "kind" in filters and filters["kind"] not in ("image", "audio", "video"):
            raise ValueError("Invalid media kind.")
        ids = filters.get("asset_ids")
        if ids is not None and (not isinstance(ids, list) or len(ids) > 100 or
                                any(not isinstance(x, str) or len(x) > 128 for x in ids)):
            raise ValueError("Invalid asset filter.")
        start, end = filters.get("start", 0), filters.get("end", float("inf"))
        if (type(start) not in (int, float) or not math.isfinite(start) or start < 0
                or type(end) not in (int, float) or math.isnan(end) or end < start):
            raise ValueError("Invalid time filter.")
        if not self._has_schema():
            return []
        fused = {}
        checked = set()
        invalid = set()
        verified_bytes = 0
        for query in queries:
            if not isinstance(query, dict) or set(query) != {"model", "modality", "input"}:
                raise ValueError("Invalid media query.")
            modality, value = query["modality"], query["input"]
            if modality == "image":
                if not isinstance(value, bytes) or len(value) > self.limits["source_bytes"]:
                    raise ValueError("Invalid image query.")
                value = media.image(value, self.limits)
            elif modality == "audio":
                if not isinstance(value, bytes) or len(value) > self.limits["source_bytes"]:
                    raise ValueError("Invalid audio query.")
                value, duration = media.audio(value, self.limits)
                if duration > 10:
                    raise ValueError("Audio query exceeds 10 seconds.")
            elif modality != "text":
                raise ValueError("Invalid query modality.")
            result = self.engine.embed(query["model"], modality, [value], device=device)
            vector = _normalized(result["vectors"][0], result["dimensions"])
            sql = """SELECT v.*,a.kind,a.fingerprint,a.manifest FROM retrieval_media_vectors v
                JOIN retrieval_media_assets a ON a.id=v.asset_id
                WHERE a.collection_id=? AND v.identity=?"""
            params = [collection_id, result["identity"]]
            if "kind" in filters:
                sql += " AND a.kind=?"
                params.append(filters["kind"])
            if ids is not None:
                if not ids:
                    continue
                sql += " AND v.asset_id IN (" + ",".join("?" for _ in ids) + ")"
                params.extend(ids)
            if "start" in filters or "end" in filters:
                sql += " AND v.timestamp IS NOT NULL AND v.timestamp>=? AND v.timestamp<=?"
                params.extend((start, end))
            sql += " ORDER BY v.asset_id,v.ordinal"
            # Rank vectors first. Reading sources while the heap is still
            # changing can hash the entire library in ascending-score order.
            # Re-scan only when stale shortlisted assets require backfilling.
            while True:
                best, manifests, heap = {}, {}, []
                for row in self.store.db.execute(sql, params):
                    ident = row["asset_id"]
                    if ident in invalid or (asset_scope is not None and ident not in asset_scope):
                        continue
                    event = ident if row["timestamp"] is None else ident + "@" + float(row["timestamp"]).hex()
                    if isinstance(row["vector"], bytes):
                        from .search import _unpack
                        other = _unpack(row["vector"], len(vector))
                    else:
                        other = _normalized(json.loads(row["vector"]), len(vector))
                    score = sum(a * b for a, b in zip(vector, other))
                    if event in best and score <= best[event][0]:
                        continue
                    key = (score, tuple(-ord(c) for c in event), event)
                    if event not in best and len(best) >= candidate_limit:
                        while heap and (heap[0][2] not in best or heap[0][0] != best[heap[0][2]][0]):
                            heapq.heappop(heap)
                        if key <= heap[0]:
                            continue
                    metadata = json.loads(row["manifest"])
                    if (metadata.get("fingerprint") != row["fingerprint"] or not any(
                            d.get("identity") == result["identity"]
                            and d.get("modality") in ("image", "audio")
                            and d.get("source_fingerprint") == row["fingerprint"]
                            for d in metadata.get("derivatives", []))):
                        continue
                    if event not in best and len(best) >= candidate_limit:
                        evicted = heapq.heappop(heap)[2]
                        del best[evicted]
                        del manifests[evicted]
                    best[event] = (score, row["timestamp"], row["kind"], ident)
                    manifests[event] = metadata
                    heapq.heappush(heap, key)
                    if len(heap) > 2 * candidate_limit:
                        heap = [(v[0], tuple(-ord(c) for c in k), k) for k, v in best.items()]
                        heapq.heapify(heap)
                stale = False
                shortlisted = sorted(best, key=lambda key: (-best[key][0], key))[:min(limit, candidate_limit)]
                for event in shortlisted:
                    ident = best[event][3]
                    if ident in checked:
                        continue
                    verified_bytes += manifests[event]["bytes"]
                    if (verified_bytes > self.limits["verification_bytes"]
                            or len(checked) + len(invalid) >= self.limits["verification_assets"]):
                        raise ValueError("Media source verification budget exceeded.")
                    try:
                        self._verify_source(self._asset(owner, collection_id, ident))
                    except (KeyError, ValueError, OSError):
                        invalid.add(ident)
                        stale = True
                    else:
                        checked.add(ident)
                if not stale:
                    best = {event: best[event] for event in shortlisted}
                    break
            for rank, (event, (score, timestamp, kind, ident)) in enumerate(sorted(best.items(), key=lambda x: (-x[1][0], x[0])), 1):
                metadata = manifests[event]
                source_duration = metadata["details"].get("duration", 0)
                interval = (10.0 if kind == "audio" else
                            source_duration / max(1, metadata["details"].get("frame_count", 1)))
                segment = ({"start": timestamp, "end": min(source_duration, timestamp + interval)}
                           if timestamp is not None else None)
                hit = fused.setdefault(event, {"asset_id": ident, "kind": kind, "score": 0.0, "matches": [],
                                               "duration": 0, "source_revision": metadata["fingerprint"],
                                               "collection_id": collection_id})
                hit["score"] += 1.0 / (60 + rank)
                hit["matches"].append({"identity": result["identity"], "similarity": score, "timestamp": timestamp,
                                       "segment": segment, "evidence_kind": "sampled_frame" if kind == "video"
                                       else "audio_segment" if kind == "audio" else "image"})
        output = []
        total_duration = 0
        for hit in sorted(fused.values(), key=lambda hit: (-hit["score"], hit["asset_id"]))[:limit]:
            intervals = sorted({(m["segment"]["start"], m["segment"]["end"])
                                for m in hit["matches"] if m["segment"] is not None})
            merged = []
            for left, right in intervals:
                if merged and left <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], right)
                else:
                    merged.append([left, right])
            hit["duration"] = sum(right - left for left, right in merged)
            if total_duration + hit["duration"] > max_duration:
                continue
            if len(json.dumps(output + [hit], ensure_ascii=False).encode("utf-8")) > max_context_bytes:
                break
            output.append(hit)
            total_duration += hit["duration"]
        return output
