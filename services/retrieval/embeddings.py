"""Local, validated dense embedding execution."""
import math
import time
import hashlib
import numbers
import threading
import json
from contextlib import contextmanager
from pathlib import Path

from .cache import SHARED_QUERY_CACHE, LRUCache
from .models import (DEFAULT_REGISTRY, MODEL_PROFILES, ModelProfile, model_identity, profile_identity,
                     check_runtime_requirements, check_embedding_representation, cached_model_identity)
from .runtime import SHARED_RUNTIME, check_cancel, run_async, resolve_device


MAX_INPUTS = 256
MAX_REQUEST_BYTES = 4 * 1024 * 1024
MAX_BATCH_SIZE = 32
MAX_BATCH_TOKENS = 32768


def _file_signature(path):
    """Cheap mutation guard between content-hashed session boundaries."""
    root = Path(path)
    return tuple((str(file.relative_to(root)), stat.st_size, stat.st_mtime_ns,
                  stat.st_ctime_ns, stat.st_ino)
                 for file in sorted(root.rglob("*")) if file.is_file()
                 for stat in (file.stat(),))


def _load(profile, device):
    check_runtime_requirements(profile)
    check_embedding_representation(profile)
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(profile.path, device=resolve_device(device), local_files_only=True,
                                trust_remote_code=False)


def _load_tokenizer(profile):
    """Load only local tokenizer files and derive a conservative sequence limit."""
    from transformers import AutoTokenizer
    root = Path(profile.path).resolve()
    module = root
    modules_file = root / "modules.json"
    if modules_file.is_file():
        modules = json.loads(modules_file.read_text(encoding="utf-8"))
        transformer = next((entry for entry in modules
                            if isinstance(entry, dict) and entry.get("type", "").endswith(".Transformer")), None)
        if transformer is not None:
            module = (root / transformer.get("path", "")).resolve()
            if module != root and root not in module.parents:
                raise ValueError("Invalid local transformer module path.")
    tokenizer = AutoTokenizer.from_pretrained(str(module), local_files_only=True, trust_remote_code=False)
    limits = [profile.max_tokens]
    token_limit = getattr(tokenizer, "model_max_length", None)
    if type(token_limit) is int and 0 < token_limit < 10**9:
        limits.append(token_limit)
    for name, field in (("sentence_bert_config.json", "max_seq_length"),
                        ("config.json", "max_position_embeddings")):
        path = module / name
        if path.is_file():
            value = json.loads(path.read_text(encoding="utf-8")).get(field)
            if value is not None:
                if type(value) is not int or value <= 0:
                    raise ValueError("Invalid tokenizer sequence limit.")
                limits.append(value)
    return tokenizer, min(limits)


class EmbeddingEngine:
    def __init__(self, registry=None, runtime=None, backend_factory=None, cache=None, tokenizer_factory=None):
        self.registry = registry or DEFAULT_REGISTRY
        self.runtime = runtime or SHARED_RUNTIME
        self.backend_factory = backend_factory or _load
        self.cache = cache if cache is not None else SHARED_QUERY_CACHE
        self._counts = LRUCache()
        self.tokenizer_factory = tokenizer_factory or _load_tokenizer
        self._tokenizers = LRUCache(max_entries=16, max_bytes=16 * 1024 * 1024, ttl_seconds=300)
        self._tokenizer_lock = threading.Lock()
        self._session = threading.local()

    def register_local(self, path):
        resolved = str(Path(path).expanduser().resolve())
        model_id = "local:" + hashlib.sha256(resolved.encode("utf-8")).hexdigest()
        base = next((p for p in MODEL_PROFILES.values()
                     if p.kind == "embedding" and p.id.rsplit("/", 1)[-1].lower() == Path(resolved).name.lower()),
                    None)
        self.registry.register(model_id, resolved, profile=base or ModelProfile(
            model_id, "embedding", "sentence-transformers", max_tokens=2**31 - 1))
        return model_id

    def preload(self, model, device="CPU"):
        """Load using the normal lease; on-demand residency releases immediately."""
        profile = self.registry.lookup(model, "embedding")
        revision = cached_model_identity(profile.path)
        with self.runtime.lease((profile.id, revision, device, "embedding"), profile, device,
                                self.backend_factory):
            actual = resolve_device(device)
        return {"model": model, "revision": revision, "device": actual,
                "runtime": self.runtime.stats()}

    def compatibility_identity(self, model, dimensions=None, device="CPU"):
        if device not in ("CPU", "GPU"):
            raise ValueError("Unknown device.")
        profile = self.registry.lookup(model, "embedding")
        self._validate_dimensions(profile, dimensions)
        return self._identity(profile, cached_model_identity(profile.path), dimensions)

    @staticmethod
    def _identity(profile, revision, dimensions):
        return profile_identity(revision, profile, {
            "dimensions": dimensions or profile.dimensions, "normalized": True,
            "query_prefix": profile.query_prefix, "document_prefix": "",
            "policy_version": 1,
        })

    @staticmethod
    def _validate_dimensions(profile, dimensions):
        if dimensions is not None:
            if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
                raise ValueError("Invalid dimensions.")
            if dimensions != profile.dimensions and not (
                    profile.matryoshka and profile.dimensions and 32 <= dimensions <= profile.dimensions):
                raise ValueError("Model does not support requested dimensions.")

    @contextmanager
    def _lease(self, model, profile, revision, device, cancel):
        current = getattr(self._session, "current", None)
        if current is not None:
            if current.model != model or current.device != device:
                raise ValueError("Session model and device cannot be changed.")
            check_cancel(cancel)
            yield current.backend
        else:
            with self.runtime.lease((profile.id, revision, device, "embedding"), profile, device,
                                    self.backend_factory, cancel) as backend:
                try:
                    yield backend
                finally:
                    del backend

    @contextmanager
    def session(self, model, device="CPU", purpose="document", dimensions=None, cancel=None):
        if getattr(self._session, "current", None) is not None:
            raise RuntimeError("Nested embedding sessions are not supported.")
        if purpose not in ("raw", "query", "document"):
            raise ValueError("Unknown embedding purpose.")
        profile = self.registry.lookup(model, "embedding")
        signature = _file_signature(profile.path)
        revision = model_identity(profile.path)
        if _file_signature(profile.path) != signature:
            raise ValueError("Model changed during session initialization.")
        self._validate_dimensions(profile, dimensions)
        identity = self._identity(profile, revision, dimensions)
        with self.runtime.lease((profile.id, revision, device, "embedding"), profile, device,
                                self.backend_factory, cancel) as backend:
            session = _EmbeddingSession(self, model, device, purpose, dimensions, identity, revision,
                                         backend, min(profile.max_tokens, int(backend.max_seq_length)), cancel)
            session.signature = signature
            self._session.current = session
            try:
                yield session
                if not session.validated:
                    session.validate()
            finally:
                del self._session.current
                session.backend = None
                session.closed = True
                del backend

    def token_count(self, model, texts, purpose="raw", device="CPU", cancel=None):
        if purpose not in ("raw", "query", "document"):
            raise ValueError("Unknown embedding purpose.")
        if (not isinstance(texts, (list, tuple)) or len(texts) > MAX_INPUTS
                or any(not isinstance(t, str) for t in texts)):
            raise ValueError("Expected a list of texts.")
        if sum(len(t.encode("utf-8")) for t in texts) > MAX_REQUEST_BYTES:
            raise ValueError("Embedding request exceeds byte limit.")
        profile = self.registry.lookup(model, "embedding")
        current = getattr(self._session, "current", None)
        revision = current.revision if current is not None and current.model == model else cached_model_identity(profile.path)
        prepared = [profile.query_prefix + text if purpose == "query"
                    else text for text in texts]
        key = (profile.id, revision, device, purpose, tuple(prepared))
        check_cancel(cancel)
        self.runtime.validate_device(profile.id, device)
        if current is not None and _file_signature(profile.path) != current.signature:
            raise ValueError("Model changed during inference.")
        cached = self._counts.get(key)
        if cached is not None:
            if current is not None and (current.model != model or current.device != device):
                raise ValueError("Session model and device cannot be changed.")
            return {"counts": list(cached[0]), "max_tokens": cached[1]}
        if current is not None:
            tokenizer = current.backend.tokenizer
            limit = min(profile.max_tokens, int(current.backend.max_seq_length))
        else:
            tokenizer_key = (profile.id, revision)
            with self._tokenizer_lock:
                entry = self._tokenizers.get(tokenizer_key)
                if entry is None:
                    entry = self.tokenizer_factory(profile)
                    if not isinstance(entry, tuple) or len(entry) != 2 or type(entry[1]) is not int or entry[1] <= 0:
                        raise ValueError("Invalid tokenizer factory result.")
                    self._tokenizers.put(tokenizer_key, entry)
            tokenizer, limit = entry
            limit = min(profile.max_tokens, limit)
        counts = [len(ids) for ids in tokenizer(prepared, add_special_tokens=True, truncation=False)["input_ids"]]
        if len(counts) != len(prepared):
            raise ValueError("Tokenizer returned incomplete output.")
        check_cancel(cancel)
        if current is None and cached_model_identity(profile.path) != revision:
            raise ValueError("Model changed during tokenization.")
        self._counts.put(key, (tuple(counts), limit))
        return {"counts": counts, "max_tokens": limit}

    def embed(self, model, texts, purpose="raw", device="CPU", dimensions=None, cancel=None):
        started = time.monotonic()
        if purpose not in ("raw", "query", "document"):
            raise ValueError("Unknown embedding purpose.")
        if (not isinstance(texts, (list, tuple)) or not texts or len(texts) > MAX_INPUTS
                or any(not isinstance(t, str) or not t for t in texts)):
            raise ValueError("Expected a nonempty list of nonempty texts.")
        if sum(len(t.encode("utf-8")) for t in texts) > MAX_REQUEST_BYTES:
            raise ValueError("Embedding request exceeds byte limit.")
        profile = self.registry.lookup(model, "embedding")
        self._validate_dimensions(profile, dimensions)
        current = getattr(self._session, "current", None)
        if current is not None and current.model == model:
            if current.dimensions != dimensions:
                raise ValueError("Session dimensions cannot be changed.")
            identity, revision = current.identity, current.revision
        else:
            revision = cached_model_identity(profile.path)
            identity = self._identity(profile, revision, dimensions)
        prepared = [profile.query_prefix + text if purpose == "query"
                    else text for text in texts]
        key = (profile.id, identity, device, purpose, dimensions, tuple(prepared))
        check_cancel(cancel)
        self.runtime.validate_device(profile.id, device)
        if current is not None and _file_signature(profile.path) != current.signature:
            raise ValueError("Model changed during inference.")
        if current is not None and (current.model != model or current.device != device):
            raise ValueError("Session model and device cannot be changed.")
        cached = self.cache.get(key) if purpose == "query" else None
        if cached is not None:
            vectors, counts = cached
            return {"model": model, "revision": revision, "identity": identity,
                    "data": [{"index": i, "embedding": list(vector)} for i, vector in enumerate(vectors)],
                    "usage": {"prompt_tokens": sum(counts), "total_tokens": sum(counts)},
                    "device": resolve_device(device),
                    "timing": {"seconds": time.monotonic() - started}}
        with self._lease(model, profile, revision, device, cancel) as backend:
            tokenizer = backend.tokenizer
            tokenized = tokenizer(prepared, add_special_tokens=True, truncation=False)
            counts = [len(ids) for ids in tokenized["input_ids"]]
            if len(counts) != len(prepared):
                raise ValueError("Tokenizer returned incomplete output.")
            limit = min(profile.max_tokens, int(backend.max_seq_length))
            if any(count > limit for count in counts):
                raise ValueError("Embedding input exceeds model token limit.")
            vectors = None
            if vectors is None:
                output = []
                start = 0
                while start < len(prepared):
                    end = start
                    longest = 0
                    while end < len(prepared) and end - start < MAX_BATCH_SIZE:
                        longest = max(longest, counts[end])
                        if end > start and longest * (end - start + 1) > MAX_BATCH_TOKENS:
                            break
                        end += 1
                    check_cancel(cancel)
                    batch = backend.encode(prepared[start:end], prompt="", normalize_embeddings=False,
                                           show_progress_bar=False, batch_size=end - start)
                    if len(batch) != end - start:
                        raise ValueError("Embedding backend returned incomplete output.")
                    output.extend(batch)
                    start = end
                vectors = []
                actual_dimension = None
                for row in output:
                    try:
                        row = list(row)
                    except TypeError as exc:
                        raise ValueError("Embedding is not a vector.") from exc
                    if any(isinstance(value, (bool, str, bytes)) or not isinstance(value, numbers.Real)
                           for value in row):
                        raise ValueError("Embedding contains nonnumeric values.")
                    values = [float(value) for value in row]
                    if not values or any(not math.isfinite(value) for value in values):
                        raise ValueError("Embedding contains invalid values.")
                    if actual_dimension is None:
                        actual_dimension = len(values)
                    if len(values) != actual_dimension or (profile.dimensions and len(values) != profile.dimensions):
                        raise ValueError("Embedding dimensions are inconsistent.")
                    values = values[:dimensions] if dimensions is not None else values
                    norm = math.hypot(*values)
                    if not math.isfinite(norm) or norm == 0:
                        raise ValueError("Embedding has invalid norm.")
                    vectors.append(tuple(value / norm for value in values))
                check_cancel(cancel)
                changed = (_file_signature(profile.path) != current.signature
                            if current is not None else cached_model_identity(profile.path) != revision)
                if changed:
                    raise ValueError("Model changed during inference.")
                if purpose == "query":
                    self.cache.put(key, (tuple(vectors), tuple(counts)))
            del backend
        check_cancel(cancel)
        return {"model": model, "revision": revision, "identity": identity,
                "data": [{"index": i, "embedding": list(vector)} for i, vector in enumerate(vectors)],
                 "usage": {"prompt_tokens": sum(counts), "total_tokens": sum(counts)},
                 "device": resolve_device(device),
                "timing": {"seconds": time.monotonic() - started}}

    async def embed_async(self, model, texts, purpose="raw", device="CPU", dimensions=None, cancel=None):
        return await run_async(self.embed, model, texts, purpose, device, dimensions, cancel)


class _EmbeddingSession:
    def __init__(self, engine, model, device, purpose, dimensions, identity, revision, backend, max_tokens, cancel):
        self.engine, self.model, self.device, self.purpose = engine, model, device, purpose
        self.dimensions, self.identity, self.revision = dimensions, identity, revision
        self.backend, self.max_tokens, self.cancel = backend, max_tokens, cancel
        self.owner = threading.get_ident()
        self.closed = False
        self.validated = False

    def validate(self):
        """Final content check; indexing invokes this before publishing."""
        self._check()
        profile = self.engine.registry.lookup(self.model, "embedding")
        if model_identity(profile.path) != self.revision:
            raise ValueError("Model changed during inference.")
        self.validated = True

    def _check(self):
        if self.closed or self.owner != threading.get_ident():
            raise RuntimeError("Embedding session is closed or used on another thread.")

    def count(self, text):
        self._check()
        return self.engine.token_count(self.model, [text], self.purpose, self.device, self.cancel)["counts"][0]

    def embed(self, model, texts, **kwargs):
        self._check()
        self.validated = False
        if model != self.model:
            raise ValueError("Session model cannot be changed.")
        kwargs.setdefault("purpose", self.purpose)
        kwargs.setdefault("device", self.device)
        kwargs.setdefault("dimensions", self.dimensions)
        kwargs.setdefault("cancel", self.cancel)
        return self.engine.embed(model, texts, **kwargs)


EMBEDDINGS = EmbeddingEngine()
