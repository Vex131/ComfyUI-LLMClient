"""Explicit local retrieval model registry."""
from dataclasses import dataclass, replace, asdict
from pathlib import Path
import hashlib
import json
import importlib.metadata
import re
import threading


@dataclass(frozen=True)
class ModelProfile:
    id: str
    kind: str
    backend: str
    dimensions: int | None = None
    max_tokens: int = 512
    matryoshka: bool = False
    path: str | None = None
    qualification: str = "unqualified"
    display_name: str = ""
    parameters: str = "unknown"
    approximate_size: str = "unknown"
    pooling: str = "model-configured"
    query_prefix: str = ""
    normalized: bool = True
    precisions: tuple = ("model-default",)
    devices: tuple = ("CPU", "GPU (native opt-in)")
    source: str = ""


MODEL_PROFILES = {
    p.id: p for p in (
        ModelProfile("sentence-transformers/all-MiniLM-L6-v2", "embedding", "sentence-transformers", 384, 256),
        ModelProfile("sentence-transformers/all-mpnet-base-v2", "embedding", "sentence-transformers", 768, 384),
        ModelProfile("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "embedding", "sentence-transformers", 384, 128),
        ModelProfile("BAAI/bge-m3", "embedding", "sentence-transformers", 1024, 8192),
        ModelProfile("Qwen/Qwen3-Embedding-0.6B", "embedding", "qwen-embedding", 1024, 32768, True),
        ModelProfile("Qwen/Qwen3-Embedding-4B", "embedding", "qwen-embedding", 2560, 32768, True),
        ModelProfile("Qwen/Qwen3-Embedding-8B", "embedding", "qwen-embedding", 4096, 32768, True),
        ModelProfile("BAAI/bge-reranker-v2-m3", "reranking", "cross-encoder", max_tokens=8192),
        ModelProfile("Qwen/Qwen3-Reranker-0.6B", "reranking", "qwen-reranker", max_tokens=32768),
        ModelProfile("Qwen/Qwen3-Reranker-4B", "reranking", "qwen-reranker", max_tokens=32768),
    )
}

QUERY_PREFIX = ("Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
                "Query:")
_DETAILS = {
    "all-MiniLM-L6-v2": ("23M", "~91 MB", "mean"),
    "all-mpnet-base-v2": ("109M", "~438 MB", "mean"),
    "paraphrase-multilingual-MiniLM-L12-v2": ("118M", "~485 MB", "mean"),
    "bge-m3": ("~568M", "~2.3 GB FP32 weights estimate", "cls"),
    "Qwen3-Embedding-0.6B": ("0.6B", "~2.4 GB FP32 weights estimate", "last-token"),
    "Qwen3-Embedding-4B": ("4B", "~16 GB FP32 weights estimate", "last-token"),
    "Qwen3-Embedding-8B": ("8B", "~32 GB FP32 weights estimate", "last-token"),
    "bge-reranker-v2-m3": ("~568M", "~2.3 GB FP32 weights estimate", "classification"),
    "Qwen3-Reranker-0.6B": ("0.6B", "~2.4 GB FP32 weights estimate", "causal-yes-no"),
    "Qwen3-Reranker-4B": ("4B", "~16 GB FP32 weights estimate", "causal-yes-no"),
}
for _id, _profile in list(MODEL_PROFILES.items()):
    _name = _id.rsplit("/", 1)[-1]
    _params, _size, _pool = _DETAILS[_name]
    MODEL_PROFILES[_id] = replace(
        _profile, display_name=_name, parameters=_params, approximate_size=_size,
        pooling=_pool, query_prefix=QUERY_PREFIX if _profile.backend == "qwen-embedding" else "",
        normalized=_profile.kind == "embedding", source=_id,
        precisions=(("model-default", "bf16", "fp32", "fp16")
                    if _profile.backend == "qwen-reranker" else _profile.precisions))

MODEL_ALIASES = {profile.id.rsplit("/", 1)[-1].lower(): profile.id
                 for profile in MODEL_PROFILES.values()}


def installation_status(path):
    """Check required local files, including referenced sharded weights."""
    root = Path(path)
    if not root.is_dir():
        return False
    if not (root / "config.json").is_file():
        return False
    if not (any((root / name).is_file() for name in (
            "tokenizer.json", "tokenizer.model", "vocab.txt", "sentencepiece.bpe.model"))
            or ((root / "vocab.json").is_file() and (root / "merges.txt").is_file())):
        return False
    for index in (root / "model.safetensors.index.json", root / "pytorch_model.bin.index.json"):
        if index.is_file():
            try:
                mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
                files = set(mapping.values())
                if files and all(Path(name).name == name and (root / name).is_file() for name in files):
                    return True
            except (ValueError, KeyError, TypeError, OSError):
                pass
    return any((root / name).is_file() for name in ("model.safetensors", "pytorch_model.bin"))


def check_runtime_requirements(profile):
    if profile.backend.startswith("qwen-"):
        try:
            version = importlib.metadata.version("transformers")
        except importlib.metadata.PackageNotFoundError:
            raise ValueError("Qwen3 retrieval requires the optional Transformers runtime (>=4.51.0).") from None
        numbers = re.match(r"(\d+)\.(\d+)", version)
        if numbers is None or tuple(map(int, numbers.groups())) < (4, 51):
            raise ValueError("Qwen3 retrieval requires Transformers >=4.51.0; lightweight presets do not require this upgrade.")


def check_embedding_representation(profile):
    """Known dense profiles must not silently acquire default mean pooling."""
    if not profile.source or profile.kind != "embedding":
        return
    root = Path(profile.path)
    try:
        modules = json.loads((root / "modules.json").read_text(encoding="utf-8"))
        pooling = next(item for item in modules if item["type"] == "sentence_transformers.models.Pooling")
        location = Path(pooling["path"])
        if location.is_absolute() or ".." in location.parts:
            raise ValueError("Invalid local pooling path.")
        settings = json.loads((root / location / "config.json").read_text(encoding="utf-8"))
        field = {"last-token": "pooling_mode_lasttoken", "cls": "pooling_mode_cls_token",
                 "mean": "pooling_mode_mean_tokens"}[profile.pooling]
        if settings.get(field) is not True:
            raise ValueError("Installed pooling does not match the registered embedding profile.")
    except (OSError, KeyError, StopIteration, TypeError, json.JSONDecodeError):
        raise ValueError("Incomplete or incompatible embedding pooling configuration.") from None


class ModelRegistry:
    """A private mapping of public IDs to operator-selected local directories."""

    def __init__(self, profiles=None):
        self.profiles = dict(MODEL_PROFILES if profiles is None else profiles)
        self._refreshed = set()

    def register(self, model_id, path, *, profile=None):
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("A model ID is required.")
        canonical = MODEL_ALIASES.get(model_id.lower(), model_id)
        base = profile or self.profiles.get(model_id) or self.profiles.get(canonical)
        if base is None:
            raise ValueError("Custom models require an explicit profile.")
        directory = Path(path).expanduser().resolve()
        if not directory.is_dir():
            raise ValueError("Model directory not found.")
        self.profiles[model_id] = replace(base, id=model_id, path=str(directory))
        return self.profiles[model_id]

    def lookup(self, model_id, kind=None):
        profile = self.profiles.get(model_id)
        if profile is None and isinstance(model_id, str):
            profile = self.profiles.get(MODEL_ALIASES.get(model_id.lower()))
        if profile is None or (kind and profile.kind != kind):
            raise ValueError("Unknown model ID.")
        if not profile.path or not installation_status(profile.path):
            raise ValueError("Model is not registered to an installed local directory.")
        return profile

    def discover_models(self):
        result = []
        for p in self.profiles.values():
            item = asdict(p)
            item["source"] = p.source or p.id
            item["aliases"] = [alias for alias, canonical in MODEL_ALIASES.items()
                               if canonical == (p.source or p.id)]
            item["installed"] = bool(p.path and installation_status(p.path))
            item["runtime_requirements"] = ({"transformers": ">=4.51.0"} if p.backend.startswith("qwen-")
                                             else {"transformers": "project requirement"} if p.kind in ("multimodal", "transcription")
                                             else {"sentence-transformers": "project requirement"})
            result.append(item)
        return result

    def refresh(self, root=None, settings=None):
        """Refresh installed presets and explicitly trusted local profiles."""
        if settings is None:
            from .settings import load_settings
            settings = load_settings()
        target = ModelRegistry(self.profiles)
        for model_id in self._refreshed:
            if model_id in MODEL_PROFILES:
                target.profiles[model_id] = MODEL_PROFILES[model_id]
            else:
                target.profiles.pop(model_id, None)
        refreshed = set()
        try:
            from .multimodal import MEDIA_PROFILES
            for model_id, profile in MEDIA_PROFILES.items():
                target.profiles.setdefault(model_id, profile)
        except ImportError:
            pass
        for item in settings["runtime"]["profiles"]:
            if not isinstance(item, dict):
                raise ValueError("Invalid trusted model profile.")
            allowed = set(ModelProfile.__dataclass_fields__)
            if set(item) - allowed or not {"id", "kind", "backend", "path"} <= set(item):
                raise ValueError("Invalid trusted model profile.")
            profile = ModelProfile(**item)
            backends = {"embedding": {"sentence-transformers", "qwen-embedding"},
                        "reranking": {"cross-encoder", "qwen-reranker"},
                        "multimodal": {"clip", "siglip", "clap"},
                        "transcription": {"whisper"}}
            if (profile.kind not in backends or profile.backend not in backends[profile.kind]
                    or not isinstance(profile.id, str) or not profile.id or not isinstance(profile.path, str)
                    or type(profile.max_tokens) is not int or profile.max_tokens <= 0
                    or (profile.dimensions is not None and
                        (type(profile.dimensions) is not int or profile.dimensions <= 0))
                    or not profile.precisions
                    or any(p not in (("model-default", "bf16", "fp32", "fp16")
                                     if profile.backend == "qwen-reranker" else ("model-default",))
                           for p in profile.precisions)):
                raise ValueError("Unsupported trusted model profile.")
            target.register(profile.id, profile.path, profile=profile)
            refreshed.add(profile.id)
        if root is None:
            try:
                import folder_paths
                root = folder_paths.models_dir
            except ImportError:
                root = None
        if root is not None:
            root = Path(root)
            for model_id, profile in list(target.profiles.items()):
                if model_id in refreshed:
                    continue
                if model_id not in MODEL_PROFILES and profile.kind not in ("multimodal", "transcription"):
                    continue
                directories = (("llm_embeddings", "embeddings") if profile.kind == "embedding"
                               else ("llm_rerankers",) if profile.kind == "reranking" else ("llm_media",))
                for subdir in directories:
                    candidate = root / subdir / model_id.rsplit("/", 1)[-1]
                    if installation_status(candidate):
                        target.register(model_id, candidate)
                        refreshed.add(model_id)
                        for alias, canonical in MODEL_ALIASES.items():
                            if canonical == model_id:
                                target.register(alias, candidate)
                                refreshed.add(alias)
                        break
        self.profiles, self._refreshed = target.profiles, refreshed
        return self


def discover_models(registry=None):
    return (registry or DEFAULT_REGISTRY).discover_models()


DEFAULT_REGISTRY = ModelRegistry()


def model_identity(path, profile=None, settings=None):
    """Hash model file names and contents, including weights and tokenizer files."""
    root = Path(path).resolve()
    if not root.is_dir():
        raise ValueError("Model directory not found.")
    digest = hashlib.sha256()
    initial = file_signature(root)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise ValueError("Model directory is empty.")
    for file in files:
        name = file.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        before = file.stat()
        size = before.st_size
        digest.update(size.to_bytes(8, "big"))
        with file.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        after = file.stat()
        if (after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_ino, after.st_dev) != (
                size, before.st_mtime_ns, before.st_ctime_ns, before.st_ino, before.st_dev):
            raise ValueError("Model files changed while fingerprinting.")
    if file_signature(root) != initial:
        raise ValueError("Model files changed while fingerprinting.")
    revision = digest.hexdigest()
    return profile_identity(revision, profile, settings) if profile is not None else revision


_IDENTITY_CACHE = {}
_IDENTITY_LOCK = threading.Lock()


def file_signature(path):
    """Metadata change detector, not proof that model bytes are immutable."""
    root = Path(path).resolve()
    if not root.is_dir():
        raise ValueError("Model directory not found.")
    return tuple((p.relative_to(root).as_posix(), s.st_size, s.st_mtime_ns, s.st_ctime_ns,
                  s.st_ino, s.st_dev)
                 for p in sorted(root.rglob("*")) if p.is_file() for s in (p.stat(),))


def invalidate_model_identity(path=None):
    with _IDENTITY_LOCK:
        if path is None:
            _IDENTITY_CACHE.clear()
        else:
            _IDENTITY_CACHE.pop(str(Path(path).resolve()), None)


def cached_model_identity(path, policy=None):
    """Hash every call in strict mode; metadata mode trusts filesystem metadata.

    Metadata mode is an explicit operator tradeoff, not cryptographic proof:
    privileged or unusual filesystems can conceal content changes.
    Immutable-revision mode additionally requires an operator-configured
    absolute-path SHA-256 pin, verified on the first content hash. The operator
    must prevent all writes to that installation for the lifetime of the
    process; metadata validation alone cannot enforce immutability. Invalidate
    the cache and update the pin when replacing an installation.
    """
    pin = None
    if policy is None:
        from .settings import load_settings
        runtime = load_settings()["runtime"]
        policy = runtime["identity_policy"]
        if policy == "immutable_revision":
            key = str(Path(path).resolve())
            pin = next((value for name, value in runtime["immutable_revisions"].items()
                        if str(Path(name).resolve()) == key), None)
            if pin is None:
                raise ValueError("Immutable model revision is not pinned.")
    if policy == "strict":
        return model_identity(path)
    if policy not in ("metadata", "immutable_revision"):
        raise ValueError("Unknown identity policy.")
    if policy == "immutable_revision" and pin is None:
        raise ValueError("Immutable model revision requires a trusted settings pin.")
    key = str(Path(path).resolve())
    signature = file_signature(key)
    with _IDENTITY_LOCK:
        cached = _IDENTITY_CACHE.get(key)
        if cached is not None and cached[0] == signature and (pin is None or cached[1] == pin):
            return cached[1]
        revision = model_identity(key)
        if file_signature(key) != signature:
            raise ValueError("Model files changed while fingerprinting.")
        if pin is not None and revision != pin:
            raise ValueError("Installed model does not match its immutable revision pin.")
        _IDENTITY_CACHE[key] = (signature, revision)
        return revision


def profile_identity(revision, profile, settings=None):
    definition = asdict(profile)
    for key in ("path", "id", "qualification", "display_name", "approximate_size", "parameters", "devices"):
        definition.pop(key, None)
    payload = {"revision": revision, "profile": definition, "settings": settings or {}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
