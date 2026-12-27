"""Explicit local retrieval model registry."""
from dataclasses import dataclass, replace, asdict
from pathlib import Path
import hashlib
import json
import importlib.metadata
import re
import threading
import fnmatch
import os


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


MEDIA_PROFILES = {
    p.id: p for p in (
        ModelProfile("openai/clip-vit-base-patch32", "multimodal", "clip", 512, 77,
                     display_name="CLIP ViT-B/32", parameters="~151M", approximate_size="~605 MB"),
        ModelProfile("openai/clip-vit-large-patch14", "multimodal", "clip", 768, 77,
                     display_name="CLIP ViT-L/14", parameters="~428M", approximate_size="~1.7 GB"),
        ModelProfile("google/siglip-base-patch16-224", "multimodal", "siglip", 768, 64,
                     display_name="SigLIP Base", parameters="~203M", approximate_size="~816 MB"),
        ModelProfile("google/siglip-so400m-patch14-384", "multimodal", "siglip", 1152, 64,
                     display_name="SigLIP So400m", parameters="~878M", approximate_size="~3.5 GB"),
        ModelProfile("laion/clap-htsat-unfused", "multimodal", "clap", 512, 77,
                     display_name="CLAP HTSAT unfused", parameters="~154M",
                     approximate_size="~615 MB"),
        ModelProfile("openai/whisper-tiny", "transcription", "whisper", max_tokens=448),
    )
}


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


def installation_status(path, profile=None, *, safe_weights=False):
    """Check required local files, including referenced sharded weights."""
    root = Path(path)
    if not root.is_dir():
        return False
    if not (root / "config.json").is_file():
        return False
    try:
        if not isinstance(json.loads((root / "config.json").read_text(encoding="utf-8")), dict):
            return False
    except (OSError, ValueError):
        return False
    if not (any((root / name).is_file() for name in (
            "tokenizer.json", "tokenizer.model", "vocab.txt", "sentencepiece.bpe.model"))
            or ((root / "vocab.json").is_file() and (root / "merges.txt").is_file())):
        return False
    indexes = ("model.safetensors.index.json",) if safe_weights else (
        "model.safetensors.index.json", "pytorch_model.bin.index.json")
    for index in (root / name for name in indexes):
        if index.is_file():
            try:
                mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
                files = set(mapping.values())
                if files and all(Path(name).name == name and (root / name).is_file() for name in files):
                    return _media_status(root, profile)
            except (ValueError, KeyError, TypeError, OSError):
                pass
    weights = ("model.safetensors",) if safe_weights else ("model.safetensors", "pytorch_model.bin")
    return (any((root / name).is_file() for name in weights)
            and _media_status(root, profile))


def _media_status(root, profile):
    if profile is None or profile.kind not in ("multimodal", "transcription"):
        return True
    if profile.backend in ("clip", "siglip", "clap"):
        try:
            checked = resolve_native_media_profile(
                root, profile.backend, allow_legacy_bin=not profile.id.startswith("native-media:"))
            if profile.id in MEDIA_PROFILES or profile.id.startswith("native-media:"):
                return checked.dimensions == profile.dimensions and checked.max_tokens == profile.max_tokens
            config = json.loads((root / "config.json").read_text(encoding="utf-8"))
            tokenizer = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))
            limit = min(config["text_config"]["max_position_embeddings"],
                        tokenizer.get("model_max_length", checked.max_tokens))
            return ((profile.dimensions is None or checked.dimensions == profile.dimensions)
                    and 0 < profile.max_tokens <= limit)
        except (ValueError, OSError, KeyError, TypeError):
            return False
    try:
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        processor = json.loads((root / "preprocessor_config.json").read_text(encoding="utf-8"))
        tokenizer = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))
        return (config.get("model_type") == profile.backend and
                not any(item.get("auto_map") for item in (config, processor, tokenizer)))
    except (OSError, ValueError, AttributeError):
        return False


def resolve_native_media_profile(path, backend=None, *, allow_legacy_bin=False):
    """Validate a local media model without adding it to the public registry.

    The returned descriptor is intended for a caller-owned ModelRegistry only.
    No model code is imported and no network request is made.
    """
    root = Path(path).expanduser().resolve()
    if not installation_status(root, safe_weights=not allow_legacy_bin):
        raise ValueError("Incomplete local media model installation.")
    try:
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        processor = json.loads((root / "preprocessor_config.json").read_text(encoding="utf-8"))
        tokenizer = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))
        detected = config["model_type"]
        if detected not in ("clip", "siglip", "clap") or (backend and backend != detected):
            raise ValueError("Unsupported local media architecture.")
        expected = {"clip": ("CLIPModel", {"CLIPFeatureExtractor", "CLIPImageProcessor", "CLIPImageProcessorFast"},
                             {"CLIPTokenizer", "CLIPTokenizerFast"}),
                    "siglip": ("SiglipModel", {"SiglipImageProcessor", "SiglipImageProcessorFast"},
                               {"SiglipTokenizer", "SiglipTokenizerFast"}),
                    "clap": ("ClapModel", {"ClapFeatureExtractor"}, {"RobertaTokenizer", "RobertaTokenizerFast"})}[detected]
        if config.get("auto_map") or processor.get("auto_map") or tokenizer.get("auto_map"):
            raise ValueError("Remote-code model components are not supported.")
        if not isinstance(config.get("architectures"), list) or expected[0] not in config["architectures"]:
            raise ValueError("Incompatible media architecture.")
        processor_type = processor.get("image_processor_type", processor.get("feature_extractor_type", ""))
        if processor_type not in expected[1]:
            raise ValueError("Incompatible image processor.")
        if tokenizer.get("tokenizer_class") and tokenizer["tokenizer_class"] not in expected[2]:
            raise ValueError("Incompatible media tokenizer.")
        text = config["text_config"]
        if detected == "clap":
            audio = config["audio_config"]
            if (audio.get("enable_fusion") is not False or
                    processor.get("sampling_rate") != 48000 or
                    processor.get("nb_max_samples") != 480000 or
                    processor.get("feature_size") != audio.get("num_mel_bins") or
                    processor.get("padding") != "repeatpad" or
                    processor.get("truncation") != "rand_trunc" or
                    audio.get("projection_dim") != config.get("projection_dim") or
                    type(audio.get("num_mel_bins")) is not int or audio["num_mel_bins"] <= 0):
                raise ValueError("Incompatible CLAP audio preprocessing.")
            dimensions = config.get("projection_dim")
            max_tokens = min(77, text["max_position_embeddings"], tokenizer["model_max_length"])
        else:
            vision = config["vision_config"]
            image_size = vision.get("image_size", 224)
            if type(image_size) is not int or not 0 < image_size <= 4096:
                raise ValueError("Invalid media image resolution.")
            size = processor.get("crop_size") if detected == "clip" else processor.get("size")
            if isinstance(size, dict):
                if size.get("height") != image_size or size.get("width") != image_size:
                    raise ValueError("Image processor resolution does not match model.")
            elif size != image_size:
                raise ValueError("Image processor resolution does not match model.")
            dimensions = config.get("projection_dim") if detected == "clip" else vision.get("hidden_size", 768)
            if detected == "siglip" and text.get("hidden_size", 768) != dimensions:
                raise ValueError("Incompatible media embedding dimensions.")
            max_tokens = text.get("max_position_embeddings", tokenizer.get("model_max_length"))
        if (type(dimensions) is not int or not 0 < dimensions <= 4096 or
                type(max_tokens) is not int or not 0 < max_tokens <= 32768):
            raise ValueError("Invalid media model dimensions or token limit.")
    except (OSError, KeyError, TypeError, AttributeError, json.JSONDecodeError):
        raise ValueError("Incomplete or incompatible local media metadata.") from None
    return ModelProfile(id=str(root), kind="multimodal", backend=detected,
                        dimensions=dimensions, max_tokens=max_tokens, path=str(root))


def media_model_options(modality):
    # Executable DynamicCombo keys must not change when installation completes.
    # Installation status is a frontend indicator, not model selection identity.
    return list(dict.fromkeys(value.removesuffix(" | Downloaded")
                              for value in media_model_status_aliases(modality).values())) + ["Local path / local model"]


def media_model_aliases(modality):
    statuses = media_model_status_aliases(modality)
    return {shown: model_id for model_id, shown in statuses.items() if model_id in MEDIA_PROFILES}


def media_model_status_aliases(modality):
    backends = {"image": {"clip", "siglip"}, "video": {"clip", "siglip"},
                "visual": {"clip", "siglip"}, "audio": {"clap"}}
    if modality not in backends:
        raise ValueError("Unsupported media modality.")
    result = {}
    for p in MEDIA_PROFILES.values():
        if p.backend not in backends[modality]:
            continue
        label = _media_label(p)
        current = DEFAULT_REGISTRY.profiles.get(p.id)
        path = current.path if current else None
        if not path:
            try:
                import folder_paths
                path = Path(folder_paths.models_dir) / "llm_media" / p.id.rsplit("/", 1)[-1]
            except ImportError:
                pass
        shown = label + " | Downloaded" if path and installation_status(path, p) else label
        result[p.id] = shown
        result[label] = shown
    return result


def _media_label(profile):
    return "{} | {} params | {} download".format(
        profile.display_name, profile.parameters, profile.approximate_size)


def resolve_native_media_model(selection, model_path, modality):
    aliases = media_model_aliases(modality)
    key = "audio_model" if modality == "audio" else "visual_model"
    candidates = dict(aliases)
    candidates.update({model_id: model_id for model_id in aliases.values()})
    candidates.update({_media_label(MEDIA_PROFILES[model_id]): model_id for model_id in candidates.values()})
    if not model_path:
        if selection not in candidates:
            raise ValueError("Choose a media model or provide a local path.")
        return {key: candidates[selection]}
    if selection != "Local path / local model":
        raise ValueError("Choose the local path option when providing a model path.")
    if not isinstance(model_path, str) or not Path(model_path).expanduser().is_absolute():
        raise ValueError("An absolute local model path is required.")
    resolved = str(Path(model_path).expanduser().resolve())
    try:
        DEFAULT_REGISTRY.refresh()
    except (ImportError, ValueError):
        pass
    for model_id, preset in MEDIA_PROFILES.items():
        current = DEFAULT_REGISTRY.profiles.get(model_id)
        if model_id in candidates.values() and current and current.path and str(Path(current.path).resolve()) == resolved:
            if not installation_status(current.path, current):
                raise ValueError("Installed media preset is incomplete or incompatible.")
            return {key: model_id}
    profile = resolve_native_media_profile(resolved)
    if (profile.backend == "clap") != (modality == "audio"):
        raise ValueError("Local model is incompatible with the requested media modality.")
    identifier = "native-media:" + model_identity(resolved)
    profile = replace(profile, id=identifier)
    return {key: identifier, "native_media_models": {identifier: asdict(profile)}}


def native_media_registry(base_registry, descriptors):
    """Build a private registry, revalidating all local descriptors and content."""
    registry = ModelRegistry(base_registry.profiles)
    if not isinstance(descriptors, dict):
        raise ValueError("Invalid native media descriptors.")
    for identifier, item in descriptors.items():
        if not isinstance(identifier, str) or not isinstance(item, dict):
            raise ValueError("Invalid native media descriptor.")
        try:
            data = dict(item)
            for key in ("precisions", "devices"):
                if key in data:
                    if not isinstance(data[key], (list, tuple)):
                        raise ValueError("Invalid native media descriptor.")
                    data[key] = tuple(data[key])
            supplied = ModelProfile(**data)
            checked = resolve_native_media_profile(supplied.path, supplied.backend)
            expected_id = "native-media:" + model_identity(checked.path)
            checked = replace(checked, id=expected_id)
            if identifier != expected_id or supplied != checked:
                raise ValueError("Native media descriptor does not match local model.")
        except (TypeError, OSError):
            raise ValueError("Invalid native media descriptor.") from None
        registry.register(identifier, checked.path, profile=checked)
    return registry


def install_model(model_id, models_dir, revision, *, tqdm_class=None):
    """Install a curated preset at an immutable revision.

    Metadata and ETag requests have 15-second timeouts; selected files are
    size- and count-limited and snapshot concurrency is limited to two. These
    limits are not a total wall-clock deadline for the download.
    """
    profiles = {**MODEL_PROFILES, **MEDIA_PROFILES}
    key = MODEL_ALIASES.get(model_id, model_id)
    if key not in profiles:
        raise ValueError("Unknown downloadable model preset.")
    if revision is not None and (not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision)):
        raise ValueError("Revision must be a full 40-character hexadecimal commit.")
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi().model_info(key, revision=revision, timeout=15, files_metadata=True)
    resolved = info.sha
    if not isinstance(resolved, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", resolved):
        raise ValueError("Repository did not provide an immutable revision.")
    if revision and resolved.lower() != revision.lower():
        raise ValueError("Repository revision does not match the requested commit.")
    revision = resolved.lower()
    selected = []
    for entry in info.siblings:
        name, size = entry.rfilename, entry.size
        if (name.startswith("/") or "\\" in name or ".." in Path(name).parts):
            raise ValueError("Invalid repository file path.")
        base = name.rsplit("/", 1)[-1]
        allowed = (any(fnmatch.fnmatch(base, p) for p in ("*.json", "*.txt", "*.model"))
                   or base == "model.safetensors"
                   or fnmatch.fnmatch(base, "model-?????-of-?????.safetensors"))
        if allowed:
            if type(size) is not int or size < 0 or size > 20_000_000_000:
                raise ValueError("Repository file size exceeds the installation limit.")
            selected.append((name, size))
    names = [name for name, _ in selected]
    if "model.safetensors" in names:
        selected = [(name, size) for name, size in selected
                    if not fnmatch.fnmatch(name, "model-?????-of-?????.safetensors")
                    and name != "model.safetensors.index.json"]
        names = [name for name, _ in selected]
    if not any(name == "model.safetensors" or fnmatch.fnmatch(name, "model-?????-of-?????.safetensors")
               for name in names):
        # Official CLAP currently publishes only a state dict. Its registered
        # runtime uses Transformers' guarded weights_only loader, never pickle's
        # unrestricted loader. Arbitrary native-local models remain safetensors-only.
        binary = next((entry for entry in info.siblings
                       if entry.rfilename == "pytorch_model.bin"), None)
        if key != "laion/clap-htsat-unfused" or binary is None:
            raise ValueError("Preset has no supported safetensors weights.")
        if type(binary.size) is not int or not 0 < binary.size <= 20_000_000_000:
            raise ValueError("Repository file size exceeds the installation limit.")
        selected.append(("pytorch_model.bin", binary.size))
        names.append("pytorch_model.bin")
    if sum(size for _, size in selected) > 40_000_000_000 or len(selected) > 5000:
        raise ValueError("Repository exceeds the installation size or file-count limit.")
    profile = profiles[key]
    category = ("llm_embeddings" if profile.kind == "embedding" else
                "llm_rerankers" if profile.kind == "reranking" else "llm_media")
    destination = Path(models_dir).expanduser().resolve() / category / key.rsplit("/", 1)[-1]
    staging = destination.with_name(destination.name + ".partial")
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_name(destination.name + ".install-lock")
    try:
        descriptor = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise ValueError("An installation is already in progress or its lock requires operator review.") from None
    os.close(descriptor)
    try:
        return _install_snapshot(key, revision, destination, staging, names, profile, tqdm_class, snapshot_download)
    finally:
        lock.unlink()


def _install_snapshot(key, revision, destination, staging, names, profile, tqdm_class, snapshot_download):
    if destination.exists() or destination.is_symlink():
        raise ValueError("Destination already exists; existing installations are never overwritten.")
    if staging.is_symlink():
        raise ValueError("Incomplete installation must not be a symbolic link.")
    staging.mkdir(parents=True, exist_ok=True)
    marker = staging / "llmclient-install.json"
    manifest = {"source": key, "revision": revision.lower()}
    if marker.exists():
        try:
            if json.loads(marker.read_text(encoding="utf-8")) != manifest:
                raise ValueError("Incomplete installation belongs to a different revision.")
        except (OSError, json.JSONDecodeError):
            raise ValueError("Invalid incomplete installation marker.") from None
    else:
        # Refuse to adopt a pre-existing, unmarked directory.
        if any(staging.iterdir()):
            raise ValueError("Unmarked incomplete installation already exists.")
        marker.write_text(json.dumps(manifest), encoding="utf-8")
    options = dict(repo_id=key, revision=revision.lower(), local_dir=str(staging),
                   allow_patterns=names, max_workers=2, etag_timeout=15)
    if tqdm_class is not None:
        options["tqdm_class"] = tqdm_class
    snapshot_download(**options)
    if not installation_status(staging, profile):
        raise ValueError("Downloaded model installation is incomplete; staging is retained for resume.")
    if destination.exists() or destination.is_symlink():
        raise ValueError("Destination already exists; existing installations are never overwritten.")
    staging.rename(destination)
    return destination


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
        if not profile.path or not installation_status(profile.path, profile):
            raise ValueError("Model is not registered to an installed local directory.")
        return profile

    def discover_models(self):
        result = []
        for p in self.profiles.values():
            item = asdict(p)
            item["source"] = p.source or p.id
            item["aliases"] = [alias for alias, canonical in MODEL_ALIASES.items()
                               if canonical == (p.source or p.id)]
            item["installed"] = bool(p.path and installation_status(p.path, p))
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
        for model_id, profile in MEDIA_PROFILES.items():
            target.profiles.setdefault(model_id, profile)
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
            # Preserve trusted profile representation fields and index identities.
            # Availability/metadata checks belong to lookup, not global refresh.
            if profile.kind == "multimodal" and not Path(profile.path).expanduser().is_dir():
                target.profiles[profile.id] = replace(
                    profile, path=str(Path(profile.path).expanduser().resolve()))
            else:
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
                    if installation_status(candidate, profile):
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
