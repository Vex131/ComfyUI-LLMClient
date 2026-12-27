"""Trusted operator settings, separate from external provider credentials."""
import json
import os
import re
from pathlib import Path


DEFAULTS = {
    "runtime": {
        "cpu_max_bytes": 8 * 1024**3, "gpu_max_bytes": 8 * 1024**3,
        "idle_seconds": 300, "residency": "idle_timeout", "admission_timeout": 30,
        "allow_gpu": True, "external_gpu_mode": "disabled", "external_gpu_models": [],
        "identity_policy": "strict", "profiles": [], "immutable_revisions": {},
        "cpu_workers": 1, "cpu_admission": 16,
        "cpu_model_admission": 1, "gpu_model_admission": 1, "model_overrides": {},
        "execution_defaults": {}, "model_defaults": {}, "execution_profiles": {},
        "external_execution_profiles": [],
    },
    "storage": {}, "quotas": {},
    "cache": {"max_entries": 256, "max_bytes": 16 * 1024**2, "ttl_seconds": 300},
    "media": {}, "retrieval": {}, "verification": {},
}


def validate_model_overrides(overrides):
    if not isinstance(overrides, dict):
        raise ValueError("Invalid model overrides.")
    for model, override in overrides.items():
        if (not isinstance(model, str) or not model or not isinstance(override, dict)
                or set(override) - {"device", "admission", "precision", "cuda_device",
                                    "expected_gpu_uuid", "gpu_headroom_bytes", "max_batch_size",
                                    "max_batch_tokens", "max_input_tokens"}
                or ("device" in override and override["device"] not in ("CPU", "GPU"))
                or ("precision" in override and override["precision"] not in
                    ("model-default", "bf16", "fp32", "fp16"))
                or ("cuda_device" in override and
                    (not isinstance(override["cuda_device"], str) or
                     not re.fullmatch(r"cuda:(0|[1-9][0-9]*)", override["cuda_device"])))
                or ("expected_gpu_uuid" in override and
                    (not isinstance(override["expected_gpu_uuid"], str) or
                     not override["expected_gpu_uuid"].strip() or len(override["expected_gpu_uuid"]) > 128))
                or any(type(override[key]) is not int or not 1 <= override[key] <= maximum
                       for key, maximum in (("admission", 8), ("max_batch_size", 1024),
                                            ("max_batch_tokens", 2**31 - 1),
                                            ("max_input_tokens", 2**31 - 1))
                       if key in override)
                or ("gpu_headroom_bytes" in override and
                    (type(override["gpu_headroom_bytes"]) is not int or
                     not 0 <= override["gpu_headroom_bytes"] <= 2**63 - 1))):
            raise ValueError("Invalid model override.")


def _restriction_conflict(field, requested, allowed):
    if field in ("device", "precision"):
        return f"Execution {field} {requested} conflicts with operator restriction {allowed}."
    return f"Execution {field} conflicts with operator's pinned physical route."


def settings_path():
    """Return the selected settings path and whether it was explicitly selected."""
    override = os.environ.get("COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS")
    if override:
        return Path(override).expanduser(), True
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return Path(base) / "comfyui-llmclient" / "retrieval-settings.json", False


def _runtime_port():
    try:
        from comfy.cli_args import args
        port = args.port
    except (ImportError, AttributeError):
        raise ValueError("Cannot identify the ComfyUI instance port.") from None
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Invalid ComfyUI instance port.")
    return str(port)


def load_settings():
    """Read validated trusted settings; malformed selected files fail closed."""
    path, explicit = settings_path()
    value = {}
    if explicit or path.exists():
        try:
            with path.open(encoding="utf-8") as handle:
                value = json.load(handle)
        except (OSError, ValueError) as exc:
            raise ValueError("Invalid retrieval settings file.") from exc
    return validate_settings_document(value)


def validate_settings_document(value):
    """Validate a complete settings document, including every instance."""
    if not isinstance(value, dict) or set(value) - (set(DEFAULTS) | {"instances"}):
        raise ValueError("Invalid retrieval settings sections.")
    if "instances" in value:
        instances = value["instances"]
        if (not isinstance(instances, dict) or not instances
                or any(not isinstance(key, str) or not re.fullmatch(r"[1-9][0-9]{0,4}", key)
                       or int(key) > 65535 or not isinstance(item, dict)
                       or set(item) - set(DEFAULTS) for key, item in instances.items())):
            raise ValueError("Invalid retrieval instance settings.")
        port = _runtime_port()
        if port not in instances:
            raise ValueError("Unknown retrieval instance port.")
        validated = {}
        for instance_port, selected in instances.items():
            merged = {key: ({**value.get(key, {}), **selected.get(key, {})}
                            if isinstance(value.get(key, {}), dict)
                            and isinstance(selected.get(key, {}), dict)
                            else None)
                      for key in DEFAULTS}
            validated[instance_port] = _validate_settings(merged)
        return validated[port]
    return _validate_settings(value)


def _validate_settings(value):
    result = {}
    for section, defaults in DEFAULTS.items():
        supplied = value.get(section, {})
        if not isinstance(supplied, dict):
            raise ValueError("Retrieval settings sections must be objects.")
        result[section] = {**defaults, **supplied}
    runtime = result["runtime"]
    if set(runtime) - set(DEFAULTS["runtime"]):
        raise ValueError("Unknown runtime setting.")
    for key in ("cpu_max_bytes", "gpu_max_bytes", "admission_timeout"):
        if type(runtime[key]) not in (int, float) or not 0 < runtime[key] < float("inf"):
            raise ValueError("Invalid runtime limit: " + key)
    if type(runtime["idle_seconds"]) not in (int, float) or not 0 <= runtime["idle_seconds"] < float("inf"):
        raise ValueError("Invalid idle timeout.")
    if (type(runtime["allow_gpu"]) is not bool
            or runtime["residency"] not in ("on_demand", "idle_timeout", "resident")
            or runtime["external_gpu_mode"] not in ("disabled", "operator_exclusive")
            or runtime["identity_policy"] not in ("strict", "metadata", "immutable_revision")
            or not isinstance(runtime["external_gpu_models"], list)
            or any(not isinstance(item, str) or not item for item in runtime["external_gpu_models"])
            or not isinstance(runtime["profiles"], list)):
        raise ValueError("Invalid retrieval runtime settings.")
    for key, maximum in (("cpu_workers", 8), ("cpu_admission", 256),
                         ("cpu_model_admission", 8), ("gpu_model_admission", 8)):
        if type(runtime[key]) is not int or not 1 <= runtime[key] <= maximum:
            raise ValueError("Invalid runtime admission: " + key)
    if runtime["cpu_admission"] < runtime["cpu_workers"]:
        raise ValueError("CPU admission must cover workers.")
    validate_model_overrides(runtime["model_overrides"])
    profiles = runtime["execution_profiles"]
    if not isinstance(profiles, dict) or len(profiles) > 64:
        raise ValueError("Invalid execution profiles.")
    for name, options in profiles.items():
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name)
                or not isinstance(options, dict) or set(options) - {"device", "precision", "cuda_device", "expected_gpu_uuid"}
                or options.get("device") not in ("CPU", "GPU")
                or (options["device"] == "GPU" and
                    not {"cuda_device", "expected_gpu_uuid"} <= set(options))
                or (options["device"] == "CPU" and
                    ({"cuda_device", "expected_gpu_uuid"} & set(options)))):
            raise ValueError("Invalid execution profile.")
        validate_model_overrides({name: options})
    def validate_defaults(defaults):
        if (not isinstance(defaults, dict) or set(defaults) - {"device", "precision", "execution_profile"}
                or ("device" in defaults and defaults["device"] not in ("CPU", "GPU"))
                or ("precision" in defaults and defaults["precision"] not in ("model-default", "bf16", "fp32", "fp16"))
                or ("execution_profile" in defaults and defaults["execution_profile"] not in profiles)):
            raise ValueError("Invalid execution defaults.")
        name = defaults.get("execution_profile")
        if name is not None:
            selected = profiles[name]
            if (defaults.get("device", selected["device"]) != selected["device"]
                    or defaults.get("precision", selected.get("precision", "model-default"))
                    != selected.get("precision", defaults.get("precision", "model-default"))):
                raise ValueError("Execution defaults conflict with profile.")
    validate_defaults(runtime["execution_defaults"])
    model_defaults = runtime["model_defaults"]
    if not isinstance(model_defaults, dict) or len(model_defaults) > 128:
        raise ValueError("Invalid model defaults.")
    for model, defaults in model_defaults.items():
        if not isinstance(model, str) or not model or len(model) > 256:
            raise ValueError("Invalid model defaults.")
        validate_defaults(defaults)
    for model, restriction in runtime["model_overrides"].items():
        preferences = {**runtime["execution_defaults"], **model_defaults.get(model, {})}
        selected = profiles.get(preferences.get("execution_profile"), {})
        for field in ("device", "precision", "cuda_device", "expected_gpu_uuid"):
            preferred = selected.get(field, preferences.get(field))
            if preferred is not None and field in restriction and preferred != restriction[field]:
                raise ValueError(_restriction_conflict(field, preferred, restriction[field]))
    allowed = runtime["external_execution_profiles"]
    if (not isinstance(allowed, list) or any(not isinstance(name, str) or name not in profiles for name in allowed)
            or len(allowed) != len(set(allowed))):
        raise ValueError("Invalid external execution profile allowlist.")
    pins = runtime["immutable_revisions"]
    if (not isinstance(pins, dict) or any(
            not isinstance(path, str) or not Path(path).is_absolute() or not isinstance(revision, str)
            or len(revision) != 64 or any(c not in "0123456789abcdef" for c in revision)
            for path, revision in pins.items())):
        raise ValueError("Invalid immutable revision pins.")
    cache = result["cache"]
    if set(cache) - set(DEFAULTS["cache"]):
        raise ValueError("Unknown cache setting.")
    for key in cache:
        if type(cache[key]) not in (int, float) or not 0 <= cache[key] < float("inf"):
            raise ValueError("Invalid cache limit: " + key)
    _resolve_retrieval({}, result["retrieval"])
    _validate_verification(result["verification"])
    return result


def merge_execution_config(config, device=None, precision=None):
    if not isinstance(config, dict):
        raise ValueError("Invalid execution configuration.")
    result = dict(config)
    for field, value in (("device", device), ("precision", precision)):
        if value is not None:
            if field in result and result[field] != value:
                raise ValueError("Conflicting execution " + field + ".")
            result[field] = value
    return result


def execution_route_policy(model, execution):
    """Private publication fence for physical routing; never return it to clients."""
    runtime = load_settings()["runtime"]
    model_id = model if isinstance(model, str) else model.id
    source = model_id if isinstance(model, str) else (model.source or model.id)
    if isinstance(model, str):
        from .models import MODEL_ALIASES
        source = MODEL_ALIASES.get(model.lower(), model)
    override = runtime["model_overrides"].get(model_id, runtime["model_overrides"].get(source, {}))
    selected = runtime["execution_profiles"].get(execution.get("execution_profile"), {})
    return tuple((options.get("cuda_device"), options.get("expected_gpu_uuid"))
                 for options in (override, selected))


def resolve_execution(model, kind, config=None, external=False, provider_config=None, admit=True):
    """Resolve request choices against trusted defaults and restrictions.

    Physical routes are never accepted from the caller; only named, trusted
    execution profiles can select them.
    """
    if kind not in ("embedding", "reranking", "multimodal", "transcription"):
        raise ValueError("Unknown retrieval model kind.")
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError("Invalid execution configuration.")
    if set(config) - {"device", "precision", "execution_profile"}:
        raise ValueError("Unknown execution configuration field.")
    runtime = load_settings()["runtime"]
    model_id = model if isinstance(model, str) else model.id
    source = model_id if isinstance(model, str) else (model.source or model.id)
    if isinstance(model, str):
        try:
            from .models import MODEL_ALIASES
            source = MODEL_ALIASES.get(model.lower(), model)
        except ImportError:
            pass
    defaults = {**runtime["execution_defaults"],
                **runtime["model_defaults"].get(source, {}),
                **runtime["model_defaults"].get(model_id, {})}
    name = config.get("execution_profile", defaults.get("execution_profile"))
    profiles = runtime["execution_profiles"]
    if name is not None and (not isinstance(name, str) or name not in profiles):
        raise ValueError("Unknown execution profile.")
    dropped_default_profile = False
    if ("execution_profile" not in config and name is not None and "device" in config
            and config["device"] != profiles[name]["device"]):
        name = None
        dropped_default_profile = True
    selected = profiles.get(name, {})
    override = runtime["model_overrides"].get(model_id, runtime["model_overrides"].get(source, {}))
    for field in ("device", "precision", "cuda_device", "expected_gpu_uuid"):
        if field in selected and field in override and selected[field] != override[field]:
            raise ValueError(_restriction_conflict(field, selected[field], override[field]))
    device = config.get("device", selected.get("device", defaults.get("device", override.get("device"))))
    default_precision = defaults.get("precision", override.get("precision", "model-default"))
    if dropped_default_profile and config.get("device") == "CPU" and default_precision in ("bf16", "fp16"):
        default_precision = override.get("precision", "model-default")
    precision = config.get("precision", selected.get("precision", default_precision))
    external_checked = False
    if device is None:
        if external:
            from .provider import external_device
            device = external_device(provider_config or {}, model_id, admit=admit)
            external_checked = True
        else:
            device = override.get("device", "CPU")
    if device not in ("CPU", "GPU") or precision not in ("model-default", "bf16", "fp32", "fp16"):
        raise ValueError("Invalid execution selection.")
    if selected and (selected["device"] != device or
                     ("precision" in selected and selected["precision"] != precision)):
        raise ValueError("Execution selection conflicts with profile.")
    for field, requested in (("device", device), ("precision", precision)):
        if override.get(field, requested) != requested:
            raise ValueError(_restriction_conflict(field, requested, override[field]))
    if device == "GPU" and not runtime["allow_gpu"]:
        raise ValueError("Device is not permitted for retrieval.")
    if kind in ("embedding", "multimodal", "transcription") and precision != "model-default":
        raise ValueError("Explicit model precision is unsupported for this backend.")
    if external:
        if model_id not in (provider_config or {}).get("models", ()):
            raise ValueError("Model is not allowed.")
        if name is not None and name not in runtime["external_execution_profiles"]:
            raise ValueError("Execution profile is not permitted externally.")
        if device == "GPU" and not external_checked:
            from .provider import external_device
            if external_device(provider_config or {}, model_id, admit=admit) != "GPU":
                raise ValueError("External GPU model is not explicitly permitted.")
        if device == "GPU" and not all(
                selected.get(field, override.get(field)) for field in ("cuda_device", "expected_gpu_uuid")):
            raise ValueError("External GPU execution requires a pinned physical route.")
    result = {"device": device, "precision": precision}
    if name is not None:
        result["execution_profile"] = name
    return result


_RETRIEVAL_BOUNDS = {
    "top_k": (5, 1, 1000), "candidate_count": (40, 1, 1000),
    "chunk_size": (800, 64, 16000), "chunk_overlap": (150, 0, 2000),
    "context_bytes": (16000, 0, 1048576), "context_tokens": (4096, 0, 32768),
    "neighbor_count": (0, 0, 5),
}


def resolve_retrieval(config=None):
    """Resolve retrieval defaults and enforce trusted ceilings."""
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError("Invalid retrieval configuration.")
    return _resolve_retrieval(config, load_settings()["retrieval"])


def _resolve_retrieval(config, trusted):
    if set(trusted) - {"defaults", "limits"}:
        raise ValueError("Unknown retrieval settings.")
    defaults, limits = trusted.get("defaults", {}), trusted.get("limits", {})
    stages = {"lexical_candidates": 1000, "semantic_candidates": 1000, "rerank_candidates": 256}
    fields = set(_RETRIEVAL_BOUNDS) | set(stages) | {"retrieval", "relevance_threshold", "exact_phrase"}
    if (not isinstance(defaults, dict) or not isinstance(limits, dict)
            or set(defaults) - fields or set(limits) - set(_RETRIEVAL_BOUNDS) - set(stages)):
        raise ValueError("Invalid retrieval defaults or limits.")
    result = {}
    for key, (default, minimum, maximum) in _RETRIEVAL_BOUNDS.items():
        limit = limits.get(key, maximum)
        if type(limit) is not int or not minimum <= limit <= maximum:
            raise ValueError("Invalid retrieval limit: " + key)
        value = config.get(key, defaults.get(key, min(default, limit)))
        if type(value) is not int or not minimum <= value <= limit:
            raise ValueError("Invalid retrieval setting: " + key)
        result[key] = value
    for key, backend_max in stages.items():
        ceiling = min(limits.get("candidate_count", 1000), backend_max)
        stage_limit = limits.get(key, ceiling)
        if type(stage_limit) is not int or not 1 <= stage_limit <= ceiling:
            raise ValueError("Invalid retrieval limit: " + key)
        value = config.get(key, defaults.get(key, min(result["candidate_count"], stage_limit)))
        if type(value) is not int or not 1 <= value <= stage_limit:
            raise ValueError("Invalid retrieval setting: " + key)
        result[key] = value
    if "chunk_overlap" not in config and "chunk_overlap" not in defaults:
        result["chunk_overlap"] = min(result["chunk_overlap"], result["chunk_size"] - 1)
    if result["chunk_overlap"] >= result["chunk_size"]:
        raise ValueError("RAG chunk_overlap must be smaller than chunk_size.")
    method = config.get("retrieval", defaults.get("retrieval", "semantic"))
    if isinstance(method, dict):
        name = method.get("retrieval")
    else:
        name = method
    if name not in ("semantic", "lexical", "hybrid", "hybrid_rerank"):
        raise ValueError("Invalid retrieval method.")
    result["retrieval"] = name
    threshold = config.get("relevance_threshold", defaults.get("relevance_threshold"))
    if threshold is not None and (type(threshold) not in (int, float) or not -1 <= threshold <= 1):
        raise ValueError("Invalid relevance threshold.")
    result["relevance_threshold"] = threshold
    phrase = config.get("exact_phrase", defaults.get("exact_phrase", False))
    if type(phrase) is not bool:
        raise ValueError("Invalid exact phrase setting.")
    result["exact_phrase"] = phrase
    return result


def discover_settings():
    """Return sanitized operator-policy provenance and selectable profiles."""
    path, explicit = settings_path()
    settings = load_settings()
    runtime = settings["runtime"]
    instance_port = None
    if explicit or path.exists():
        with path.open(encoding="utf-8") as handle:
            if "instances" in json.load(handle):
                instance_port = _runtime_port()
    return {
        "source": "environment" if explicit else "automatic" if path.exists() else "built-in",
        "instance_port": instance_port,
        "execution_defaults": dict(runtime["execution_defaults"]),
        "model_defaults": {name: dict(value) for name, value in runtime["model_defaults"].items()},
        "execution_profiles": {
            name: {key: value for key, value in profile.items() if key in ("device", "precision")}
            for name, profile in runtime["execution_profiles"].items()
        },
        "external_execution_profiles": list(runtime["external_execution_profiles"]),
        "retrieval_defaults": resolve_retrieval(),
        "retrieval_limits": dict(settings["retrieval"].get("limits", {})),
    }


def _validate_verification(value):
    if set(value) - {"profiles", "limits", "admission"}:
        raise ValueError("Unknown verification setting.")
    admission = value.get("admission", {})
    ceilings = {"concurrency": 8, "max_waiters": 64, "wait_seconds": 60}
    if (not isinstance(admission, dict) or set(admission) - set(ceilings)
            or any(type(v) is not int or not 0 <= v <= ceilings[k]
                   or (k == "concurrency" and v == 0) for k, v in admission.items())):
        raise ValueError("Invalid verification admission.")
    profiles, limits = value.get("profiles", {}), value.get("limits", {})
    if not isinstance(profiles, dict) or len(profiles) > 64 or not isinstance(limits, dict):
        raise ValueError("Invalid verification settings.")
    ceilings = {
        "max_candidates": 32, "candidate_bytes": 16384, "total_candidate_bytes": 65536,
        "query_bytes": 8192, "instruction_bytes": 4096, "context_bytes": 8192,
        "output_tokens": 4096, "timeout_seconds": 300,
    }
    if set(limits) - set(ceilings) or any(
            type(limit) is not int or not 1 <= limit <= ceilings[key] for key, limit in limits.items()):
        raise ValueError("Invalid verification limits.")
    for name, profile in profiles.items():
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name)
                or not isinstance(profile, dict)
                or set(profile) - {"resource_policy", "max_context", "external_enabled", "model", "model_config", "json_enforcement"}
                or profile.get("resource_policy") != "operator_isolated"
                or type(profile.get("max_context")) is not int
                or not 1024 <= profile["max_context"] <= 10000000
                or type(profile.get("external_enabled", False)) is not bool
                or profile.get("json_enforcement", "auto") not in ("auto", "native", "local")):
            raise ValueError("Invalid verification profile.")
        model, sampling = profile.get("model"), profile.get("model_config")
        if (not isinstance(model, dict) or not isinstance(model.get("base_url"), str)
                or not model["base_url"] or not isinstance(model.get("model"), str) or not model["model"]
                or not isinstance(sampling, dict)):
            raise ValueError("Invalid verification model configuration.")
        if (set(sampling) - {"temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                             "frequency_penalty", "presence_penalty", "sampling_defaults",
                             "max_output_tokens", "timeout_seconds", "image_config", "video_config"}):
            raise ValueError("Invalid verification model configuration.")
        timeout = sampling.get("timeout_seconds", 60)
        output = sampling.get("max_output_tokens", -1)
        if (type(timeout) not in (int, float) or not 0 < timeout <= 300
                or type(output) is not int or output < -1):
            raise ValueError("Invalid verification resource limits.")
