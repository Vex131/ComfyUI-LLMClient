"""Trusted operator settings, separate from external provider credentials."""
import json
import os
from pathlib import Path


DEFAULTS = {
    "runtime": {
        "cpu_max_bytes": 8 * 1024**3, "gpu_max_bytes": 8 * 1024**3,
        "idle_seconds": 300, "residency": "idle_timeout", "admission_timeout": 30,
        "allow_gpu": True, "external_gpu_mode": "disabled", "external_gpu_models": [],
        "identity_policy": "strict", "profiles": [], "immutable_revisions": {},
        "cpu_workers": 1, "cpu_admission": 16,
        "cpu_model_admission": 1, "gpu_model_admission": 1, "model_overrides": {},
    },
    "storage": {}, "quotas": {},
    "cache": {"max_entries": 256, "max_bytes": 16 * 1024**2, "ttl_seconds": 300},
    "media": {},
}


def load_settings():
    """Read validated trusted settings; malformed explicit files fail closed."""
    filename = os.environ.get("COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS")
    value = {}
    if filename:
        try:
            with Path(filename).expanduser().open(encoding="utf-8") as handle:
                value = json.load(handle)
        except (OSError, ValueError) as exc:
            raise ValueError("Invalid retrieval settings file.") from exc
    if not isinstance(value, dict) or set(value) - set(DEFAULTS):
        raise ValueError("Invalid retrieval settings sections.")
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
    overrides = runtime["model_overrides"]
    if not isinstance(overrides, dict):
        raise ValueError("Invalid model overrides.")
    for model, override in overrides.items():
        if (not isinstance(model, str) or not model or not isinstance(override, dict)
                or set(override) - {"device", "admission"}
                or ("device" in override and override["device"] not in ("CPU", "GPU"))
                or ("admission" in override and
                    (type(override["admission"]) is not int or not 1 <= override["admission"] <= 8))):
            raise ValueError("Invalid model override.")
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
    return result
