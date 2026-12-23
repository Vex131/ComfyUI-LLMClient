"""Trusted operator configuration for the external retrieval API.

This configuration is deliberately separate from workflow inputs. Invalid or
missing configuration disables the service rather than granting access.
"""
import hmac
import json
import os
import re
from pathlib import Path

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_MODEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)?$")
_SECRET = re.compile(r"^[A-Za-z0-9_.:/\[\]-]{1,300}$")
PERMISSIONS = frozenset({"inference", "collections", "admin"})
SHARED_OWNER = "__external_shared__"


def config_path():
    override = os.environ.get("COMFYUI_LLMCLIENT_RETRIEVAL_CONFIG")
    if override:
        return Path(override)
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return Path(base) / "comfyui-llmclient" / "retrieval-provider.json"


def validate_config(value):
    if (not isinstance(value, dict) or not {"enabled", "models", "tokens"} <= set(value)
            or set(value) - {"enabled", "models", "tokens", "auth_mode", "permissions", "operations"}):
        raise ValueError("Invalid provider configuration fields.")
    if type(value["enabled"]) is not bool:
        raise ValueError("enabled must be a boolean.")
    models, tokens = value["models"], value["tokens"]
    if not isinstance(models, list) or len(models) > 128 or any(
            not isinstance(m, str) or len(m) > 200 or not _MODEL.fullmatch(m)
            or any(part in {".", ".."} for part in m.split("/")) for m in models):
        raise ValueError("Invalid model allowlist.")
    if len(set(models)) != len(models):
        raise ValueError("Duplicate models.")
    if not isinstance(tokens, list) or len(tokens) > 128:
        raise ValueError("Invalid tokens.")
    owners, refs = set(), set()
    for entry in tokens:
        if not isinstance(entry, dict) or set(entry) != {"owner", "secret_ref", "permissions"}:
            raise ValueError("Invalid token entry.")
        owner, ref, permissions = entry["owner"], entry["secret_ref"], entry["permissions"]
        if not isinstance(owner, str) or not _NAME.fullmatch(owner):
            raise ValueError("Invalid owner.")
        if (not isinstance(ref, str) or not _SECRET.fullmatch(ref)
                or not ref.startswith("retrieval.")):
            raise ValueError("Invalid credential reference.")
        if (not isinstance(permissions, list) or not permissions
                or any(not isinstance(p, str) or p not in PERMISSIONS for p in permissions)
                or len(set(permissions)) != len(permissions)):
            raise ValueError("Invalid permissions.")
        if owner in owners or ref in refs:
            raise ValueError("Owners and credential references must be unique.")
        owners.add(owner)
        refs.add(ref)
    mode = value.get("auth_mode", "token")
    if mode not in ("token", "anonymous", "proxy"):
        raise ValueError("Invalid authentication mode.")
    operations = value.get("operations", ["inference", "collections", "admin"])
    if (not isinstance(operations, list) or any(not isinstance(p, str) or p not in PERMISSIONS for p in operations)
            or len(set(operations)) != len(operations)):
        raise ValueError("Invalid operations.")
    permissions = value.get("permissions", [])
    if (not isinstance(permissions, list) or any(not isinstance(p, str) or p not in ("inference", "collections") for p in permissions)
            or len(set(permissions)) != len(permissions)):
        raise ValueError("Invalid shared permissions.")
    if value["enabled"] and (not operations or
            ("inference" in operations and not models) or
            (mode == "token" and not tokens) or
            (mode != "token" and not permissions)):
        raise ValueError("Enabled service requires operations, models for inference, and configured access.")
    return value


def load_config():
    try:
        with config_path().open("r", encoding="utf-8") as handle:
            return validate_config(json.load(handle))
    except (OSError, ValueError, TypeError):
        return {"enabled": False, "models": [], "tokens": []}


def external_device(config, model, *, admit=True):
    """Select only operator-authorized external GPU use.

    Exclusive mode is an operator assertion, not a ComfyUI concurrency lock.
    """
    from .settings import load_settings
    runtime = load_settings()["runtime"]
    if model not in config.get("models", ()):
        raise ValueError("Model is not allowed.")
    override = runtime["model_overrides"].get(model, {}).get("device")
    if override == "CPU":
        return "CPU"
    if model not in runtime["external_gpu_models"]:
        if override == "GPU":
            raise ValueError("External GPU model is not explicitly permitted.")
        return "CPU"
    if not runtime["allow_gpu"] or runtime["external_gpu_mode"] != "operator_exclusive":
        raise ValueError("External GPU requires operator-exclusive mode.")
    if admit:
        # Refuse known queued/running workflows. This observation is NOT a lock:
        # exclusive mode additionally requires the operator to prevent workflow
        # submissions for the whole external GPU operating interval.
        try:
            from server import PromptServer
            running, pending = PromptServer.instance.prompt_queue.get_current_queue()
        except (ImportError, AttributeError, TypeError, RuntimeError) as exc:
            raise RuntimeError("Cannot verify the ComfyUI queue; external GPU admission refused.") from exc
        if running or pending:
            raise RuntimeError("External GPU admission refused while ComfyUI workflows are queued or running.")
    return "GPU"


def authenticate(config, authorization, get_secret, permission):
    """Return the owner after comparing all configured credentials, or None."""
    if not config["enabled"] or permission not in config.get("operations", PERMISSIONS):
        return None
    if config.get("auth_mode", "token") in ("anonymous", "proxy"):
        return SHARED_OWNER if permission in config.get("permissions", ()) else None
    if not isinstance(authorization, str):
        return None
    scheme, separator, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not separator or not token or len(token) > 512:
        return None
    supplied = token.encode("utf-8")
    matches = []
    for entry in config["tokens"]:
        try:
            secret = get_secret(entry["secret_ref"])
            matched = isinstance(secret, str) and hmac.compare_digest(supplied, secret.encode("utf-8"))
        except (OSError, ValueError, UnicodeError):
            matched = False
        if matched:
            matches.append(entry)
    if len(matches) != 1 or permission not in matches[0]["permissions"]:
        return None
    return matches[0]["owner"]
