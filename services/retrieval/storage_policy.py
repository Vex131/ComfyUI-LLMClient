"""Trusted retrieval storage roots; request locations are names, never paths."""
import os
import re
import shutil
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

from .settings import load_settings

_LIMIT_LOCK = threading.Lock()
_TEMPORARY_IN_USE = 0
_TEMPORARY_BY_DEVICE = {}
_INDEXING_IN_USE = 0


class StorageQuotaExceeded(ValueError):
    """A validated storage admission limit has been reached."""


def _checked_path(value, *, exists=True):
    if not isinstance(value, str) or not value:
        raise ValueError("invalid retrieval storage path")
    path = Path(value).expanduser()
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("invalid retrieval storage path")
    # Inspect the unresolved spelling: resolve() would hide links and junctions.
    for part in reversed((path, *path.parents)):
        try:
            try:
                info = part.lstat()
            except (FileNotFoundError, NotADirectoryError):
                info = None
            if (part.is_symlink() or getattr(part, "is_junction", lambda: False)()
                    or (info is not None and getattr(info, "st_file_attributes", 0) & 0x400)):
                raise ValueError("linked retrieval storage path is not permitted")
        except OSError as exc:
            raise ValueError("retrieval storage path unavailable") from exc
    if exists:
        try:
            if not path.is_dir() or not os.access(path, os.W_OK | os.X_OK):
                raise ValueError("retrieval storage path unavailable or not writable")
        except OSError as exc:
            raise ValueError("retrieval storage path unavailable") from exc
    return path.resolve()


def _policy():
    policy = load_settings()["storage"]
    if set(policy) - {"locations", "custom_roots", "temp_dir", "derived_media_dir",
                      "long_term_dir", "performance_dir",
                      "performance_cache_bytes", "performance_cache_ttl",
                      "minimum_free_bytes", "cleanup_batch_size",
                      "retention_interval_seconds", "retention_batch_size",
                      "ephemeral_cache_entries", "ephemeral_cache_bytes", "ephemeral_cache_ttl"}:
        raise ValueError("unknown storage setting")
    locations = policy.get("locations", {})
    roots = policy.get("custom_roots", [])
    if (not isinstance(locations, dict) or not isinstance(roots, list)
            or any(not isinstance(k, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", k)
                   or k == "default" or not isinstance(v, str) or not v
                   or not Path(v).expanduser().is_absolute()
                   for k, v in locations.items())
            or any(not isinstance(root, str) or not root or not Path(root).expanduser().is_absolute()
                   for root in roots)):
        raise ValueError("invalid storage settings")
    for key in ("temp_dir", "derived_media_dir", "long_term_dir", "performance_dir"):
        if key in policy and (not isinstance(policy[key], str) or not Path(policy[key]).expanduser().is_absolute()):
            raise ValueError("invalid storage directory")
    for key, default in (("ephemeral_cache_entries", 2), ("ephemeral_cache_bytes", 128 * 1024**2),
                         ("ephemeral_cache_ttl", 300), ("performance_cache_bytes", 0),
                         ("performance_cache_ttl", 86400), ("minimum_free_bytes", 0),
                         ("cleanup_batch_size", 100), ("retention_interval_seconds", 0),
                         ("retention_batch_size", 100)):
        value = policy.get(key, default)
        if type(value) is not int or value < 0 or (key in ("cleanup_batch_size", "retention_batch_size") and not 1 <= value <= 1000):
            raise ValueError("invalid ephemeral cache limit")
    if policy.get("performance_cache_bytes", 0) and not policy.get("performance_dir"):
        raise ValueError("performance cache requires a directory")
    if "long_term_dir" in policy and "performance_dir" in policy:
        long_term = _checked_path(policy["long_term_dir"])
        performance = _checked_path(policy["performance_dir"])
        if long_term == performance or long_term in performance.parents or performance in long_term.parents:
            raise ValueError("storage tiers must not overlap")
    return locations, roots


def resolve_storage(location=None):
    """Resolve an operator-approved location name without creating directories."""
    locations, _ = _policy()
    if location in (None, "default"):
        configured = load_settings()["storage"].get("long_term_dir")
        if configured is not None:
            return _checked_path(configured)
        override = os.environ.get("COMFYUI_LLMCLIENT_RETRIEVAL_DIR")
        if override:
            return _checked_path(override)
        if os.name == "nt":
            return _checked_path(str(Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local")))
                    / "ComfyUI-LLMClient" / "retrieval"), exists=False)
        return _checked_path(str(Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share")))
                / "comfyui-llmclient" / "retrieval"), exists=False)
    if not isinstance(location, str) or location not in locations:
        raise ValueError("unknown retrieval storage location")
    return _checked_path(locations[location])


def resolve_native_storage(config=None, location=None):
    if location is not None:
        if config is not None:
            raise ValueError("conflicting storage selectors")
        return resolve_storage(location)
    persistence = (config or {}).get("persistence", {})
    selector = persistence.get("storage", {}) if isinstance(persistence, dict) else {}
    if not isinstance(selector, dict):
        raise ValueError("invalid native storage selector")
    kind = selector.get("storage", "default")
    if kind == "default" and set(selector) <= {"storage"}:
        return resolve_storage()
    if kind == "approved" and set(selector) == {"storage", "location"}:
        if not isinstance(selector["location"], str) or selector["location"] == "default":
            raise ValueError("invalid approved storage location")
        return resolve_storage(selector["location"])
    if kind == "custom" and set(selector) == {"storage", "path"}:
        value = selector["path"]
        if not isinstance(value, str) or not value or not Path(value).expanduser().is_absolute():
            raise ValueError("invalid custom storage path")
        path = _checked_path(value, exists=False)
        _, roots = _policy()
        # A missing root must never be recreated, e.g. on an unplugged drive.
        approved = []
        for root in roots:
            try:
                approved.append(_checked_path(root))
            except ValueError:
                continue
        if not any(path == root or root in path.parents for root in approved):
            raise ValueError("custom storage path is not approved")
        if path.exists():
            _checked_path(value)
        return path
    raise ValueError("invalid native storage selector")


def scratch_directory():
    _policy()
    value = load_settings()["storage"].get("temp_dir")
    return _checked_path(value) if value is not None else None


def derived_media_directory():
    _policy()
    value = load_settings()["storage"].get("derived_media_dir")
    return _checked_path(value) if value is not None else None


def performance_directory():
    """Return the explicitly configured performance tier, or None."""
    _policy()
    value = load_settings()["storage"].get("performance_dir")
    return _checked_path(value) if value is not None else None


def performance_cache_policy():
    """Resolve enabled cache/staging paths and validated limits, without creating them."""
    _policy()
    policy = load_settings()["storage"]
    budget = policy.get("performance_cache_bytes", 0)
    if not budget:
        return None
    directory = _checked_path(policy["performance_dir"])
    staging = _checked_path(policy["temp_dir"]) if "temp_dir" in policy else directory
    if directory.stat().st_dev != staging.stat().st_dev:
        raise ValueError("performance staging must be on the same filesystem")
    return {"directory": directory, "staging": staging, "bytes": budget,
            "ttl": policy.get("performance_cache_ttl", 86400),
            "minimum_free_bytes": policy.get("minimum_free_bytes", 0),
            "cleanup_batch_size": policy.get("cleanup_batch_size", 100)}


def ephemeral_cache_limits():
    _policy()
    policy = load_settings()["storage"]
    return (policy.get("ephemeral_cache_entries", 2),
            policy.get("ephemeral_cache_bytes", 128 * 1024**2),
            policy.get("ephemeral_cache_ttl", 300))


def retention_policy():
    _policy()
    policy = load_settings()["storage"]
    return (policy.get("retention_interval_seconds", 0), policy.get("retention_batch_size", 100))


def check_free_space(path, reservation=None):
    """Check the configured floor against observed free bytes and an estimate."""
    _policy()
    minimum = load_settings()["storage"].get("minimum_free_bytes", 0)
    if reservation is None:
        device = os.stat(path).st_dev
        with _LIMIT_LOCK:
            reservation = _TEMPORARY_BY_DEVICE.get(device, 0)
    if shutil.disk_usage(path).free < minimum + reservation:
        raise StorageQuotaExceeded("retrieval filesystem free-space limit exceeded")


def filesystem_usage(database_directory=None):
    """Observe configured filesystems without walking or counting user originals."""
    locations, custom_roots = _policy()
    policy = load_settings()["storage"]
    paths = []
    if database_directory is not None:
        paths.append(("database", _checked_path(str(database_directory))))
    for key in ("long_term_dir", "performance_dir", "temp_dir", "derived_media_dir"):
        if key in policy:
            paths.append((key, _checked_path(policy[key])))
    if "temp_dir" not in policy:
        paths.append(("temp_dir", _checked_path(tempfile.gettempdir())))
    paths.extend(("location:" + name, _checked_path(path)) for name, path in locations.items())
    paths.extend(("custom_root", _checked_path(path)) for path in custom_roots)
    grouped = {}
    for label, path in paths:
        device = path.stat().st_dev
        usage = shutil.disk_usage(path)
        group = grouped.setdefault(device, {"total_bytes": usage.total, "free_bytes": usage.free,
                                            "used_bytes": usage.used,
                                            "roots": []})
        group["free_bytes"] = min(group["free_bytes"], usage.free)
        group["used_bytes"] = max(group["used_bytes"], usage.used)
        group["roots"].append({"kind": label, "path": str(path)})
    cache_bytes = 0
    if policy.get("performance_cache_bytes", 0):
        from .tier_cache import _entries
        performance = _checked_path(policy["performance_dir"])
        cache_bytes = sum(size for _, _, size in _entries(performance))
        grouped[performance.stat().st_dev]["snapshot_observed_bytes"] = cache_bytes
    with _LIMIT_LOCK:
        reservations = dict(_TEMPORARY_BY_DEVICE)
        total_reserved = _TEMPORARY_IN_USE
    for device, group in grouped.items():
        group["temporary_reserved_estimate_bytes"] = reservations.get(device, 0)
    return {"devices": list(grouped.values()), "snapshot_observed_bytes": cache_bytes,
            "temporary_reserved_estimate_bytes": total_reserved,
            "minimum_free_bytes": policy.get("minimum_free_bytes", 0)}


def _quota(name, default):
    value = load_settings().get("quotas", {}).get(name, default)
    if type(value) is not int or value < (1 if name == "indexing_concurrency" else 0):
        raise ValueError("invalid retrieval quota")
    return value


@contextmanager
def reserve_temporary_bytes(size, *, directory=None):
    global _TEMPORARY_IN_USE
    if type(size) is not int or size < 0:
        raise ValueError("invalid temporary byte reservation")
    limit = _quota("temporary_bytes", 512 * 1024**2)
    with _LIMIT_LOCK:
        if _TEMPORARY_IN_USE + size > limit:
            raise StorageQuotaExceeded("temporary byte quota exceeded")
        target = _checked_path(str(directory)) if directory is not None else scratch_directory() or tempfile.gettempdir()
        device = os.stat(target).st_dev
        check_free_space(target, _TEMPORARY_BY_DEVICE.get(device, 0) + size)
        _TEMPORARY_IN_USE += size
        if size:
            _TEMPORARY_BY_DEVICE[device] = _TEMPORARY_BY_DEVICE.get(device, 0) + size
    try:
        yield
    finally:
        with _LIMIT_LOCK:
            _TEMPORARY_IN_USE -= size
            if size:
                _TEMPORARY_BY_DEVICE[device] -= size
                if not _TEMPORARY_BY_DEVICE[device]:
                    del _TEMPORARY_BY_DEVICE[device]


@contextmanager
def indexing_slot(limit=None):
    global _INDEXING_IN_USE
    if limit is None:
        limit = _quota("indexing_concurrency", 16)
    if type(limit) is not int or limit < 1:
        raise ValueError("invalid retrieval quota")
    with _LIMIT_LOCK:
        if _INDEXING_IN_USE >= limit:
            raise RuntimeError("retrieval indexing concurrency limit reached")
        _INDEXING_IN_USE += 1
    try:
        yield
    finally:
        with _LIMIT_LOCK:
            _INDEXING_IN_USE -= 1
