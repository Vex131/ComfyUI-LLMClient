"""Persistent conversations stored by kind, owner and session ID."""
import json
import hashlib
import math
import os
import re
import shutil
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from filelock import AsyncFileLock
from . import execution_events, session_media

_IDENTIFIER = re.compile(r"^[0-9a-f]{32}:[0-9a-f]{32}$")
_NO_REVISION_CHECK = object()


def _check_size(path):
    session_media.require_memory(path.stat().st_size * 3)


def _valid_timestamp(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) \
        and 0 < value < 253402300800


@execution_events.profiled("memory_digest_and_history")
def entry_digest(entry):
    digest = hashlib.sha256()
    for chunk in json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                                  allow_nan=False).iterencode(entry):
        digest.update(chunk.encode("utf-8"))
    return digest.hexdigest()


def session_directory():
    import folder_paths
    return Path(folder_paths.get_user_directory()) / "llmclient" / "sessions"


def parse_session(value):
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError("Choose a session in the sessions menu before enabling memory.")
    return value.split(":")


def new_session():
    return "{}:{}".format(uuid.uuid4().hex, uuid.uuid4().hex)


def _session_path(kind, identifier):
    owner, session = parse_session(identifier)
    if kind not in ("chat", "agent", "generate"):
        raise ValueError("Invalid session type.")
    root = session_directory() / kind
    path = root / owner / (session + ".json")
    if any(item.is_symlink() for item in (root, path.parent, path,
                                          path.with_suffix(".deleted"), Path(str(path) + ".lock"))):
        raise ValueError("Invalid session path.")
    return path


def _session_size(path, stat):
    size = stat.st_size
    directory = session_media.media_directory(path)
    if directory.is_symlink():
        raise ValueError("Invalid session media directory.")
    if directory.is_dir():
        for item in directory.iterdir():
            if item.is_symlink():
                raise ValueError("Invalid session media file.")
            if item.is_file():
                size += item.stat().st_size
    return size


def list_sessions(kind, identifier):
    path = _session_path(kind, identifier)
    root = path.parent.parent
    if not root.is_dir():
        return []
    result = []
    owners = root.iterdir() if kind == "generate" else (path.parent,)
    for owner in owners:
        if not re.fullmatch(r"[0-9a-f]{32}", owner.name) or owner.is_symlink() or not owner.is_dir():
            continue
        for item in owner.glob("*.json"):
            if not re.fullmatch(r"[0-9a-f]{32}", item.stem):
                continue
            try:
                _session_path(kind, owner.name + ":" + item.stem)
                if item.with_suffix(".deleted").exists():
                    continue
                stat = item.stat()
                _check_size(item)
                with item.open("r", encoding="utf-8") as handle:
                    data = json.load(handle)
                if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
                    continue
                created = data.get("created_at")
                if not _valid_timestamp(created):
                    created = stat.st_ctime
                result.append({"id": owner.name + ":" + item.stem,
                               "created_at": created, "updated_at": stat.st_mtime,
                               "size_bytes": _session_size(item, stat)})
            except (OSError, ValueError):
                continue
    return sorted(result, key=lambda item: (item["updated_at"], item["id"]), reverse=True)


async def delete_session(kind, identifier, target):
    owner, _ = parse_session(identifier)
    target_owner, _ = parse_session(target)
    if kind != "generate" and owner != target_owner:
        raise ValueError("Cannot delete a session belonging to a different node.")
    path = _session_path(kind, target)
    if not path.parent.is_dir():
        raise FileNotFoundError("Session does not exist.")
    async with AsyncFileLock(str(path) + ".lock", timeout=300):
        marker = path.with_suffix(".deleted")
        if not path.exists() and not marker.exists():
            raise FileNotFoundError("Session does not exist.")
        new_marker = not marker.exists()
        marker.touch(exist_ok=True)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            if new_marker:
                marker.unlink(missing_ok=True)
            raise
        session_media.cleanup(path)


def fingerprint(memory=False, seed=-1):
    if memory is False:
        return False
    if memory is None or seed in (-1, None):
        return float("nan")
    return False


def _read_session(path):
    if path.with_suffix(".deleted").exists():
        raise ValueError("This session was deleted. Select or create a different session.")
    if not path.exists():
        return None, set()
    _check_size(path)
    with path.open("r", encoding="utf-8") as handle:
        with execution_events.profile("memory_json_load"):
            entry = json.load(handle)
    if not isinstance(entry, dict) or not isinstance(entry.get("messages"), list):
        raise ValueError("Session file is invalid: {}".format(path))
    refs = set()
    if "_session_media_format" in entry:
        version = entry.pop("_session_media_format")
        if type(version) is not int or version != 1:
            raise ValueError("Invalid session media format.")
        refs = session_media.references(entry)
        entry = session_media.restore(entry, session_media.read_media(path, refs))
    if not _valid_timestamp(entry.get("created_at")):
        entry["created_at"] = path.stat().st_ctime
    return entry, refs


async def load_session(kind, identifier):
    """Read an existing session without saving it; return None for an unsaved selection."""
    path = _session_path(kind, identifier)
    if not path.exists():
        if path.with_suffix(".deleted").exists():
            raise ValueError("This session was deleted. Select or create a different session.")
        return None
    async with AsyncFileLock(str(path) + ".lock", timeout=300):
        entry, _ = _read_session(path)
        return entry


@asynccontextmanager
async def conversation(kind, identifier, expected_revision=_NO_REVISION_CHECK, expected_digest=None):
    execution_events.stage("loading_session")
    path = _session_path(kind, identifier)
    path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncFileLock(str(path) + ".lock", timeout=300):
        entry, old_refs = _read_session(path)
        if expected_revision is not _NO_REVISION_CHECK and entry is None:
            raise ValueError("This inherited session no longer exists. Re-run the upstream Generate node.")
        if entry is None:
            entry = {"created_at": time.time(), "messages": []}
        if expected_revision is not _NO_REVISION_CHECK and entry.get("_session_revision") != expected_revision:
            raise ValueError("This inherited session is stale. Re-run the upstream Generate node.")
        if expected_digest is not None and entry_digest(entry) != expected_digest:
            raise ValueError("This inherited session is stale. Re-run the upstream Generate node.")
        yield entry
        execution_events.stage("saving_session")
        if "_session_media_format" in entry:
            raise ValueError("Reserved session media field.")
        stored, media = session_media.extract(entry)
        if media:
            stored["_session_media_format"] = 1
        committed = False
        try:
            session_media.write_media(path, media)
            size = sum(len(chunk.encode("utf-8")) for chunk in json.JSONEncoder(ensure_ascii=False).iterencode(stored))
            if size > shutil.disk_usage(path.parent).free:
                raise ValueError("Insufficient disk space for session storage; existing content is unchanged.")
            fd, temp_path = tempfile.mkstemp(prefix=".session-", suffix=".tmp", dir=path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    with execution_events.profile("memory_json_write_and_sync"):
                        json.dump(stored, handle, ensure_ascii=False)
                        handle.flush()
                        os.fsync(handle.fileno())
                os.replace(temp_path, path)
                committed = True
            finally:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
        finally:
            try:
                session_media.cleanup(path, media if committed else old_refs)
            except (OSError, ValueError):
                # The entry is authoritative; retry orphan cleanup on a later commit.
                pass


@execution_events.profiled("memory_digest_and_history")
def messages(entry):
    return list(entry["messages"])


@execution_events.profiled("memory_digest_and_history")
def append(entry, turn):
    entry["messages"].extend(turn)
