"""Optional disposable lexical snapshots; never authoritative retrieval data."""
from contextlib import contextmanager, ExitStack
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import threading
import time

from .storage_policy import performance_cache_policy, reserve_temporary_bytes, StorageQuotaExceeded

_LOCK = threading.RLock()
_ACTIVE = {}
_NAME = re.compile(r"lexical-[0-9a-f]{64}\.sqlite\Z")
_MAX_SCAN = 10000
_TOUCH_DUE = OrderedDict()


def _name(key):
    # Connection objects identify in-memory databases and cannot survive a restart.
    if not isinstance(key, tuple) or len(key) != 5 or any(not isinstance(x, str) for x in key):
        return None
    encoded = json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return "lexical-" + hashlib.sha256(encoded).hexdigest() + ".sqlite"


def _check_database_overlap(key, directory):
    if not isinstance(key, tuple) or not key or not isinstance(key[0], str):
        return
    database = Path(key[0])
    if database.is_absolute():
        root = database.resolve().parent
        if root == directory or root in directory.parents or directory in root.parents:
            raise ValueError("performance and database storage must not overlap")


@contextmanager
def active(key):
    name = _name(key)
    if name is None:
        yield
        return
    with _LOCK:
        _ACTIVE[name] = _ACTIVE.get(name, 0) + 1
    try:
        yield
    finally:
        with _LOCK:
            _ACTIVE[name] -= 1
            if not _ACTIVE[name]:
                del _ACTIVE[name]


@contextmanager
def _writer(directory):
    """Use a recoverable SQLite write lock; legacy lock files remain fail-closed."""
    if (directory / ".lexical-cache.lock").exists():
        yield False
        return
    lock = directory / ".lexical-cache-admission"
    if lock.is_symlink():
        yield False
        return
    db = None
    try:
        db = sqlite3.connect(str(lock), timeout=0, isolation_level=None)
        db.execute("BEGIN IMMEDIATE")
    except sqlite3.Error:
        if db is not None:
            db.close()
        yield False
        return
    try:
        yield True
    finally:
        db.rollback()
        db.close()


def _entries(directory):
    result = []
    with os.scandir(directory) as entries:
        for index, entry in enumerate(entries):
            if index >= _MAX_SCAN:
                raise ValueError("performance cache directory scan limit exceeded")
            if _NAME.fullmatch(entry.name) and entry.is_file(follow_symlinks=False):
                info = entry.stat(follow_symlinks=False)
                result.append((info.st_mtime, entry.name, info.st_size))
    return sorted(result)


def _stage_prefix(directory):
    return ".lexical-stage-" + hashlib.sha256(os.fsencode(str(directory))).hexdigest()[:16] + "-"


def touch(key):
    """Coalesce RAM-hit access hints; never persist an update for every query."""
    policy = performance_cache_policy()
    name = _name(key)
    if policy is None or name is None or not policy["ttl"]:
        return False
    ident = (str(policy["directory"]), name)
    with _LOCK:
        now = time.monotonic()
        if now < _TOUCH_DUE.get(ident, 0):
            return False
        _TOUCH_DUE[ident] = now + max(1, policy["ttl"] / 4)
        _TOUCH_DUE.move_to_end(ident)
        while len(_TOUCH_DUE) > _MAX_SCAN:
            _TOUCH_DUE.popitem(last=False)
        with _writer(policy["directory"]) as acquired:
            if not acquired:
                return False
            path = policy["directory"] / name
            if path.is_symlink() or not path.is_file():
                return False
            if time.time() - path.stat().st_mtime >= max(1, policy["ttl"] / 4):
                os.utime(path, None)
                return True
    return False


def cleanup(*, dry_run=True):
    """Expire at most cleanup_batch_size inactive cache files; no source data."""
    if type(dry_run) is not bool:
        raise ValueError("invalid cleanup option")
    policy = performance_cache_policy()
    if policy is None:
        return {"candidates": [], "truncated": False, "deleted": 0}
    @contextmanager
    def admission():
        if dry_run:
            yield True
        else:
            with _writer(policy["directory"]) as acquired:
                yield acquired
    with _LOCK, admission() as acquired:
        if not acquired:
            return {"candidates": [], "truncated": False, "deleted": 0, "busy": True}
        cutoff = time.time() - policy["ttl"]
        candidates = [(name, size) for modified, name, size in _entries(policy["directory"])
                      if modified <= cutoff and name not in _ACTIVE]
        selected = candidates[:policy["cleanup_batch_size"]]
        deleted = 0
        if not dry_run:
            for name, _ in selected:
                (policy["directory"] / name).unlink(missing_ok=True)
                deleted += 1
            # Stages are scoped to the cache root, whose admission lock is held.
            # Never touch legacy/unrecognised files in a shared scratch directory.
            prefix = _stage_prefix(policy["directory"])
            remaining = policy["cleanup_batch_size"] - deleted
            with os.scandir(policy["staging"]) as entries:
                for index, entry in enumerate(entries):
                    if index >= _MAX_SCAN or remaining <= 0:
                        break
                    if (re.fullmatch(re.escape(prefix) + r"[a-z0-9_]{8}\.sqlite", entry.name)
                            and entry.is_file(follow_symlinks=False)
                            and entry.stat(follow_symlinks=False).st_mtime <= cutoff):
                        os.unlink(entry.path)
                        remaining -= 1
        return {"candidates": [{"name": name, "bytes": size} for name, size in selected],
                "truncated": len(candidates) > len(selected), "deleted": deleted}


def load(key, destination):
    policy = performance_cache_policy()
    name = _name(key)
    if policy is None or name is None or not policy["ttl"]:
        return False
    _check_database_overlap(key, policy["directory"])
    path = policy["directory"] / name
    with _LOCK, _writer(policy["directory"]) as acquired:
        if not acquired:
            return False
        if path.is_symlink() or not path.is_file():
            return False
        info = path.stat()
        if info.st_size > policy["bytes"] or time.time() - info.st_mtime >= policy["ttl"]:
            return False
        try:
            source = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
            try:
                if source.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                    return False
                source.backup(destination)
                destination.execute("SELECT rowid,text FROM passages LIMIT 1").fetchone()
                # Coalesce writes to at most one per TTL quarter per snapshot.
                if time.time() - info.st_mtime >= max(1, policy["ttl"] / 4):
                    os.utime(path, None)
                return True
            finally:
                source.close()
        except sqlite3.DatabaseError:
            return False


def promote(key, source, size, build_seconds):
    """Write once on admission only if a measured cold snapshot load wins."""
    policy = performance_cache_policy()
    name = _name(key)
    if (policy is None or name is None or not policy["ttl"] or not build_seconds
            or size > policy["bytes"]):
        return False
    _check_database_overlap(key, policy["directory"])
    with _LOCK, _writer(policy["directory"]) as acquired:
        if not acquired:
            return False
        destination = policy["directory"] / name
        if destination.is_symlink():
            return False
        if destination.exists():
            # Expired disposable snapshots must not permanently block admission.
            # The admission lock also serializes cross-process snapshot loads.
            if time.time() - destination.stat().st_mtime < policy["ttl"]:
                return False
            destination.unlink()
        entries = _entries(policy["directory"])
        total = sum(entry[2] for entry in entries)
        removed = 0
        for _, old_name, old_size in entries:
            if total + size <= policy["bytes"] or removed >= policy["cleanup_batch_size"]:
                break
            if old_name not in _ACTIVE:
                (policy["directory"] / old_name).unlink(missing_ok=True)
                total -= old_size
                removed += 1
        if total + size > policy["bytes"]:
            return False
        if shutil.disk_usage(policy["directory"]).free < policy["minimum_free_bytes"] + size:
            return False
        reservation = ExitStack()
        try:
            reservation.enter_context(reserve_temporary_bytes(size, directory=policy["staging"]))
        except StorageQuotaExceeded:
            return False
        with reservation:
            fd, temporary = tempfile.mkstemp(prefix=_stage_prefix(policy["directory"]), suffix=".sqlite", dir=policy["staging"])
            os.close(fd)
            try:
                snapshot = sqlite3.connect(temporary)
                try:
                    source.backup(snapshot)
                finally:
                    snapshot.close()
                if os.path.getsize(temporary) > size:
                    return False
                check = sqlite3.connect(":memory:")
                started = time.perf_counter()
                try:
                    disk = sqlite3.connect(temporary)
                    try:
                        if disk.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                            return False
                        disk.backup(check)
                        check.execute("SELECT rowid,text FROM passages LIMIT 1").fetchone()
                        load_seconds = time.perf_counter() - started
                    finally:
                        disk.close()
                finally:
                    check.close()
                if load_seconds >= build_seconds:
                    return False
                os.replace(temporary, destination)
                return True
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
