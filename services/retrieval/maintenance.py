"""Optional bounded maintenance of disposable derived retrieval state."""
import atexit
import logging
import os
from pathlib import Path
import sqlite3
import threading

_LOCK = threading.Lock()
_WORKERS = {}
_STOPPING = False
_MAX_WORKERS = 64
_LOG = logging.getLogger(__name__)


def maintain_once(path, batch):
    """Retire obsolete unpinned builds and orphan payloads in one transaction.

    SQLite read snapshots protect readers across processes until commit. The
    open-existing mode ensures an unplugged volume cannot create a new store.
    """
    if type(batch) is not int or not 1 <= batch <= 1000:
        raise ValueError("invalid retention batch")
    path = Path(path)
    from .storage_policy import _checked_path
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise ValueError("retrieval database unavailable")
    _checked_path(str(path.parent))
    db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=1, isolation_level=None)
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        try:
            if db.execute("PRAGMA user_version").fetchone()[0] != 6:
                raise ValueError("unsupported retrieval schema version")
            ids = [row[0] for row in db.execute("""SELECT b.id FROM builds b
                JOIN collections c ON c.id=b.collection_id
                WHERE b.state='ready' AND b.revision<c.revision
                AND b.id != coalesce(c.active_build,'')
                AND NOT EXISTS (SELECT 1 FROM build_pins p WHERE p.build_id=b.id)
                ORDER BY b.rowid LIMIT ?""", (batch,))]
            for ident in ids:
                db.execute("DELETE FROM builds WHERE id=?", (ident,))
            orphaned = db.execute("""DELETE FROM chunk_payloads WHERE id IN
                (SELECT p.id FROM chunk_payloads p WHERE NOT EXISTS
                 (SELECT 1 FROM chunk_membership m WHERE m.payload_id=p.id)
                 ORDER BY p.id LIMIT ?)""", (batch,)).rowcount
            db.commit()
            return {"builds_deleted": len(ids), "orphan_payloads_deleted": orphaned}
        except BaseException:
            db.rollback()
            raise
    finally:
        db.close()


def _run(path, interval, batch, stop):
    failed = False
    while not stop.wait(interval):
        try:
            maintain_once(path, batch)
            from .tier_cache import cleanup
            cleanup(dry_run=False)
            failed = False
        except (OSError, sqlite3.Error, ValueError):
            # A busy or unavailable filesystem is retried at the next interval.
            if not failed:
                _LOG.warning("Retrieval maintenance failed; it will retry at the next interval.")
            failed = True
            continue


def start(path, interval, batch):
    """Register one worker per database; disabled when interval is zero."""
    if type(interval) is not int or interval < 0 or type(batch) is not int or not 1 <= batch <= 1000:
        raise ValueError("invalid retention policy")
    if not interval or str(path) == ":memory:":
        return
    path = os.path.abspath(os.fspath(path))
    with _LOCK:
        if _STOPPING or path in _WORKERS:
            return
        if len(_WORKERS) >= _MAX_WORKERS:
            raise ValueError("retrieval maintenance worker limit reached")
        stop_event = threading.Event()
        worker = threading.Thread(target=_run, args=(path, interval, batch, stop_event),
                                  name="retrieval-maintenance", daemon=True)
        _WORKERS[path] = (stop_event, worker)
        worker.start()


def stop():
    """Stop all registered workers. Safe to call repeatedly at host shutdown."""
    global _STOPPING
    with _LOCK:
        _STOPPING = True
        workers = list(_WORKERS.values())
        _WORKERS.clear()
        for event, _ in workers:
            event.set()
    for _, worker in workers:
        worker.join()


atexit.register(stop)
