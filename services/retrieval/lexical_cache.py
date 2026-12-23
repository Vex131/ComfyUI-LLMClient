"""Bounded reusable, build-scoped transient lexical indexes."""
from collections import OrderedDict
from contextlib import contextmanager
import atexit
import sqlite3
import threading
import time

from .storage_policy import ephemeral_cache_limits
from . import tier_cache


class LexicalCache:
    """Serialize access so a cached SQLite connection is never used concurrently."""

    def __init__(self):
        self._lock = threading.RLock()
        self._items = OrderedDict()
        self._bytes = 0
        self._hits = self._misses = self._evictions = 0
        self._promotion = {}
        self._snapshot_hits = self._promotions = 0
        self._active = {}
        self._pending_removal = set()

    def _remove(self, key, *, eviction=False):
        if self._active.get(key):
            self._pending_removal.add(key)
            return False
        connection, size, _ = self._items.pop(key)
        self._bytes -= size
        self._promotion.pop(key, None)
        connection.close()
        if eviction:
            self._evictions += 1
        return True

    @contextmanager
    def _lease(self, key, connection):
        self._active[key] = self._active.get(key, 0) + 1
        try:
            yield connection
        except BaseException:
            self._pending_removal.add(key)
            raise
        finally:
            self._active[key] -= 1
            if not self._active[key]:
                del self._active[key]
                if key in self._pending_removal:
                    self._pending_removal.discard(key)
                    if key in self._items:
                        self._remove(key)

    def _evict_one(self):
        for key in self._items:
            if not self._active.get(key):
                self._remove(key, eviction=True)
                return True
        return False

    def _expire(self, now):
        for old_key, (_, _, deadline) in list(self._items.items()):
            if deadline <= now:
                self._remove(old_key, eviction=True)

    @contextmanager
    def scoped_index(self, key, rows):
        """Yield an FTS connection; key must identify database, owner and build.

        The lock is held for the context lifetime. A cache miss materializes rows
        into SQLite RAM. Oversized indexes are not retained after this use.
        """
        max_entries, max_bytes, ttl = ephemeral_cache_limits()
        with self._lock, tier_cache.active(key):
            now = time.monotonic()
            self._expire(now)
            while self._items and (not ttl or len(self._items) > max_entries or self._bytes > max_bytes):
                if not self._evict_one():
                    break
            item = self._items.get(key)
            if item:
                self._hits += 1
                tier_cache.touch(key)
                self._items.move_to_end(key)
                connection, size, _ = item
                self._items[key] = (connection, size, now + ttl)
                hits, seconds, attempted = self._promotion.get(key, (0, 0, True))
                hits += 1
                if hits >= 2 and not attempted:
                    attempted = True
                    if tier_cache.promote(key, connection, size, seconds):
                        self._promotions += 1
                self._promotion[key] = (hits, seconds, attempted)
                with self._lease(key, connection):
                    yield connection
                return
            self._misses += 1
            connection = sqlite3.connect(":memory:", check_same_thread=False)
            retained = False
            try:
                loaded = tier_cache.load(key, connection)
                if loaded:
                    self._snapshot_hits += 1
                    seconds = 0
                else:
                    connection.close()
                    connection = sqlite3.connect(":memory:", check_same_thread=False)
                    started = time.perf_counter()
                    connection.execute("CREATE VIRTUAL TABLE passages USING fts5(text)")
                    connection.executemany("INSERT INTO passages(rowid,text) VALUES(?,?)", rows)
                    connection.commit()
                    seconds = time.perf_counter() - started
                size = (connection.execute("PRAGMA page_count").fetchone()[0]
                        * connection.execute("PRAGMA page_size").fetchone()[0])
                if max_entries and ttl and size <= max_bytes:
                    while self._items and (len(self._items) >= max_entries or self._bytes + size > max_bytes):
                        if not self._evict_one():
                            break
                    if len(self._items) < max_entries and self._bytes + size <= max_bytes:
                        self._items[key] = (connection, size, time.monotonic() + ttl)
                        self._promotion[key] = (0, seconds, loaded)
                        self._bytes += size
                        retained = True
                if retained:
                    with self._lease(key, connection):
                        yield connection
                else:
                    yield connection
            finally:
                if not retained:
                    connection.close()

    def clear(self):
        with self._lock:
            for key in list(self._items):
                self._remove(key)

    def stats(self):
        with self._lock:
            self._expire(time.monotonic())
            return {"hits": self._hits, "misses": self._misses, "evictions": self._evictions,
                    "entries": len(self._items), "retained_bytes": self._bytes,
                    "snapshot_hits": self._snapshot_hits, "promotions": self._promotions}


_CACHE = LexicalCache()
atexit.register(_CACHE.clear)
scoped_index = _CACHE.scoped_index
stats = _CACHE.stats
clear = _CACHE.clear
