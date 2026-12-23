"""Small bounded thread-safe least-recently-used cache."""
from collections import OrderedDict
from threading import Lock
import sys
import time


def _size(value):
    size = sys.getsizeof(value)
    if isinstance(value, (tuple, list)):
        size += sum(_size(item) for item in value)
    return size


class LRUCache:
    def __init__(self, max_entries=256, max_bytes=16 * 1024 * 1024, ttl_seconds=300):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.ttl_seconds = ttl_seconds
        self._bytes = 0
        self._items = OrderedDict()
        self._lock = Lock()
        self.hits = self.misses = self.evictions = self.expired = 0

    def _expire(self):
        now = time.monotonic()
        for key, (_, size, deadline) in list(self._items.items()):
            if deadline <= now:
                del self._items[key]
                self._bytes -= size
                self.expired += 1

    def get(self, key):
        with self._lock:
            self._expire()
            if key not in self._items:
                self.misses += 1
                return None
            self.hits += 1
            self._items.move_to_end(key)
            return self._items[key][0]

    def put(self, key, value):
        with self._lock:
            self._expire()
            size = _size(key) + _size(value)
            if self.max_entries <= 0 or self.ttl_seconds <= 0 or size > self.max_bytes:
                return
            if key in self._items:
                self._bytes -= self._items[key][1]
            self._items[key] = (value, size, time.monotonic() + self.ttl_seconds)
            self._bytes += size
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries or self._bytes > self.max_bytes:
                _, (_, removed, _) = self._items.popitem(last=False)
                self._bytes -= removed
                self.evictions += 1

    def stats(self):
        with self._lock:
            self._expire()
            return {"hits": self.hits, "misses": self.misses, "entries": len(self._items),
                    "estimated_bytes": self._bytes, "evictions": self.evictions, "expired": self.expired}


from .settings import load_settings

SHARED_QUERY_CACHE = LRUCache(**load_settings()["cache"])
