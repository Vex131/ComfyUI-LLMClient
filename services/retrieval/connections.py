"""Shared ownership for disposable native indexes and their configured views."""
import atexit
import threading
import weakref

_OWNERS = weakref.WeakSet()
_LOCK = threading.Lock()


class ConnectionOwner:
    """Last-view release closes the store; shutdown waits for active readers.

    Cache eviction releases a view, not the connection of a still-live adapter.
    The lock must also guard every operation that uses the owned store.
    """
    def __init__(self, store, lock):
        self.lock = lock
        self._finalizer = weakref.finalize(self, self._close, store, lock)
        with _LOCK:
            _OWNERS.add(self)

    @staticmethod
    def _close(store, lock):
        with lock:
            store.close()

    def close(self):
        self._finalizer()


def shutdown_connections():
    with _LOCK:
        owners = list(_OWNERS)
    for owner in owners:
        owner.close()


atexit.register(shutdown_connections)
