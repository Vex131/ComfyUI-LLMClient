"""Process-wide admission for verification provider resources."""
import asyncio
import math
import threading
import time

from .runtime import cancelled

_lock = threading.Lock()
_resources = {}


def policy(value):
    if not isinstance(value, dict) or set(value) - {"concurrency", "max_waiters", "wait_seconds"}:
        raise ValueError("Invalid verification admission policy.")
    concurrency = value.get("concurrency", 1)
    waiters = value.get("max_waiters", 4)
    seconds = value.get("wait_seconds", 5)
    if (type(concurrency) is not int or not 1 <= concurrency <= 8
            or type(waiters) is not int or not 0 <= waiters <= 64
            or type(seconds) not in (int, float) or not math.isfinite(seconds)
            or not 0 <= seconds <= 60):
        raise ValueError("Invalid verification admission policy.")
    return concurrency, waiters, seconds


class Lease:
    def __init__(self, resource):
        self.resource = resource
        self.uncertain = False

    def release(self):
        with _lock:
            state = _resources[self.resource]
            state["active"] -= 1
            if self.uncertain:
                state["quarantined"] = True


async def acquire(resource, settings, cancel):
    concurrency, max_waiters, wait_seconds = policy(settings)
    deadline = time.monotonic() + wait_seconds
    waiting = False
    try:
        while True:
            if cancelled(cancel):
                raise asyncio.CancelledError()
            with _lock:
                state = _resources.setdefault(resource, {"active": 0, "waiting": 0, "quarantined": False})
                if state["quarantined"]:
                    return "resource_quarantined"
                if state["active"] < concurrency:
                    state["active"] += 1
                    return Lease(resource)
                if not waiting:
                    if state["waiting"] >= max_waiters:
                        return "queue_full"
                    state["waiting"] += 1
                    waiting = True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "wait_expired"
            await asyncio.sleep(min(0.05, remaining))
    finally:
        if waiting:
            with _lock:
                _resources[resource]["waiting"] -= 1
