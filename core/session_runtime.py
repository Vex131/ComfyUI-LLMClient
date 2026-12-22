"""Process-local, node-owned temporary conversations; never written to disk."""
import asyncio
import re
from contextlib import asynccontextmanager

from . import session_media


# Refuse new temporary state rather than silently evicting somebody's conversation.
MAX_BYTES = 128 * 1024 * 1024
MAX_NODES = 256
_states = {}
_locks = {}


def valid_owner(owner):
    return isinstance(owner, str) and re.fullmatch(r"[0-9a-f]{32}", owner) is not None


class State:
    def __init__(self, owner, selection):
        self.owner, self.selection = owner, selection
        prior = _states.get(owner)
        self.encoded = prior[1] if prior and prior[0] == selection else None

    def remember(self, encoded):
        if self.owner is None:
            return
        size = len(encoded.encode("utf-8"))
        total = sum(item[2] for key, item in _states.items() if key != self.owner) + size
        if total > MAX_BYTES or (self.owner not in _states and len(_states) >= MAX_NODES):
            raise ValueError("Temporary session storage is full. Enable memory to save the "
                             "conversation or select a different session; previous history is unchanged.")
        session_media.require_memory(size * 4)
        _states[self.owner] = (self.selection, encoded, size)

    def clear(self):
        if self.owner is not None:
            _states.pop(self.owner, None)


@asynccontextmanager
async def conversation(owner, selection):
    if owner and not valid_owner(owner):
        raise ValueError("Invalid Generate session owner; expected a 32-hex identifier.")
    if not owner:
        yield State(None, selection)
        return
    # A node's temporary updates must serialize just like writes to a saved session.
    lock, users = _locks.get(owner, (asyncio.Lock(), 0))
    _locks[owner] = (lock, users + 1)
    try:
        async with lock:
            yield State(owner, selection)
    finally:
        _, users = _locks[owner]
        if users == 1:
            _locks.pop(owner)
        else:
            _locks[owner] = (lock, users - 1)
