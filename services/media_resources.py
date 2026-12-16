"""Host-derived media allocation guards, not cumulative content limits."""
import ctypes
import os
import sys


def available_memory():
    """Return currently available physical memory when the OS exposes it."""
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        *[(name, ctypes.c_ulonglong) for name in (
                            "total", "available", "page_total", "page_available",
                            "virtual_total", "virtual_available", "extended")]]
        status = Status()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available
    else:
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            pass
    return None


def check_allocation(size, purpose="media", *, copies=1):
    """Reserve headroom for native conversions and concurrent host workloads.

    Each operation may use at most half the presently available RAM. This is
    deliberately dynamic; it places no limit on total source duration or bytes.
    Unknown OS availability still enforces address-space representability.
    """
    if type(size) is not int or size < 0 or size > sys.maxsize // max(1, copies):
        raise ValueError(f"Invalid or unrepresentable {purpose} allocation.")
    available = available_memory()
    if available is not None and size * copies > available // 2:
        raise ValueError(
            f"Host resource exhaustion: {purpose} needs approximately {size * copies} bytes "
            f"with {available} bytes currently available. Free system RAM or reduce media resolution.")


def check_payload(size, purpose="media payload"):
    # JSON encoding, HTTP buffering and the existing immutable media coexist.
    check_allocation(size, purpose, copies=3)
