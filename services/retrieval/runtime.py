"""Bounded model residency and synchronous execution leases."""
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
import threading
import time
import gc


def cancelled(cancel):
    return cancel is not None and (cancel.is_set() if hasattr(cancel, "is_set") else cancel())


def check_cancel(cancel):
    if cancelled(cancel):
        raise RuntimeError("Retrieval operation cancelled.")


class ModelRuntime:
    def __init__(self, max_bytes=8 * 1024**3, idle_seconds=300, allow_gpu=False,
                 residency="on_demand", admission_timeout=30, device_budgets=None,
                 device_admission=None, model_overrides=None):
        if residency not in ("on_demand", "idle_timeout", "resident"):
            raise ValueError("Invalid residency policy.")
        if idle_seconds < 0 or admission_timeout <= 0 or max_bytes <= 0:
            raise ValueError("Invalid runtime limits.")
        self.max_bytes = max_bytes
        self.device_budgets = dict(device_budgets or {"CPU": max_bytes, "GPU": max_bytes})
        if set(self.device_budgets) != {"CPU", "GPU"} or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < float("inf")
                for v in self.device_budgets.values()):
            raise ValueError("Invalid per-device budgets.")
        self.idle_seconds = idle_seconds
        self.allow_gpu = allow_gpu
        self.residency = residency
        self.admission_timeout = admission_timeout
        self._lock = threading.RLock()
        self.device_admission = dict(device_admission or {"CPU": 1, "GPU": 1})
        self.model_overrides = dict(model_overrides or {})
        if set(self.device_admission) != {"CPU", "GPU"} or any(
                type(v) is not int or not 1 <= v <= 8 for v in self.device_admission.values()):
            raise ValueError("Invalid device admission.")
        for override in self.model_overrides.values():
            if (not isinstance(override, dict) or set(override) - {"device", "admission"}
                    or ("device" in override and override["device"] not in ("CPU", "GPU"))
                    or ("admission" in override and
                        (type(override["admission"]) is not int or not 1 <= override["admission"] <= 8))):
                raise ValueError("Invalid model override.")
        self._slots = {device: threading.BoundedSemaphore(count)
                       for device, count in self.device_admission.items()}
        self._admission_lock = threading.Lock()
        self._model_slots = {}
        self._waiting = {"CPU": 0, "GPU": 0}
        self._models = OrderedDict()

    def validate_device(self, model_id, device):
        if device not in self._slots or (device == "GPU" and not self.allow_gpu):
            raise ValueError("Device is not permitted for retrieval.")
        required = self.model_overrides.get(model_id, {}).get("device")
        if required and required != device:
            raise ValueError("Device conflicts with operator model override.")

    @contextmanager
    def lease(self, key, profile, device, loader, cancel=None):
        self.validate_device(profile.id, device)
        check_cancel(cancel)
        slot = self._slots[device]
        deadline = time.monotonic() + self.admission_timeout
        with self._admission_lock:
            self._waiting[device] += 1
        waiting = True
        try:
            while not slot.acquire(timeout=max(0, min(0.1, deadline - time.monotonic()))):
                check_cancel(cancel)
                if time.monotonic() >= deadline:
                    raise RuntimeError("Retrieval admission timed out.")
        except BaseException:
            with self._admission_lock:
                self._waiting[device] -= 1
            raise
        try:
            check_cancel(cancel)
            with self._admission_lock:
                slot_key = (profile.id, device)
                model_slot = self._model_slots.get(slot_key)
                if model_slot is None:
                    capacity = self.model_overrides.get(profile.id, {}).get("admission", 1)
                    model_slot = self._model_slots[slot_key] = threading.BoundedSemaphore(capacity)
            while not model_slot.acquire(timeout=max(0, min(0.1, deadline - time.monotonic()))):
                check_cancel(cancel)
                if time.monotonic() >= deadline:
                    raise RuntimeError("Retrieval admission timed out.")
            try:
                check_cancel(cancel)
                with self._admission_lock:
                    self._waiting[device] -= 1
                    waiting = False
                yield from self._leased(key, profile, device, loader, cancel, deadline)
            finally:
                model_slot.release()
        finally:
            if waiting:
                with self._admission_lock:
                    self._waiting[device] -= 1
            slot.release()

    def _leased(self, key, profile, device, loader, cancel, deadline):
        try:
            if not self._lock.acquire(timeout=max(0, deadline - time.monotonic())):
                raise RuntimeError("Retrieval admission timed out.")
            try:
                now = time.monotonic()
                entry = self._models.get(key)
                if entry is None:
                    estimate = sum(p.stat().st_size for p in Path(profile.path).rglob("*") if p.is_file()) * 2
                    budget = self.device_budgets[device]
                    if estimate > budget:
                        raise RuntimeError("Model exceeds the residency budget.")
                    while sum(e["bytes"] for e in self._models.values() if e["device"] == device) + estimate > budget:
                        victim = next((k for k, e in self._models.items()
                                       if not e["active"] and e["device"] == device), None)
                        if victim is None:
                            raise RuntimeError("Model residency budget is busy.")
                        self._remove(victim)
                    entry = {"model": loader(profile, device), "bytes": estimate, "active": 0,
                              "used": now, "device": device}
                    self._models[key] = entry
                elif entry["device"] != device:
                    raise ValueError("Runtime key reused across devices.")
                self._models.move_to_end(key)
                timer = entry.pop("timer", None)
                if timer is not None:
                    timer.cancel()
                entry["active"] += 1
            finally:
                self._lock.release()
            try:
                yield entry["model"]
            finally:
                with self._lock:
                    entry["active"] -= 1
                    entry["used"] = time.monotonic()
                    if not entry["active"] and self.residency == "on_demand":
                        self._remove(key)
                    elif not entry["active"] and self.residency == "idle_timeout":
                        stamp = entry["used"]
                        def expire():
                            with self._lock:
                                current = self._models.get(key)
                                if current is entry and not entry["active"] and entry["used"] == stamp:
                                    self._remove(key)
                        timer = threading.Timer(max(0, self.idle_seconds), expire)
                        timer.daemon = True
                        entry["timer"] = timer
                        timer.start()
        finally:
            pass

    def stats(self):
        with self._lock:
            now = time.monotonic()
            with self._admission_lock:
                waiting = dict(self._waiting)
            models = []
            for key, entry in self._models.items():
                backend = entry["model"]
                if isinstance(backend, tuple) and len(backend) == 2:
                    backend = backend[1]
                actual = getattr(backend, "device", None)
                models.append({"model": key[0], "requested_device": entry["device"],
                               "actual_device": str(actual) if actual is not None else None,
                               "active": entry["active"], "estimated_bytes": entry["bytes"],
                               "idle_expires_in": max(0, self.idle_seconds - (now - entry["used"]))
                               if self.residency == "idle_timeout" and not entry["active"] else None})
            return {"resident": len(self._models), "active": sum(e["active"] for e in self._models.values()),
                    "estimated_bytes": sum(e["bytes"] for e in self._models.values()),
                      "residency": self.residency,
                      "models": models, "admission_waiting": waiting,
                      "observed_process_bytes": None, "observed_allocator_bytes": None,
                      "memory_accounting": "estimated model residency, not total process or device memory",
                     "devices": {device: {"resident": sum(e["device"] == device for e in self._models.values()),
                                           "active": sum(e["active"] for e in self._models.values() if e["device"] == device),
                                           "estimated_bytes": sum(e["bytes"] for e in self._models.values() if e["device"] == device),
                                           "budget_bytes": self.device_budgets[device],
                                           "admission": self.device_admission[device]}
                                 for device in self._slots}}

    def _remove(self, key):
        entry = self._models.pop(key)
        timer = entry.pop("timer", None)
        if timer:
            timer.cancel()
        entry.pop("model", None)
        if entry["device"] == "GPU":
            gc.collect()
            try:
                import comfy.model_management as management
                management.soft_empty_cache()
            except ImportError:
                pass

    def release(self, model_id=None):
        with self._lock:
            matches = [(key, entry) for key, entry in self._models.items()
                       if model_id is None or key[0] == model_id]
            busy = sum(bool(entry["active"]) for _, entry in matches)
            for key, entry in matches:
                if not entry["active"]:
                    self._remove(key)
            return {"released": len(matches) - busy, "busy": busy}


def resolve_device(device):
    if device == "CPU":
        return "cpu"
    if device != "GPU":
        raise ValueError("Unknown retrieval device.")
    import comfy.model_management as management
    result = management.get_torch_device()
    if str(result).startswith("cpu"):
        raise RuntimeError("No GPU is available for retrieval. Select CPU in LLM RAG Config.")
    return str(result)


def device_capabilities():
    """Report resolved device, without claiming a ComfyUI concurrency lock."""
    try:
        gpu = resolve_device("GPU")
    except (ImportError, RuntimeError):
        gpu = None
    return {"CPU": {"available": True, "actual": "cpu"},
            "GPU": {"available": gpu is not None, "actual": gpu,
                    "permitted": SHARED_RUNTIME.allow_gpu,
                    "comfy_concurrency_lock": False}}


async def run_async(function, *args):
    # Imported only at invocation time to avoid documents/retrieval cycles.
    from ..documents import run_cpu_task
    return await run_cpu_task(function, *args)


def _shared_runtime():
    from .settings import load_settings
    settings = load_settings()["runtime"]
    return ModelRuntime(idle_seconds=settings["idle_seconds"], allow_gpu=settings["allow_gpu"],
                        residency=settings["residency"], admission_timeout=settings["admission_timeout"],
                        device_budgets={"CPU": settings["cpu_max_bytes"], "GPU": settings["gpu_max_bytes"]},
                        device_admission={"CPU": settings["cpu_model_admission"],
                                          "GPU": settings["gpu_model_admission"]},
                        model_overrides=settings["model_overrides"])


SHARED_RUNTIME = _shared_runtime()
