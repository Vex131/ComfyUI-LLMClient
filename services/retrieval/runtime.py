"""Bounded model residency and synchronous execution leases."""
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import threading
import time
import gc
import json
import math

_EXTERNAL_INFERENCE = ContextVar("llmclient_external_retrieval", default=False)


@contextmanager
def external_inference():
    """Trusted transport scope: external work cannot evict another model."""
    token = _EXTERNAL_INFERENCE.set(True)
    try:
        yield
    finally:
        _EXTERNAL_INFERENCE.reset(token)


def canonical_gpu_uuid(value):
    """Use NVIDIA's prefix for both bare PyTorch and prefixed inventory UUIDs."""
    if value is None:
        return None
    text = str(value).lower()
    if text.startswith("gpu-"):
        text = text[4:]
    return "GPU-" + text


def cancelled(cancel):
    return cancel is not None and (cancel.is_set() if hasattr(cancel, "is_set") else cancel())


def check_cancel(cancel):
    if cancelled(cancel):
        raise RuntimeError("Retrieval operation cancelled.")


class ModelRuntime:
    def __init__(self, max_bytes=8 * 1024**3, idle_seconds=300, allow_gpu=False,
                 residency="on_demand", admission_timeout=30, device_budgets=None,
                 device_admission=None, model_overrides=None, execution_profiles=None,
                 enforce_live_overrides=False):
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
        from .settings import validate_model_overrides
        validate_model_overrides(model_overrides if model_overrides is not None else {})
        self.model_overrides = {key: dict(value) for key, value in (model_overrides or {}).items()}
        self.execution_profiles = {key: dict(value) for key, value in (execution_profiles or {}).items()}
        self.enforce_live_overrides = enforce_live_overrides
        if set(self.device_admission) != {"CPU", "GPU"} or any(
                type(v) is not int or not 1 <= v <= 8 for v in self.device_admission.values()):
            raise ValueError("Invalid device admission.")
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

    def execution_options(self, profile, device, precision=None, execution_profile=None):
        self.validate_device(profile.id, device)
        override = self.model_overrides.get(profile.id, self.model_overrides.get(profile.source, {}))
        current = None
        if self.enforce_live_overrides and device == "GPU":
            from .settings import load_settings
            current = load_settings()["runtime"]
            live = current["model_overrides"].get(
                profile.id, current["model_overrides"].get(profile.source, {}))
            fields = ("cuda_device", "expected_gpu_uuid")
            if any(override.get(field) != live.get(field) for field in fields):
                raise ValueError("Operator physical route changed; restart retrieval runtime.")
            if execution_profile is not None:
                initial = self.execution_profiles.get(execution_profile, {})
                approved = current["execution_profiles"].get(execution_profile, {})
                if any(initial.get(field) != approved.get(field) for field in fields):
                    raise ValueError("Operator physical route changed; restart retrieval runtime.")
        if execution_profile is not None:
            from .settings import load_settings
            approved = (current if current is not None else load_settings()["runtime"]
                        )["execution_profiles"].get(execution_profile)
            if approved is None or approved["device"] != device:
                raise ValueError("Unknown or incompatible execution profile.")
            for field in ("cuda_device", "expected_gpu_uuid", "precision"):
                if field in approved and field in override and approved[field] != override[field]:
                    raise ValueError("Execution profile conflicts with operator restriction.")
            override = {**override, **approved}
        if override.get("device", device) != device:
            raise ValueError("Device conflicts with operator model override.")
        if precision not in (None, "model-default", "bf16", "fp32", "fp16"):
            raise ValueError("Invalid precision.")
        configured = override.get("precision", "model-default")
        if precision not in (None, "model-default", configured) and "precision" in override:
            raise ValueError("Precision conflicts with operator model override.")
        selected = configured if precision in (None, "model-default") else precision
        return {**override, "precision": selected,
                "gpu_headroom_bytes": override.get("gpu_headroom_bytes", 1024**3),
                "max_batch_size": override.get("max_batch_size", 4),
                "max_batch_tokens": override.get("max_batch_tokens", 8192),
                "max_input_tokens": override.get("max_input_tokens", 32768)}

    def resolve_model_device(self, profile, device, execution_profile=None):
        self.validate_device(profile.id, device)
        override = self.execution_options(profile, device, execution_profile=execution_profile)
        if override.get("device", device) != device:
            raise ValueError("Device conflicts with operator model override.")
        actual = override.get("cuda_device", None) if device == "GPU" else None
        actual = actual or resolve_device(device)
        expected = override.get("expected_gpu_uuid")
        if device == "GPU" and expected:
            if not actual.startswith("cuda"):
                raise RuntimeError("Expected GPU UUID requires a CUDA device.")
            import torch
            uuid = getattr(torch.cuda.get_device_properties(actual), "uuid", None)
            if uuid is None or canonical_gpu_uuid(uuid) != canonical_gpu_uuid(expected):
                raise RuntimeError("GPU UUID does not match operator override.")
        return actual

    def gpu_memory(self, device):
        import torch
        props = torch.cuda.get_device_properties(device)
        free, total = torch.cuda.mem_get_info(device)
        uuid = getattr(props, "uuid", None)
        return {"device": str(device), "name": props.name,
                 "uuid": canonical_gpu_uuid(uuid),
                "free_bytes": free, "total_bytes": total,
                "allocated_bytes": torch.cuda.memory_allocated(device)}

    def estimate_model_bytes(self, profile):
        files = [p for p in Path(profile.path).rglob("*") if p.is_file()]
        fallback = sum(p.stat().st_size for p in files) * 2
        if profile.backend != "qwen-reranker":
            return fallback
        shards = [p for p in files if p.suffix == ".safetensors"]
        if not shards:
            return fallback
        widths = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2,
                  "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
        precision = profile.precisions[0] if len(profile.precisions) == 1 else "model-default"
        target = {"fp32": 4, "fp16": 2, "bf16": 2}.get(precision)
        total = 0
        try:
            for shard in shards:
                with shard.open("rb") as handle:
                    length_bytes = handle.read(8)
                    if len(length_bytes) != 8:
                        raise ValueError("Invalid safetensors header.")
                    length = int.from_bytes(length_bytes, "little")
                    if not 2 <= length <= 16 * 1024**2 or length + 8 > shard.stat().st_size:
                        raise ValueError("Invalid safetensors header length.")
                    header = json.loads(handle.read(length))
                if not isinstance(header, dict):
                    raise ValueError("Invalid safetensors header.")
                tensors = [v for k, v in header.items() if k != "__metadata__"]
                if not tensors:
                    raise ValueError("Empty safetensors header.")
                for tensor in tensors:
                    dtype, shape = tensor["dtype"], tensor["shape"]
                    if (dtype not in widths or not isinstance(shape, list) or
                            any(type(n) is not int or n < 0 for n in shape)):
                        raise ValueError("Invalid tensor metadata.")
                    floating = dtype.startswith(("F", "BF"))
                    width = (target or max(4, widths[dtype])) if floating else widths[dtype]
                    total += math.prod(shape) * width
            return max(total, 1)
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            return fallback

    @contextmanager
    def lease(self, key, profile, device, loader, cancel=None, execution_profile=None):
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
                yield from self._leased(key, profile, device, loader, cancel, deadline, execution_profile)
            finally:
                model_slot.release()
        finally:
            if waiting:
                with self._admission_lock:
                    self._waiting[device] -= 1
            slot.release()

    def _leased(self, key, profile, device, loader, cancel, deadline, execution_profile=None):
        try:
            if not self._lock.acquire(timeout=max(0, deadline - time.monotonic())):
                raise RuntimeError("Retrieval admission timed out.")
            try:
                now = time.monotonic()
                options = self.execution_options(profile, device, execution_profile=execution_profile)
                entry = self._models.get(key)
                if entry is None:
                    estimate = self.estimate_model_bytes(profile)
                    budget = self.device_budgets[device]
                    if estimate > budget:
                        raise RuntimeError("Model exceeds the residency budget.")
                    actual = (self.resolve_model_device(profile, device, execution_profile)
                              if device == "GPU" and (options.get("cuda_device") or options.get("expected_gpu_uuid"))
                              else None)
                    if profile.backend == "qwen-reranker" and device == "GPU":
                        actual = self.resolve_model_device(profile, device, execution_profile)
                        if actual.startswith("cuda"):
                            memory = self.gpu_memory(actual)
                            required = estimate + self.execution_options(profile, device, execution_profile=execution_profile)["gpu_headroom_bytes"] + 256 * 1024**2
                            if memory["free_bytes"] < required:
                                raise RuntimeError("Insufficient GPU memory for model admission.")
                    while sum(e["bytes"] for e in self._models.values() if e["device"] == device) + estimate > budget:
                        if profile.backend == "qwen-reranker" or _EXTERNAL_INFERENCE.get():
                            raise RuntimeError("Model residency budget is busy.")
                        victim = next((k for k, e in self._models.items()
                                       if not e["active"] and e["device"] == device), None)
                        if victim is None:
                            raise RuntimeError("Model residency budget is busy.")
                        self._remove(victim)
                    model = loader(profile, device)
                    entry = {"model": model, "bytes": estimate, "active": 0,
                              "used": now, "device": device, "actual_route": actual}
                    # The entry must be the runtime's only model reference before
                    # eviction: a loader local surviving the yield pins its weights
                    # while _remove tries to collect them and empty the cache.
                    del model
                    self._models[key] = entry
                    if cancelled(cancel):
                        self._remove(key)
                        raise RuntimeError("Retrieval operation cancelled.")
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
            except BaseException:
                if profile.backend == "qwen-reranker":
                    entry["failed"] = True
                raise
            finally:
                with self._lock:
                    entry["active"] -= 1
                    entry["used"] = time.monotonic()
                    if not entry["active"] and (self.residency == "on_demand" or entry.get("failed")):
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
            if (entry.get("actual_route") or "").startswith("cuda:"):
                import torch
                with torch.cuda.device(entry["actual_route"]):
                    torch.cuda.empty_cache()
                return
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
                        model_overrides=settings["model_overrides"],
                        execution_profiles=settings["execution_profiles"], enforce_live_overrides=True)


SHARED_RUNTIME = _shared_runtime()
