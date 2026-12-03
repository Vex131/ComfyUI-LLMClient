"""Single process-wide provider discovery and token-count cache."""
import hashlib
import time
from collections import OrderedDict
from .transport import normalize_root


_native_instances = OrderedDict()


_native_results = OrderedDict()


def _bounded_put(cache, key, value, maximum=128):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > maximum:
        cache.popitem(last=False)


def _instance_key(base_url, api_key):
    return (normalize_root(base_url), hashlib.sha256(api_key.encode("utf-8")).hexdigest())


def _valid_count(value, minimum=0):
    return isinstance(value, int) and not isinstance(value, bool) and minimum <= value <= 10**12


def reliable_context(base_url, api_key, model):
    """Return only fresh provider metadata scoped to the selected model."""
    instance = _native_instances.get(_instance_key(base_url, api_key))
    if not instance or instance.get("expires", 0) <= time.monotonic():
        return None
    if instance.get("profile") == "vllm":
        capacity = (instance.get("model_contexts") or {}).get(model)
    elif instance.get("profile") == "strata":
        capacity = instance.get("context") if model == instance.get("context_model") else None
    elif instance.get("profile") == "llamacpp":
        capacity = instance.get("context") if model in instance.get("models", ()) else None
    else:
        return None
    return capacity if _valid_count(capacity, 1) else None
