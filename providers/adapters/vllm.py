"""vLLM sleep, weight restoration and owned lifecycle state."""
import asyncio
from ..transport import origin_root, normalize_root, _headers, _get_json, _post


# Sleep level is not reported by vLLM; remember only operations we initiated.
_vllm_sleep_levels = {}


async def _sleeping(session, origin, headers):
    data = await _get_json(session, origin + "/is_sleeping", headers)
    value = data.get("is_sleeping") if isinstance(data, dict) else data
    return value if isinstance(value, bool) else None


async def ensure_vllm_awake(session, base_url, api_key):
    """Restore only sleep operations whose level is known; never guess level 1."""
    origin = origin_root(base_url)
    if origin not in _vllm_sleep_levels:
        # No management traffic for ordinary providers. Known vLLM servers can
        # be checked without waking them, including after ComfyUI restarts.
        try:
            try:
                from ... import config
            except ImportError:
                import config
            entry = config.cached_entry(base_url) or config.cached_entry(normalize_root(base_url)) or {}
        except (ImportError, OSError, ValueError):
            return
        if entry.get("profile") != "vllm":
            return
        if await _sleeping(session, origin, _headers(api_key)) is True:
            raise RuntimeError("vLLM is sleeping at an unknown level. Restore it safely or restart vLLM before generating.")
        return
    level = _vllm_sleep_levels[origin]
    headers = _headers(api_key)
    if level not in (1, 2):
        raise RuntimeError("Previous vLLM lifecycle operation did not complete. Recover or restart both vLLM and ComfyUI before generating.")
    if await _sleeping(session, origin, headers) is not True:
        raise RuntimeError("Cannot confirm vLLM sleep state; recover or restart both vLLM and ComfyUI before generating.")
    if _vllm_sleep_levels.get(origin) != level:
        raise RuntimeError("Another vLLM lifecycle operation is in progress; retry after it completes.")
    # Mark uncertain before any state-changing request (including cancellation).
    _vllm_sleep_levels[origin] = None
    if level == 1:
        await _post(session, origin + "/wake_up", headers)
    else:
        await _post(session, origin + "/wake_up?tags=weights", headers)
        await _post(session, origin + "/collective_rpc", headers, {"method": "reload_weights"})
        await _post(session, origin + "/wake_up?tags=kv_cache", headers)
        await _post(session, origin + "/reset_prefix_cache", headers)
    if await _sleeping(session, origin, headers) is not False:
        raise RuntimeError("vLLM wake-up was not confirmed; inference blocked.")
    _vllm_sleep_levels.pop(origin, None)


async def unload(session, origin, headers, mode, poll_interval):
    level = 1 if mode == "offload_vram_to_ram" else 2
    sleeping = await _sleeping(session, origin, headers)
    if sleeping is True:
        if _vllm_sleep_levels.get(origin) == level:
            return "vLLM already sleeping at requested level {}.".format(level)
        raise RuntimeError("vLLM already sleeping at another or unknown level; restore it before changing modes.")
    if sleeping is not False:
        raise RuntimeError("vLLM sleep status unavailable. Enable sleep mode and the development API.")
    if origin in _vllm_sleep_levels:
        raise RuntimeError("Previous vLLM lifecycle state is uncertain; recover or restart both servers.")
    _vllm_sleep_levels[origin] = None
    await _post(session, origin + "/sleep?level={}".format(level), headers)
    while await _sleeping(session, origin, headers) is not True:
        await asyncio.sleep(poll_interval)
    _vllm_sleep_levels[origin] = level
    return ("vLLM sleeping (level 1): weights offloaded to RAM." if level == 1
            else "vLLM sleeping (level 2): weights discarded.")
