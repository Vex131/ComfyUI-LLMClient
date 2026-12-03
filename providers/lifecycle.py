"""Dispatch model-resource operations to the detected provider adapter."""
from .profiles import CAPABILITIES
from .transport import origin_root, _headers
from .adapters import llamacpp, strata, vllm


UNLOAD_TIMEOUT = 120

POLL_INTERVAL = 0.5


async def unload_command(session, base_url: str, api_key: str, profile: str, mode: str, model_id: str, *, poll_interval=POLL_INTERVAL) -> str:
    if mode not in ("release_all", "offload_vram_to_ram"):
        raise ValueError("Unknown unload mode: {}. Use release_all or vLLM offload_vram_to_ram.".format(mode))
    capability = CAPABILITIES.get(profile, {}).get("unload")
    if capability is None:
        raise ValueError("Provider '{}' does not expose an unload API".format(profile))

    origin = origin_root(base_url)
    headers = _headers(api_key)

    if capability == "strata":
        return await strata.unload(session, origin, headers, mode)
    if capability == "sleep":
        return await vllm.unload(session, origin, headers, mode, poll_interval)
    return await llamacpp.unload(session, origin, headers, mode, model_id, poll_interval)
