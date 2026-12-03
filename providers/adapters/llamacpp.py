"""llama.cpp router protocol, status validation and unloading."""
import asyncio
from ..transport import _post
from ..errors import provider_http_error


def _router_states(data):
    entries = data.get("data") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        return None
    states = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            return None
        status = entry.get("status")
        if not isinstance(status, dict) or status.get("value") not in (
                "loaded", "unloaded", "loading", "sleeping", "unloading", "downloading", "incomplete"):
            return None
        states[entry["id"]] = status["value"]
    return states


async def unload(session, origin, headers, mode, model_id, poll_interval):
    if mode != "release_all":
        raise ValueError("llama.cpp cannot offload weights to RAM; use release_all.")

    async def states():
        async with session.get(origin + "/models", headers=headers, allow_redirects=False) as resp:
            if resp.status != 200:
                raise provider_http_error(resp.status, await resp.text())
            result = _router_states(await resp.json(content_type=None))
        if result is None:
            raise ValueError("llama.cpp server is not running in router mode, no unload API available")
        if model_id not in result:
            raise ValueError("Selected model is not registered on the llama.cpp router: {}".format(model_id))
        return result[model_id]

    state = await states()
    if state == "unloaded":
        return "llama.cpp model '{}' already unloaded.".format(model_id)
    if state not in ("loaded", "sleeping"):
        raise RuntimeError("Cannot unload llama.cpp model while its state is {}.".format(state))
    result = await _post(session, origin + "/models/unload", headers, {"model": model_id}, read_json=True)
    if not isinstance(result, dict) or result.get("success") is not True:
        raise RuntimeError("llama.cpp router did not acknowledge model unload.")
    while await states() != "unloaded":
        await asyncio.sleep(poll_interval)
    return "llama.cpp model '{}' unloaded; it will load again on the next request.".format(model_id)
