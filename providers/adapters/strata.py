"""Strata native token-count conversion and resource release."""
import json
from ..transport import _post


def _strata_count_body(payload):
    """Translate only the text/tool subset verified against Strata's converters."""
    allowed = {"model", "messages", "tools", "tool_choice", "reasoning_effort",
               "temperature", "top_p", "top_k", "max_tokens", "seed"}
    if set(payload) - allowed:
        return None
    if any(payload.get(k) is not None for k in ("response_format", "chat_template_kwargs", "reasoning")):
        return None
    effort = payload.get("reasoning_effort")
    if not isinstance(effort, str) or not effort.strip():
        return None
    result = {"model": payload.get("model"), "messages": []}
    effort = effort.strip().lower()
    if effort in ("none", "off", "minimal", "disabled", "false"):
        result["thinking"] = {"type": "disabled"}
    else:
        result["output_config"] = {"effort": effort}
    choice = payload.get("tool_choice")
    if choice not in (None, "auto", "none"):
        return None
    if choice != "none" and payload.get("tools"):
        converted = []
        for tool in payload["tools"]:
            if not isinstance(tool, dict) or set(tool) != {"type", "function"} or tool["type"] != "function":
                return None
            fn = tool["function"]
            if not isinstance(fn, dict) or set(fn) != {"name", "description", "parameters"}:
                return None
            converted.append({"name": fn["name"], "description": fn["description"], "input_schema": fn["parameters"]})
        result["tools"] = converted
    for index, message in enumerate(payload.get("messages", [])):
        if not isinstance(message, dict):
            return None
        role, content = message.get("role"), message.get("content")
        if role == "system":
            if index != 0 or not isinstance(content, str) or not content or content.startswith("x-anthropic-billing-header:"):
                return None
            result["system"] = content
            continue
        if role not in ("user", "assistant", "tool") or not isinstance(content, (str, type(None))):
            return None
        if role == "tool":
            if not isinstance(content, str) or not isinstance(message.get("tool_call_id"), str):
                return None
            result["messages"].append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": message["tool_call_id"], "content": content}]})
            continue
        calls, thought = message.get("tool_calls"), message.get("reasoning_content")
        if not calls and not thought:
            if not isinstance(content, str):
                return None
            result["messages"].append({"role": role, "content": content})
            continue
        if role != "assistant" or (thought is not None and not isinstance(thought, str)):
            return None
        blocks = []
        if thought:
            blocks.append({"type": "thinking", "thinking": thought})
        if content:
            blocks.append({"type": "text", "text": content})
        for call in calls or []:
            try:
                fn = call["function"]
                arguments = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                if not isinstance(arguments, dict) or not isinstance(call["id"], str):
                    return None
                blocks.append({"type": "tool_use", "id": call["id"], "name": fn["name"], "input": arguments})
            except (TypeError, KeyError, ValueError):
                return None
        if not blocks:
            return None
        result["messages"].append({"role": "assistant", "content": blocks})
    return result


async def unload(session, origin, headers, mode):
    if mode != "release_all":
        raise ValueError("Strata cannot offload weights to RAM; use release_all.")
    await _post(session, origin + "/unload", headers, json_body={})
    return "Strata model unloaded; it will load again on the next request."
