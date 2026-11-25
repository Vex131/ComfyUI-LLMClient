"""Application-authored, append-only tool permission events."""
import copy
import json

MARKER = "_llmclient_tool_policy"


def event(allowed, allow_local_web=False):
    policy = {"allowed": sorted(allowed), "allow_local_web": bool(allow_local_web)}
    content = ("Application tool permission policy (supersedes earlier policies): "
               + json.dumps(policy, sort_keys=True, separators=(",", ":"))
               + ". Only these regular tools are authorized for this execution. "
               "When registered, discovery tools may inspect the catalog and invoke only "
               "authorized regular tools.")
    return {"role": "user", "content": content, MARKER: policy}


def latest(history):
    for message in reversed(history):
        if isinstance(message, dict) and isinstance(message.get(MARKER), dict):
            return message[MARKER]
    return None


def outbound(messages, active_event=None):
    """Strip local provenance and restore active policy if compaction removed it."""
    result = copy.deepcopy(messages)
    if active_event and latest(result) != active_event[MARKER]:
        # Place the policy immediately before the current input, not in the
        # stable system prefix or inside an existing tool-call exchange.
        index = next((i for i in range(len(result) - 1, 0, -1)
                      if result[i].get("role") == "user"
                      and not str(result[i].get("content", "")).startswith("TOOL_RESULT(")),
                     len(result))
        result.insert(index, copy.deepcopy(active_event))
    for message in result:
        message.pop(MARKER, None)
    return result
