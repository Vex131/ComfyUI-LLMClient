"""Authenticated, process-local Generate session snapshots."""
import copy
import hashlib
import hmac
import json
import re
import secrets
import time
import uuid

from . import memory, continuation, instructions, session_media

_KEY = secrets.token_bytes(32)
_ENTRY_FIELDS = {
    "created_at", "messages", "runs", "generate_signature", "chat_schema_signature",
    "context_checkpoint", "context_usage_anchor", "workflow_history_version",
    "agent_representation_signature", "agent_authorization_signature",
    "live_continuation", "instructions",
}
_MESSAGE_FIELDS = {
    "role", "content", "reasoning_content", "tool_calls", "tool_call_id", "name",
    "function_call", "_llmclient_tool_policy",
}
_RUN_FIELDS = {"system_prompt", "model", "reasoning", "final"}


def _message(message):
    result = {key: copy.deepcopy(value) for key, value in message.items() if key in _MESSAGE_FIELDS}
    if isinstance(result.get("tool_calls"), list):
        calls = []
        for call in result["tool_calls"]:
            if not isinstance(call, dict):
                continue
            item = {key: copy.deepcopy(call[key]) for key in ("id", "type") if key in call}
            function = call.get("function")
            if isinstance(function, dict):
                item["function"] = {key: copy.deepcopy(function[key]) for key in ("name", "arguments")
                                    if key in function}
            calls.append(item)
        result["tool_calls"] = calls
    if isinstance(result.get("content"), list):
        parts = []
        for part in result["content"]:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                parts.append({"type": "text", "text": part.get("text", "")})
            elif part.get("type") == "image_url" and isinstance(part.get("image_url"), dict):
                parts.append({"type": "image_url", "image_url": {
                    key: part["image_url"][key] for key in ("url", "detail") if key in part["image_url"]}})
        result["content"] = parts
    if isinstance(result.get("function_call"), dict):
        result["function_call"] = {key: result["function_call"][key] for key in ("name", "arguments")
                                   if key in result["function_call"]}
    if isinstance(result.get("_llmclient_tool_policy"), dict):
        policy = result["_llmclient_tool_policy"]
        result["_llmclient_tool_policy"] = {key: policy[key] for key in ("allowed", "allow_local_web")
                                            if key in policy}
    return result


def snapshot(entry):
    result = {key: copy.deepcopy(value) for key, value in entry.items()
              if key in _ENTRY_FIELDS and key not in ("messages", "runs")}
    result["messages"] = [
        _message(message)
        for message in entry.get("messages", [])
    ]
    if "runs" in entry:
        result["runs"] = [
            {key: copy.deepcopy(value) for key, value in run.items() if key in _RUN_FIELDS}
            for run in entry["runs"]
        ]
    if isinstance(result.get("context_usage_anchor"), dict):
        result["context_usage_anchor"] = {key: result["context_usage_anchor"][key]
                                          for key in ("count", "digest", "tokens")
                                          if key in result["context_usage_anchor"]}
    if isinstance(result.get("context_checkpoint"), dict):
        checkpoint = result["context_checkpoint"]
        result["context_checkpoint"] = {key: checkpoint[key] for key in ("end", "summary") if key in checkpoint}
        if isinstance(checkpoint.get("pinned"), list):
            result["context_checkpoint"]["pinned"] = [_message(message) for message in checkpoint["pinned"]
                                                         if isinstance(message, dict)]
    return result


def empty():
    return {"created_at": time.time(), "messages": []}


def _encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def pack(entry, provenance):
    entry, media = session_media.extract(snapshot(entry))
    body = {"version": 2 if media else 1, "entry": entry, "provenance": copy.deepcopy(provenance)}
    if media:
        body["media"] = media
    size = sum(len(chunk.encode("utf-8")) for chunk in
               json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                                allow_nan=False).iterencode(body))
    session_media.require_memory(size * 4)
    raw = _encoded(body)
    signature = hmac.new(_KEY, raw, hashlib.sha256).hexdigest().encode("ascii")
    encoded = raw[:-1] + b',"signature":"' + signature + b'"}'
    return encoded.decode("utf-8")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _constant(value):
    raise ValueError("Non-finite JSON number")


def unpack(value):
    if not isinstance(value, str):
        raise ValueError("Session input must be a session STRING.")
    session_media.require_memory(len(value) * 4)
    try:
        body = json.loads(value, object_pairs_hook=_object, parse_constant=_constant)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid session JSON. Connect a Generate session output.") from exc
    if isinstance(body, list):
        raise ValueError("Legacy transcript arrays cannot be inherited. Connect a Generate session output.")
    if (not isinstance(body, dict) or type(body.get("version")) is not int
            or body["version"] not in (1, 2)
            or set(body) != ({"version", "entry", "provenance", "signature"}
                             | ({"media"} if body["version"] == 2 else set()))):
        raise ValueError("Invalid session envelope. Connect a Generate session output.")
    signature = body.pop("signature")
    try:
        expected = hmac.new(_KEY, _encoded(body), hashlib.sha256).hexdigest()
        valid = isinstance(signature, str) and hmac.compare_digest(signature, expected)
    except (TypeError, ValueError, RecursionError):
        valid = False
    if not valid:
        raise ValueError("Session authentication failed or the server restarted. Re-run the upstream Generate node.")
    entry, provenance = body["entry"], body["provenance"]
    try:
        if body["version"] == 2:
            media = body["media"]
            refs = session_media.references(entry)
            if not isinstance(media, dict) or set(media) != refs:
                raise ValueError
            for digest, data in media.items():
                if (not isinstance(data, str) or not data.startswith("data:image/")
                        or ";base64," not in data
                        or hashlib.sha256(data.encode("utf-8")).hexdigest() != digest):
                    raise ValueError
            entry = session_media.restore(entry, media)
        _validate(entry, provenance)
    except (ValueError, TypeError, KeyError):
        raise ValueError("Invalid session envelope. Re-run the upstream Generate node.") from None
    return copy.deepcopy(entry), copy.deepcopy(provenance)


def _validate(entry, provenance):
    if (not isinstance(entry, dict) or set(entry) - _ENTRY_FIELDS
            or not memory._valid_timestamp(entry.get("created_at"))
            or not isinstance(entry.get("messages"), list)
            or not isinstance(entry.get("runs", []), list)
            or not isinstance(provenance, dict)):
        raise ValueError
    if "live_continuation" in entry and not continuation.valid(entry["live_continuation"]):
        raise ValueError
    if "instructions" in entry and not instructions.valid(entry["instructions"]):
        raise ValueError
    for message in entry["messages"]:
        if (not isinstance(message, dict) or set(message) - _MESSAGE_FIELDS
                or message.get("role") not in ("user", "assistant", "tool", "system", "function")):
            raise ValueError
    for run in entry.get("runs", []):
        if not isinstance(run, dict) or set(run) - _RUN_FIELDS:
            raise ValueError
    persistent = provenance.get("persistent")
    if type(persistent) is not bool or type(provenance.get("omitted")) is not bool:
        raise ValueError
    keys = {"persistent", "turns", "omitted"}
    if persistent:
        keys |= {"identifier", "revision", "digest"}
        memory.parse_session(provenance["identifier"])
        revision = provenance.get("revision")
        if ((revision is not None and (not isinstance(revision, str)
                                      or not re.fullmatch(r"[0-9a-f]{32}", revision)))
                or not isinstance(provenance.get("digest"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", provenance["digest"])):
            raise ValueError
    if set(provenance) != keys or not isinstance(provenance["turns"], list):
        raise ValueError
    prior_messages = prior_runs = 0
    for turn in provenance["turns"]:
        if (not isinstance(turn, dict) or set(turn) != {
                "id", "message_start", "message_end", "run_start", "run_end"}
                or not isinstance(turn["id"], str) or not re.fullmatch(r"[0-9a-f]{32}", turn["id"])):
            raise ValueError
        ms, me, rs, re_ = (turn[k] for k in ("message_start", "message_end", "run_start", "run_end"))
        if (any(type(n) is not int for n in (ms, me, rs, re_))
                or not prior_messages <= ms <= me <= len(entry["messages"])
                or not prior_runs <= rs <= re_ <= len(entry.get("runs", []))):
            raise ValueError
        prior_messages, prior_runs = me, re_


def turn_id():
    return uuid.uuid4().hex
