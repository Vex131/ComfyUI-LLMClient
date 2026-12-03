"""Shared tool-protocol parsing used by agent execution and workflow context."""
import json
import re

try:
    from ..services import structured_output
except ImportError:
    from services import structured_output


def _balanced_objects(text: str) -> list:
    objects = []
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth == 0:
                continue
            depth -= 1
            if depth == 0 and start >= 0:
                objects.append(text[start:i + 1])
                start = -1
    return objects


def parse_react(text: str, strict=False):
    if strict:
        try:
            obj = structured_output.strict_json(text)
        except ValueError:
            return None
        return obj if isinstance(obj, dict) else None
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text or "", re.DOTALL)
    for candidate in fenced + _balanced_objects(text or ""):
        try:
            obj = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(obj, dict) and ("final" in obj or "tool" in obj):
            return obj
    return None
