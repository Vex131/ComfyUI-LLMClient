"""Reusable structured text and pattern extraction."""

import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal

from .structured_output import strict_json


class ExtractError(ValueError):
    pass


class MissingExtractValue(ExtractError):
    pass


def parse_patterns(text: str) -> list:
    pairs = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            label, spec = line.split("=", 1)
        else:
            label, spec = line, ""
        label = label.strip()
        if not label:
            continue
        pairs.append((label, spec.strip()))
    return pairs


def parse_json_output(text: str) -> dict:
    candidate = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", candidate, re.DOTALL)
    if fenced:
        candidate = fenced.group(1).strip()
    try:
        data = json.loads(candidate)
    except ValueError:
        # LLMs sometimes add prose before or after an otherwise valid object.
        decoder = json.JSONDecoder()
        data = None
        match = re.search(r"\{", candidate)
        if match:
            try:
                parsed, _ = decoder.raw_decode(candidate, match.start())
            except ValueError:
                pass
            else:
                if isinstance(parsed, dict):
                    data = parsed
        if data is None:
            raise ExtractError(
                "Output is not valid JSON. Fix the agent's JSON output, or switch this node to regex mode."
            )
    if not isinstance(data, dict):
        raise ExtractError("Expected a top-level JSON object, got {}.".format(type(data).__name__))
    return data


def _stringify(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def extract_all(text: str, mode: str, pairs: list) -> list:
    data = parse_json_output(text) if mode == "json" else None
    values = []
    for label, spec in pairs:
        if mode == "json":
            path = spec or label
            current = data
            found = True
            for part in path.split("."):
                if isinstance(current, dict) and part in current:
                    current = current[part]
                else:
                    found = False
                    break
            values.append(_stringify(current) if found else "")
        else:
            if not spec:
                raise ExtractError("regex mode needs a pattern for '{}', e.g. '{} = ...'".format(label, label))
            try:
                match = re.search(spec, text or "")
            except re.error as exc:
                raise ExtractError("Invalid regex for '{}': {}".format(label, exc))
            if not match:
                values.append("")
                continue
            groups = match.groupdict()
            if groups.get("value") is not None:
                values.append(groups["value"])
            elif match.groups():
                values.append(match.group(1) if match.group(1) is not None else "")
            else:
                values.append(match.group(0))
    return values


_TYPED_DECLARATION = re.compile(r"^([^:=]+?)\s*:\s*(STRING|INT|FLOAT|BOOLEAN)\s*=\s*(.*)$")
_PATH_PART = re.compile(r"([^\.\[\]]+)|\[([0-9]+)\]")
_SAFE_INT = (1 << 53) - 1
TYPED_TYPES = ("STRING", "INT", "FLOAT", "BOOLEAN")
# Compatibility sockets exposed directly by the backend. Further declarations
# are carried in ExtractedFields and routed through LLMExtractOutput.
TYPED_DIRECT_SLOTS_PER_TYPE = 4
TYPED_UNUSED = object()
TYPED_MAX_TEXT_BYTES = 1024 * 1024
TYPED_MAX_PATTERN_BYTES = 8192


def _typed_bounded_text(value, limit, description):
    if not isinstance(value, str) or len(value) > limit:
        raise ExtractError("{} must be a UTF-8 string of at most {} bytes.".format(description, limit))
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise ExtractError("{} must be valid UTF-8.".format(description)) from exc
    if size > limit:
        raise ExtractError("{} must be a UTF-8 string of at most {} bytes.".format(description, limit))
    return value


def parse_typed_patterns(text):
    """Group declarations by type, preserving each type's declaration order."""
    text = _typed_bounded_text(text, TYPED_MAX_PATTERN_BYTES, "Typed patterns")
    declarations = {}
    labels = set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _TYPED_DECLARATION.fullmatch(line)
        if not match:
            raise ExtractError("Expected 'label : TYPE = pattern' with TYPE STRING, INT, FLOAT or BOOLEAN.")
        label, kind, spec = match.groups()
        label = label.strip()
        if label in labels:
            raise ExtractError("Duplicate typed output label '{}'.".format(label))
        if not label:
            raise ExtractError("Typed output labels must not be empty.")
        labels.add(label)
        declarations.setdefault(kind, []).append((label, spec.strip()))
    if not declarations:
        raise ExtractError("Set at least one typed declaration.")
    return declarations


def _typed_path(data, path, label):
    if not path or len(path) > 512:
        raise ExtractError("Invalid or too long JSON path for '{}'.".format(label))
    parts = []
    pos = 0
    expect_key = True
    while pos < len(path):
        if path[pos] == ".":
            if expect_key:
                raise ExtractError("Invalid JSON path for '{}'.".format(label))
            expect_key = True
            pos += 1
            continue
        match = _PATH_PART.match(path, pos)
        if not match or (expect_key and match.group(1) is None) or (not expect_key and match.group(1) is not None):
            raise ExtractError("Invalid JSON path for '{}'.".format(label))
        key, index = match.groups()
        if index is not None and (len(index) > 7 or int(index) > 1000000):
            raise ExtractError("JSON path index too large for '{}'.".format(label))
        parts.append(key if key is not None else int(index))
        if len(parts) > 32:
            raise ExtractError("JSON path too deep for '{}'.".format(label))
        expect_key = False
        pos = match.end()
    if expect_key:
        raise ExtractError("Invalid JSON path for '{}'.".format(label))
    current = data
    for part in parts:
        if current is None:
            raise ExtractError("Null value while reading '{}' at '{}'.".format(label, path))
        container = dict if isinstance(part, str) else list
        if not isinstance(current, container):
            raise ExtractError("Incompatible JSON path value for '{}' at '{}'.".format(label, path))
        if (isinstance(part, str) and part not in current
                or isinstance(part, int) and part >= len(current)):
            raise MissingExtractValue("Missing value for '{}' at '{}'.".format(label, path))
        current = current[part]
    if current is None:
        raise ExtractError("Null value for '{}' at '{}'.".format(label, path))
    return current


def _typed_value(value, kind, label):
    valid = False
    if kind == "STRING":
        valid = isinstance(value, str)
    elif kind == "INT":
        if type(value) is int or isinstance(value, Decimal):
            valid = value == int(value)
            if valid:
                value = int(value)
    elif kind == "FLOAT":
        if isinstance(value, Decimal) or type(value) is float or (type(value) is int and abs(value) <= _SAFE_INT):
            try:
                value = float(value)
                valid = math.isfinite(value)
            except OverflowError:
                pass
    elif kind == "BOOLEAN":
        valid = type(value) is bool
    if not valid:
        raise ExtractError("Value for '{}' must be a valid {}.".format(label, kind))
    return value


def extract_typed(text, mode, declarations, on_missing="error"):
    if on_missing not in ("error", "continue", "block"):
        raise ExtractError("Invalid typed on_missing policy.")
    if mode != "json":
        raise ExtractError("Typed extraction supports JSON only; use LLM Pattern Extract for regex.")
    text = _typed_bounded_text(text, TYPED_MAX_TEXT_BYTES, "Typed input")
    try:
        data = strict_json(text, TYPED_MAX_TEXT_BYTES, exact=True)
    except ValueError as exc:
        detail = str(exc) if not isinstance(exc, json.JSONDecodeError) else "Invalid JSON syntax"
        raise ExtractError("Typed input must be a valid complete JSON object. " + detail) from None
    if not isinstance(data, dict):
        raise ExtractError("Typed input must be a valid complete JSON object.")
    result = []
    missing = False
    for slot in range(max(TYPED_DIRECT_SLOTS_PER_TYPE, max(map(len, declarations.values()), default=0))):
        for kind in TYPED_TYPES:
            entries = declarations.get(kind, [])
            if slot >= len(entries):
                result.append(TYPED_UNUSED)
                continue
            label, spec = entries[slot]
            try:
                value = _typed_path(data, spec or label, label)
            except MissingExtractValue:
                if on_missing == "error":
                    raise
                missing = True
                result.append(TYPED_UNUSED)
                continue
            result.append(_typed_value(value, kind, label))
    return [TYPED_UNUSED] * len(result) if missing and on_missing == "block" else result


@dataclass(frozen=True)
class ExtractedFields:
    """Execution-only values for declaration-driven outputs beyond direct slots."""

    values: tuple
    typed: bool = False

    def select(self, index):
        if type(index) is not int or index < 0:
            raise ExtractError("Extracted field index must be a nonnegative integer.")
        kind = TYPED_TYPES[index % len(TYPED_TYPES)] if self.typed else "STRING"
        value = self.values[index] if index < len(self.values) else TYPED_UNUSED if self.typed else ""
        return kind, value
