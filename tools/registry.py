"""Execution-local permissions, validation and generic dispatch."""

import inspect
import asyncio
import json
import time
from dataclasses import dataclass
from types import MappingProxyType

from .features import DEFINITIONS as _DEFINITIONS, regular_names, discovery_names
from .features.definition import ToolDefinition
try:
    from ..core import execution_events
except ImportError:
    from core import execution_events

MAX_RESULT = 24000
MAX_ARGUMENTS = 24000
DEFAULT_SCHEMA_BUDGET = 8000
_MESSAGES = {
    "unknown": "Tool not found.",
    "disabled": "Tool is disabled.",
    "unavailable": "Tool is unavailable.",
    "invalid_arguments": "Invalid tool arguments.",
    "execution_failure": "Tool execution failed.",
    "resource_limit": "Tool resource limit exceeded.",
}


class _ResourceLimit(ValueError):
    pass


@dataclass(frozen=True)
class ToolContext:
    """Immutable execution grants and references to host-owned services."""
    allowed: object = None
    assets: object = None
    inspection: object = None
    index: object = None
    allow_local_web: bool = False
    document_top_k: int = 5
    webfetch: object = None
    websearch: object = None
    config: object = None
    interruption_predicate: object = None
    interruption_exceptions: tuple = ()

    def __post_init__(self):
        if self.allowed is not None:
            object.__setattr__(self, "allowed", frozenset(self.allowed))
        object.__setattr__(self, "config", MappingProxyType(dict(self.config or {})))
        object.__setattr__(self, "interruption_exceptions", tuple(self.interruption_exceptions))


def _validate(definition, args):
    if not isinstance(args, dict):
        raise ValueError("arguments must be an object")
    if "_invalid_json" in args:
        raise ValueError("invalid JSON arguments")
    if len(json.dumps(args)) > definition.max_arguments:
        raise _ResourceLimit("arguments too large")
    for key in definition.required:
        if key not in args:
            raise ValueError("missing required argument")
    for key, value in args.items():
        spec = definition.properties.get(key)
        if spec is None:
            if definition.schema()["function"]["parameters"].get("additionalProperties") is False:
                raise ValueError("unknown argument")
            continue
        types = spec["type"]
        types = [types] if isinstance(types, str) else types
        matches = {"string": lambda v: isinstance(v, str),
                   "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
                   "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
                   "boolean": lambda v: isinstance(v, bool),
                   "null": lambda v: v is None,
                   "object": lambda v: isinstance(v, dict),
                   "array": lambda v: isinstance(v, list)}
        if not any(matches[kind](value) for kind in types):
            raise ValueError("invalid type")
        if "enum" in spec and value not in spec["enum"]:
            raise ValueError("invalid value")
        if "maxLength" in spec and isinstance(value, str) and len(value) > spec["maxLength"]:
            raise ValueError("argument too long")
        if "minimum" in spec and value < spec["minimum"]:
            raise ValueError("argument below minimum")
        if "maximum" in spec and value > spec["maximum"]:
            raise ValueError("argument above maximum")


class ToolRegistry:
    def __init__(self, context, definitions=None):
        self.context = context
        self._definitions = {}
        for definition in _DEFINITIONS if definitions is None else definitions:
            self.register(definition)

    def register(self, definition):
        if not isinstance(definition, ToolDefinition):
            raise TypeError("expected ToolDefinition")
        if definition.name in self._definitions:
            raise ValueError("duplicate tool")
        self._definitions[definition.name] = definition

    def lookup(self, name):
        return self._definitions.get(name)

    def enumerate(self, group=None):
        return tuple(d for d in self._definitions.values() if group is None or d.group == group)

    def state(self, name):
        definition = self.lookup(name)
        return self._state(definition) if definition is not None else "unknown"

    def available_names(self, group=None):
        """Resolve enabled, available regular tools in definition order."""
        return tuple(d.name for d in self.enumerate(group)
                     if not d.discovery and self._state(d) == "ok")

    def interrupted(self, exc):
        return (isinstance(exc, self.context.interruption_exceptions)
                or (self.context.interruption_predicate is not None
                    and self.context.interruption_predicate(exc)))

    def _state(self, definition):
        if definition.discovery:
            return "ok"
        if self.context.allowed is not None:
            enabled = definition.name in self.context.allowed
        else:
            enabled = not definition.permission or self.context.config.get(definition.permission) is True
        if not enabled:
            return "disabled"
        if any(getattr(self.context, name, None) is None for name in definition.dependencies):
            return "unavailable"
        return "ok"

    def schemas(self, names):
        selected = frozenset(names)
        return [d.schema() for d in self._definitions.values() if d.name in selected]

    def catalog(self, names=None):
        selected = frozenset(names) if names is not None else frozenset(self.available_names())
        return [d.schema()["function"] for d in self._definitions.values()
                if d.name in selected and not d.discovery and self._state(d) == "ok"]

    @staticmethod
    def error(status, tool=None):
        return {"status": status, "tool": tool, "message": _MESSAGES[status]}

    def discover(self, args):
        query = args.get("query", "").casefold().strip()
        group = args.get("group", "")
        items = [d for d in self._definitions.values()
                 if not d.discovery and self._state(d) == "ok"
                 and (not group or d.group == group)
                 and (not query or query in (d.name + " " + d.description + " " + d.group).casefold())]
        page, page_size = args.get("page", 1), args.get("page_size", 20)
        result = []
        budget = args.get("schema_budget", DEFAULT_SCHEMA_BUDGET)
        omitted = 0
        for definition in items[(page - 1) * page_size:page * page_size]:
            entry = {"name": definition.name, "description": definition.description, "group": definition.group}
            if args.get("include_schemas", False):
                schema = definition.schema()
                cost = len(json.dumps(schema))
                if cost <= budget:
                    entry["schema"] = schema
                    budget -= cost
                else:
                    omitted += 1
            result.append(entry)
        return {"status": "ok", "tools": result, "page": page, "page_size": page_size,
                "total": len(items), "schemas_omitted": omitted}

    def details(self, name):
        definition = self.lookup(name)
        if definition is None or definition.discovery or self._state(definition) != "ok":
            return self.error("unknown")
        return {"status": "ok", "tool": {"name": definition.name, "description": definition.description,
                "group": definition.group, "guidance": definition.guidance, "schema": definition.schema()}}

    async def dispatch(self, name, args, session=None):
        definition = self._definitions.get(name) if isinstance(name, str) else None
        if definition is None:
            return json.dumps(self.error("unknown"))
        state = self._state(definition)
        if state != "ok":
            if name == "inspect_workflow" and state == "unavailable":
                return json.dumps({"schema_version": 1, "status": "unavailable"}, separators=(",", ":"))
            return json.dumps(self.error(state, definition.name))
        reporter = execution_events.current()
        started = (time.monotonic() if reporter and getattr(reporter, "console_logs", True) else None)
        outcome = "returned"
        try:
            try:
                _validate(definition, args)
            except _ResourceLimit:
                outcome = "resource_limit"
                if name != "inspect_workflow":
                    return json.dumps(self.error("resource_limit", definition.name))
                return json.dumps({"schema_version": 1, "status": "invalid_request"},
                                  separators=(",", ":"))
            except (ValueError, TypeError):
                outcome = "invalid_arguments"
                if name != "inspect_workflow":
                    return json.dumps(self.error("invalid_arguments", definition.name))
                return json.dumps({"schema_version": 1, "status": "invalid_request"},
                                  separators=(",", ":"))
            execution_events.stage("retrieving" if definition.name == "search_documents" else "tool",
                                   tool_name=definition.name)
            result = definition.handler(self, args, session)
            if inspect.isawaitable(result):
                result = await result
            if isinstance(result, dict) and result.get("status") in (
                    "ok", "resource_limit", "invalid_arguments", "execution_failure",
                    "unavailable", "disabled", "unknown"):
                outcome = result["status"]
            if not isinstance(result, str):
                result = json.dumps(result, separators=(",", ":") if definition.result_policy == "compact_json" else None)
            if len(result) > definition.max_result:
                outcome = "resource_limit"
                return json.dumps(self.error("resource_limit", definition.name))
            return result
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except Exception as exc:
            if self.interrupted(exc):
                outcome = "cancelled"
                raise
            outcome = "execution_failure"
            return json.dumps(self.error("execution_failure", definition.name))
        finally:
            if started is not None:
                execution_events.call("tool_completed", definition.name, outcome, time.monotonic() - started)

    async def dispatch_regular(self, name, args, session=None):
        definition = self.lookup(name) if isinstance(name, str) else None
        if definition is not None and definition.discovery:
            return json.dumps(self.error("invalid_arguments", "execute_tool"))
        return await self.dispatch(name, args, session)
