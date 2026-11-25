from dataclasses import dataclass
from types import MappingProxyType
import re
import json


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _thaw(value):
    if isinstance(value, MappingProxyType):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw(v) for v in value]
    return value


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    properties: dict
    required: tuple = ()
    handler: object = None
    discovery: bool = False
    group: str = "other"
    permission: str = ""
    dependencies: tuple = ()
    guidance: str = ""
    additional_properties: object = None
    display_name: str = ""
    max_arguments: int = 24000
    max_result: int = 24000
    result_policy: str = "legacy"

    def __post_init__(self):
        if (not isinstance(self.name, str) or len(self.name) > 100
                or not re.fullmatch(r"[a-z][a-z0-9_]*", self.name)):
            raise ValueError("invalid tool name")
        if not isinstance(self.description, str) or not self.description or not callable(self.handler):
            raise ValueError("tool requires description and callable handler")
        if not isinstance(self.group, str) or not self.group or not isinstance(self.properties, dict):
            raise ValueError("invalid tool group or properties")
        if not isinstance(self.permission, str) or not isinstance(self.guidance, str):
            raise ValueError("invalid tool metadata")
        if not isinstance(self.display_name, str) or len(self.display_name) > 200:
            raise ValueError("invalid display name")
        if not self.display_name:
            object.__setattr__(self, "display_name", self.name)
        if self.result_policy not in ("legacy", "compact_json"):
            raise ValueError("invalid result policy")
        for limit in (self.max_arguments, self.max_result):
            if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 24000:
                raise ValueError("invalid tool resource limit")
        if self.additional_properties is not None and not isinstance(self.additional_properties, bool):
            raise ValueError("invalid additional_properties")
        if any(not isinstance(name, str) or not name for name in self.dependencies):
            raise ValueError("invalid dependency")
        if any(key not in self.properties for key in self.required):
            raise ValueError("required property missing from schema")
        if any(not isinstance(spec, dict) or "type" not in spec for spec in self.properties.values()):
            raise ValueError("invalid property schema")
        valid_types = {"string", "integer", "number", "boolean", "null", "object", "array"}
        for key, spec in self.properties.items():
            types = spec["type"]
            types = (types,) if isinstance(types, str) else types
            if not isinstance(key, str) or not isinstance(types, (tuple, list)) or not types:
                raise ValueError("invalid property schema")
            if any(not isinstance(kind, str) or kind not in valid_types for kind in types):
                raise ValueError("unsupported property type")
        try:
            properties = json.loads(json.dumps(self.properties, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("property schema must be JSON") from exc
        object.__setattr__(self, "properties", _freeze(properties))
        object.__setattr__(self, "required", tuple(self.required))
        object.__setattr__(self, "dependencies", tuple(self.dependencies))

    def schema(self):
        parameters = {"type": "object", "properties": _thaw(self.properties)}
        if self.required:
            parameters["required"] = list(self.required)
        if self.additional_properties is not None:
            parameters["additionalProperties"] = self.additional_properties
        elif self.name == "inspect_workflow":
            parameters["additionalProperties"] = False
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": parameters}}


Definition = ToolDefinition
