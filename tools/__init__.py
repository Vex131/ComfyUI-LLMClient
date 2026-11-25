"""Execution-local agent tool registry.

The host constructs a ToolContext with explicitly enabled names and services,
then uses ToolRegistry.schemas(names) and awaits dispatch(name, args, session).
Services are supplied by the host; this package never discovers host authority.
"""

from .registry import ToolContext, ToolRegistry, regular_names, discovery_names
from .features.definition import ToolDefinition

__all__ = ["ToolContext", "ToolDefinition", "ToolRegistry", "regular_names", "discovery_names"]
