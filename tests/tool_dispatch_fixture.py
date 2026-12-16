"""Fixture registry for synthetic tool callbacks in agent protocol tests."""
from core.agent import engine
from tools import ToolContext, ToolDefinition, ToolRegistry

async def call_tool(impls, name: str, args, session) -> str:
    return await fixture_registry(impls).dispatch(name, args, session)


def fixture_registry(impls):
    """Construct a real registry for synthetic test callbacks."""
    builtins = ToolRegistry(ToolContext())
    definitions = []
    for schema in engine.tool_schemas(impls):
        function = schema["function"]
        name = function["name"]
        implementation = impls[name]
        parameters = function.get("parameters") or {}
        builtin = builtins.lookup(name)

        def handler(registry, args, session, implementation=implementation):
            if implementation is None:
                raise RuntimeError("Tool implementation unavailable.")
            return implementation(args, session)

        definitions.append(ToolDefinition(
            name, function.get("description") or "Tool",
            parameters.get("properties") or {}, tuple(parameters.get("required") or ()),
            handler, additional_properties=parameters.get("additionalProperties"),
            result_policy=builtin.result_policy if builtin else "legacy"))
    return ToolRegistry(ToolContext(allowed=frozenset(impls)), definitions=definitions)



async def run_loop(*args, tool_impls=None, **kwargs):
    if tool_impls is not None:
        registry = fixture_registry(tool_impls)
        kwargs.setdefault("registered_tools", engine.tool_schemas(tool_impls))
        kwargs.setdefault("dispatcher", registry.dispatch)
    return await engine.run_loop(*args, **kwargs)
