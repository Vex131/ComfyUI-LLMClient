"""Bounded discovery of enabled and available regular features."""

from .definition import Definition


def _list(registry, args, session):
    return registry.discover(args)


def _details(registry, args, session):
    return registry.details(args["name"])


async def _execute(registry, args, session):
    return await registry.dispatch_regular(args["name"], args["arguments"], session)


DEFINITIONS = (
    Definition("list_available_tools", "List enabled and available tools.",
               {"query": {"type": "string", "maxLength": 200},
                "group": {"type": "string", "maxLength": 80},
                "page": {"type": "integer", "minimum": 1, "maximum": 1000000},
                "page_size": {"type": "integer", "minimum": 1, "maximum": 50},
                "include_schemas": {"type": "boolean"},
                "schema_budget": {"type": "integer", "minimum": 0, "maximum": 12000}},
               handler=_list, discovery=True, group="discovery", additional_properties=False),
    Definition("get_tool_details", "Get details of an enabled and available tool.",
               {"name": {"type": "string", "maxLength": 100}}, ("name",),
               _details, True, group="discovery", additional_properties=False),
    Definition("execute_tool", "Execute an enabled and available tool.",
               {"name": {"type": "string", "maxLength": 100},
                "arguments": {"type": "object"}}, ("name", "arguments"),
               _execute, True, group="discovery", additional_properties=False),
)
