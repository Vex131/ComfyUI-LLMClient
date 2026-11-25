# Tool registration modes

**LLM Agent Config → `tool_registration`** selects what tool schemas are sent
to the model. It is an advanced setting immediately before `tool_mode`; the
default is `dynamic`. Invalid values also resolve to `dynamic`. Chat does not
have a selector.

| Mode | Schemas sent |
| --- | --- |
| `dynamic` | Enabled and available regular tools only, in legacy catalog order. |
| `static` | The seven regular feature schemas, regardless of current availability. |
| `discovery` | Three fixed discovery schemas: `list_available_tools`, `get_tool_details`, `execute_tool`. |

### Fixed discovery schemas

These are the complete provider function schemas emitted in discovery mode;
they are generated directly from the three definitions in
`tools/features/discovery.py`:

```json
[
  {
    "type": "function",
    "function": {
      "name": "list_available_tools",
      "description": "List enabled and available tools.",
      "parameters": {
        "type": "object",
        "properties": {
          "query": {"type": "string", "maxLength": 200},
          "group": {"type": "string", "maxLength": 80},
          "page": {"type": "integer", "minimum": 1, "maximum": 1000000},
          "page_size": {"type": "integer", "minimum": 1, "maximum": 50},
          "include_schemas": {"type": "boolean"},
          "schema_budget": {"type": "integer", "minimum": 0, "maximum": 12000}
        },
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "get_tool_details",
      "description": "Get details of an enabled and available tool.",
      "parameters": {
        "type": "object",
        "properties": {"name": {"type": "string", "maxLength": 100}},
        "required": ["name"],
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "execute_tool",
      "description": "Execute an enabled and available tool.",
      "parameters": {
        "type": "object",
        "properties": {
          "name": {"type": "string", "maxLength": 100},
          "arguments": {"type": "object"}
        },
        "required": ["name", "arguments"],
        "additionalProperties": false
      }
    }
  }
]
```

Static schemas keep a stable shape when a tool is disabled or a dependency
(such as RAG) is absent. The dispatcher still rejects disabled or unavailable
tools; advertising a schema does not authorize execution. Discovery mode sends
only its three schemas and exposes only permitted, available regular tools
through discovery. It does not recursively expose discovery tools.

`list_available_tools` accepts optional `query` (200 characters), `group`
(80), `page` (default 1), `page_size` (default 20, maximum 50),
`include_schemas` (default false), and `schema_budget` (default 8000,
maximum 12000 characters). Results include total count and report omitted
schemas. `get_tool_details` accepts a tool `name` and returns its schema and
guidance only while available. `execute_tool` accepts `name` and an
`arguments` object and dispatches through the same permission, availability,
validation, and resource-limit checks as direct tool calls.

## Tradeoffs and errors

Dynamic mode minimizes schema tokens and directly advertises only callable
tools, but availability changes can change the schema/system prefix and require
providers to rebuild a prefix cache. Static mode spends tokens on seven stable
schemas, including disabled/unavailable tools; it avoids schema churn but
direct calls can return `disabled` or `unavailable`. Discovery sends only
three small schemas and lets the model query the live catalog, at the cost of
additional model rounds and possible discovery/execution failures. The agent
does not promise provider KV-cache reuse in any mode.

Public model calls must belong to the schemas advertised for the current
execution: dynamic permits only available regular tools, static permits regular
tools, and discovery permits only its three permanent meta-tools. Native, JSON,
and automatic fallback use the same gate. An out-of-surface call returns bounded
`not_exposed`, without echoing the supplied name. Previously advertised schemas
or successful historical calls do not expand the current public surface.

Availability errors are structured: `not_exposed`, `unknown`, `disabled`, `unavailable`,
`invalid_arguments`, `execution_failure`, and `resource_limit`. Discovery
details/list only expose available regular tools; attempting details for a
disabled/unavailable name returns the unknown response, and execution still
passes through central authorization. `execute_tool` uses the internal
`dispatch_regular` path, which rejects discovery-tool recursion and retains
identity, permission, availability, argument, resource-limit, and interruption
checks. Internal dispatch is not an alternative model-visible interface.
Tool handlers and returned data are
untrusted inputs, not grants.

For static/discovery registrations, application policy is represented by a
supported user-role event immediately before the current user turn:

```text
Application tool permission policy (supersedes earlier policies): {"allowed":["..."],"allow_local_web":false}. Only these regular tools are authorized for this execution. When registered, discovery tools may inspect the catalog and invoke only authorized regular tools.
```

The exact sorted JSON contents vary with current grants. A local
`_llmclient_tool_policy` metadata field is retained in the session but stripped
from provider-bound messages. An unchanged policy is not repeated. This is not
a guarantee of equivalent behavior across every provider template; native
providers can reject historical names absent from the current catalog, where
JSON mode or auto fallback may help.

Checkpoint representation compatibility excludes the current grant list.
Permission-only changes therefore retain structurally compatible static/discovery
checkpoints, while the current application policy is restored after compaction.
Usage anchors are evaluated separately and discarded on authorization changes;
an unchanged summary does not imply unchanged token accounting. See
[conversation memory](conversation-memory.md) and the
[corrections report](registration-corrections.md).

`tool_mode` is independent: `native`, `json`, and `auto` each work with all
three registration modes. `auto` can fall back from rejected native calls to
the JSON protocol within the existing iteration budget. No iteration budget
increase is implied.

Agent Config's optional `tool_registration` was appended to the execution
signature to preserve existing positional callers. Its layout advances to 3;
layouts 0, 1, and 2 remain recognized by name/position migration.
See [tool development](development/adding-tools.md) for the registration API.
