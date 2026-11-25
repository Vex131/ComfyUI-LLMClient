# Adding an agent tool

Production tools are immutable `ToolDefinition` values in the explicit
`tools/features` catalog. `ToolRegistry` handles schema exposure, availability,
validation, dispatch, and resource limits. Do not add per-tool engine branches
or a strategy wrapper.

## Define a feature

Create `tools/features/echo.py`:

```python
from .definition import ToolDefinition


def _handle(registry, args, session):
    return {"text": args["text"]}


DEFINITION = ToolDefinition(
    name="echo_text",
    description="Return the supplied text.",
    properties={"text": {"type": "string", "maxLength": 2000}},
    required=("text",),
    handler=_handle,
    group="assets",
    permission="assets_tool",
    guidance="Use for a short text echo.",
)
```

Add the explicit import and definition to `tools/features/__init__.py`, keeping
the seven existing regular definitions in legacy order and computing the
regular/discovery name tuples after the expanded catalog:

```python
from .workflow import DEFINITION as _workflow
from .search_assets import DEFINITION as _search_assets
from .list_assets import DEFINITION as _list_assets
from .asset_details import DEFINITION as _asset_details
from .documents import DEFINITION as _documents
from .web_fetch import DEFINITION as _web_fetch
from .web_search import DEFINITION as _web_search
from .echo import DEFINITION as _echo
from .discovery import DEFINITIONS as _discovery

DEFINITIONS = (
    _workflow, _documents, _search_assets, _list_assets, _asset_details,
    _web_fetch, _web_search, _echo,
) + _discovery
regular_names = tuple(d.name for d in DEFINITIONS if not d.discovery)
discovery_names = tuple(d.name for d in DEFINITIONS if d.discovery)
```

Current Boolean permission keys include `assets_tool`, `web_tool`, and
`workflow_tool`. `search_documents` has no permission Boolean; it declares
`dependencies=("index",)`. Use an existing permission key only when the
feature's grant belongs to it. Do not invent an assets/document permission
toggle. Declare required services as `ToolContext` field names. Handlers receive
`(registry, args, session)` and should use execution-local context rather than
capture mutable globals.

Catalog registration automatically participates in dynamic, static, and
discovery modes. Static includes a schema while disabled/unavailable, but
dispatch still enforces access. Discovery lists permitted, available regular
tools only. `ToolRegistry.register()` also supports focused local tests.

## Verify registration paths locally

With the example definition imported as `DEFINITION` and the expanded feature
catalog in place, this runnable snippet checks dynamic availability, static
schema enumeration, discovery details, and execution. The handler is
synchronous; registry dispatch is async. Bind a model-facing dispatcher to the
advertised schemas using `tools.registration`; do not expose the unrestricted
registry dispatcher directly:

```python
import asyncio
import json

from tools.features import DEFINITIONS, discovery_names, regular_names
from tools.registry import ToolContext, ToolRegistry
from tools.registration import exposed_dispatch, names

registry = ToolRegistry(
    ToolContext(allowed={"echo_text"}),
    definitions=DEFINITIONS,
)

assert registry.available_names() == ("echo_text",)
assert len(registry.schemas(regular_names)) == 8  # seven existing + echo
assert tuple(d.name for d in registry.enumerate() if d.discovery) == discovery_names

dynamic = exposed_dispatch(registry.dispatch, registry.schemas(names("dynamic", registry)))
static = exposed_dispatch(registry.dispatch, registry.schemas(names("static", registry)))
discovery = exposed_dispatch(registry.dispatch, registry.schemas(names("discovery", registry)))
for public in (dynamic, static):
    assert json.loads(asyncio.run(public("echo_text", {"text": "hello"}))) == {"text": "hello"}
    assert json.loads(asyncio.run(public("execute_tool", {
        "name": "echo_text", "arguments": {"text": "hello"},
    })))["status"] == "not_exposed"
assert json.loads(asyncio.run(discovery("echo_text", {"text": "hello"})))["status"] == "not_exposed"

details = asyncio.run(discovery(
    "get_tool_details", {"name": "echo_text"}
))
assert json.loads(details)["tool"]["name"] == "echo_text"

result = asyncio.run(discovery(
    "execute_tool",
    {"name": "echo_text", "arguments": {"text": "hello"}},
))
assert json.loads(result) == {"text": "hello"}
```

No agent engine, node, or dispatch-strategy edits are required.
The shared engine applies this public gate automatically. Discovery handlers
use `dispatch_regular` internally; that method rejects recursive discovery and
retains all regular-tool authorization, validation, availability, and limits.
Registration planning does not grant execution permissions.

## Validation and limits

Definitions support required fields, JSON types, `enum`, `maxLength`,
`minimum`, `maximum`, and `additional_properties`. Invalid arguments return
structured `invalid_arguments`; oversized arguments/results return
`resource_limit` rather than silently truncating. Default argument/result caps
are 24,000 characters, and a definition cannot exceed that. `inspect_workflow`
retains its compact `schema_version`/`invalid_request` or `unavailable`
contract.

Test schema shape, permission-disabled and dependency-missing states,
valid/invalid arguments, handler failures, and oversized results. Preserve
advertised schemas while unavailable, and keep discovery execution routed
through the central dispatcher.
