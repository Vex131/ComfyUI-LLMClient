# Architecture

The extension is organized around a small ComfyUI entry point, explicit node
and tool catalogs, and a shared agent engine. This is a description of the
current implementation, not a promise that every provider implements identical
tool semantics.

## Runtime layout

Current relevant source tree (omitting unrelated UI, tests, and resources):

```text
__init__.py
config.py
routes.py
api/
  routes.py
core/
  agent/
    engine.py
    policy.py
  context.py
  memory.py
  security/
    credstore.py
  stats.py
  workflow/
    context.py
    frontend.py
    profiles.py
    workflow.py
nodes/
  agent.py
  agent_config.py
  chat.py
  config.py
  context.py
  extract.py
  free_models.py
  provider.py
  rag.py
  registry.py
  unload.py
providers/
  client.py
  profiles.py
services/
  assets.py
  documents.py
  extract.py
  platform.py
  webfetch.py
  websearch.py
tools/
  registration.py
  registry.py
  features/
    __init__.py
    asset_details.py
    definition.py
    discovery.py
    documents.py
    list_assets.py
    search_assets.py
    web_fetch.py
    web_search.py
    workflow.py
web/
  llmclient.js
  modules/
    agent-layout.mjs
    connected.mjs
    documents.mjs
    migration.mjs
    misc.mjs
    model-layout.mjs
    provider-vault.mjs
    reasoning.mjs
    sessions.mjs
resources/
tests/
docs/
examples/
```

`__init__.py` provides the lightweight ComfyUI entry point and routes.
`nodes/registry.py` explicitly registers 11 node classes; node implementations
remain simple files, and `nodes/agent.py` shares the generic loop with
`core/agent/engine.py`. `api/routes.py` owns the nine API endpoints; root
routes are an alias. `tools/registry.py` owns `ToolContext`, central dispatch,
catalog, availability, argument validation, and resource limits.
`tools/features/definition.py` defines immutable typed definitions, and
`tools/features/__init__.py` explicitly lists regular features in legacy order:
`inspect_workflow`, `search_documents`, `search_local_models`,
`list_local_models`, `get_model_details`, `web_fetch`, `web_search`.

`core/context.py`, `core/memory.py`, `core/stats.py`, and
`core/security/credstore.py` are Python modules (not directories).
`services/` owns assets, documents, extraction, web fetch/search, and platform
integration. Provider transport and profiles live in `providers/client.py`
and `providers/profiles.py`.

The main dependency direction is nodes → shared core loop and registries →
feature handlers → service interfaces; feature handlers depend on the central
registry contract rather than the Agent node. Provider transport is separate
from tool feature definitions. `tools/registration.py` owns strategy validation,
advertised-name selection, stable guidance, the public invocation boundary, and
registration compatibility fingerprints. The Agent node coordinates dependencies
and requests deterministic schemas from the registry; the shared engine applies
the public boundary to native, JSON, and fallback calls. Authorized discovery
execution uses the registry's regular-tool-only internal path. Catalog, validation,
and permission checks stay in `tools/registry.py`; there are no
empty per-strategy or per-feature wrapper packages. `web/llmclient.js` is the
frontend module loader for the nine modules under `web/modules/`.

Compatibility imports for relocated provider and asset modules resolve to the
same module objects; do not create parallel copies, which would split module
state, caches, or mocks. Credentials, sessions, index, and resource paths
remain compatible. The workflow-profile manifest is now located by walking
two parent directories while resources remain at the extension root.

No dependencies were added. No demo tool or node is registered in production.
See [adding tools](development/adding-tools.md) and
[adding nodes](development/adding-nodes.md) for extension points.
