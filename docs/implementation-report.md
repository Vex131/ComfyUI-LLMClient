# Modular architecture implementation report

This records the original modularization acceptance. The subsequent targeted
registration corrections and current verification are documented in the
[final corrections report](registration-corrections.md).

## A. Outcome

The agent/tool architecture now uses an explicit tool-definition catalog and a
shared registry/dispatcher, with dynamic, static, and discovery schema
registration modes. Existing node IDs, routes, credentials, session behavior,
resource paths, and legacy tool ordering are retained. No demo tool or node is
registered in production, and no dependency was added.
Independent review passed with no unresolved findings. R-001 and the later
long-session projection-budget fix were independently rechecked and accepted
after the final 346-test aggregate.

## B. Architecture and compatibility

See [architecture](architecture.md) for the current package map. The stable
catalog order is `inspect_workflow`, `search_documents`,
`search_local_models`, `list_local_models`, `get_model_details`, `web_fetch`,
`web_search`. Node and API route registries remain explicit. Relocated
provider/assets compatibility paths refer to the same module objects, avoiding
split mocks or caches. Workflow-profile resources remain at the extension root.

## C. Tool extension

`ToolDefinition` is immutable and typed; `tools/registry.py` owns validation,
availability, dispatch, and response limits. New tools are declared under
`tools/features/` and explicitly exported before the computed regular and
discovery name tuples. See the complete developer example in
[adding tools](development/adding-tools.md).

## D. Node extension

Nodes remain simple modules and are registered through
`nodes/registry.py` (11 production classes). See
[adding nodes](development/adding-nodes.md). Existing node IDs and unrelated
node definitions are not changed by the extension procedure. Preserve public
schema IDs as actually declared: for example, the public IDs are
`LLMLoadDocuments` and `LLMFreeComfyModels` (their Python class names are not
the public IDs).

## E. Registration and protocol

`dynamic` sends only currently enabled/available regular schemas in catalog
order. `static` sends all seven regular schemas independent of availability.
`discovery` sends exactly three fixed schemas:
`list_available_tools`, `get_tool_details`, and `execute_tool`. Discovery
results expose only permitted, dependency-available regular tools. `native`,
`json`, and `auto` calling modes work with each registration mode; auto
fallback uses the existing iteration budget. See
[registration modes](tool-registration.md).

The schemas describe actual function contracts. The inspection schema accepts
optional `section`, `scope`, `node_id`, and `include_profiles`; the document
search schema accepts its query; asset search/list/detail and web fetch/search
retain their feature schemas; the three discovery schemas are defined by
`tools/features/discovery.py`. No mode fabricates a native provider tools
array for JSON protocol requests.

Direct source comparison against the prior implementation confirmed exact
equality for all seven legacy provider schemas.

## F. Security and authorization

Application-authored tool policy is represented as a supported user-role
content event, with local `_llmclient_tool_policy` metadata persisted in the
session and stripped from outbound provider messages. A changed policy is
appended before the next user turn; an identical policy is not repeated.
Execution-local frozen grants are authoritative: model declarations and
untrusted summaries cannot grant tools. Compaction can reinsert the active
policy into the request projection without changing the original session.
JSON protocol instructions are request-only, merged into one effective system
message rather than duplicated.

## G. Captures, caching, and budgets

Captured comparison: 54 mock-provider outbound requests across all three
protocol modes. The retained history prefix was equal in all nine compared
cells. The entire system/schema prefix was unchanged only for static and
discovery; dynamic changes when available schemas change. Schema counts,
schema fingerprints (first 16 hex characters only), and policy-event counts
for the enabled→disabled `inspect_workflow_tool` toggle were:

| Registration | Schemas | System/schema prefix equal | Policy events | Schema hash |
| --- | ---: | --- | --- | --- |
| Dynamic | 3→2 | No | 0→0 | `98f868c9c448749c`→`8a6e35671742ea1d` |
| Static | 7→7 | Yes | 1→2 | `dc257178fd1441b3` |
| Discovery | 3→3 | Yes | 1→2 | `90abfe36bacd21a9` |

Hashes are truncated (first 16 hex characters) SHA-256 values over canonical
compact sorted JSON. Native requests and auto's first request carry the actual
catalog tool arrays; JSON requests and auto fallback carry the matching schema
text in JSON-protocol guidance, not a native tools array. The catalog/schema
fingerprints are the same across protocol modes. Native and JSON cells made
two requests per turn; auto made three
(rejected native request, then two JSON requests). All stayed within the
existing max-iteration budget. Equal serialized prefixes do not establish
provider token identity or actual KV-cache reuse.

Output-token reservation, schemas, policy text, context, summaries, and
discovery model rounds all consume context/token budget. Cache invalidation is
appropriate when strategy, protocol, system prompt, provider/model, catalog,
compaction, automatic context, or template changes. ComfyUI node-output cache
is distinct from provider prefix/KV caching.

## H. Conversation memory

Stored native tool names/calls/results remain intact. For JSON protocol and
automatic native fallback, historical native exchanges are projected into
request-only application-marked text; the stored transcript is not rewritten.
Compaction uses that projection and reserves overhead only against the active
checkpoint view, not archived native call/result history. This avoids charging
overhead for long archived transcripts excluded from the projection.
Registration checkpoint signatures now include system, strategy, configured
tool mode, and schemas, independently of the current authorization signature.
Permission-only static/discovery changes preserve compatible checkpoints;
usage anchors remain separately authorization- and prefix-sensitive. Original
session history remains the source of truth. See
[conversation memory](conversation-memory.md).

## I. Compatibility and migration

`tool_registration` is optional, defaults to `dynamic`, and invalid values
resolve to `dynamic`. It was appended to the execution arguments to preserve
positional callers. Agent Config layout 3 migrates layouts 0, 1, and 2 while
preserving named/positional fixtures, RAG connections, notices, and false
values. Chat remains unchanged and has no selector. Routes remain the existing
nine endpoints. Provider profile/client and assets compatibility aliases
preserve module identity.

Native providers may reject historical tool names not present in the current
catalog; JSON or auto fallback can be needed. Universal provider/template
compatibility is not guaranteed.

## J. Verification and baseline blockers

Fresh final root evidence after the acceptance-fixture update and long-session
budget regression:

- ComfyUI Python 3.13: 346 run, 345 passed, 1 opt-in Windows Credential
  Manager skip. Node CJS suite: 34 passed.
- Installed-executor host integration: 28 scenarios / 36 requests passed.
- Isolated HTTP matrix: 28 queues / 54 completed mock-provider requests,
  including native/JSON/auto cells with memory and permission changes.
- Actual RAG host acceptance: 8 queues / 14 requests passed using
  `LLMRagConfig` CPU and the existing all-MiniLM-L6-v2 embedding model
  (91 MB), plus `LLMLoadDocuments`. In static and discovery modes, tests
  covered missing-query unavailability, advertising without sending document
  contents/source/model paths, a real semantic passage retrieval, and
  disconnect becoming unavailable despite historical turns. Schemas and
  system prefix stayed stable. The embedding model was loaded on CPU and
  released by the existing service; no download occurred.
- Combined live HTTP evidence: 36 successful queues / 68 outbound requests.
- The installed fixture's `object_info` verified all 11 public node IDs,
  including `LLMLoadDocuments` and `LLMFreeComfyModels`.
- Nine API route smoke checks returned expected 200/400 statuses without
  credential mutations.
- Browser verification covered entry and nine module loads, three strategy
  save/reopen, and legacy/canonical fixture round-trips. Isolated missing
  user CSS/templates/userdata produced 404s; these were not module failures.
- Documentation validation passed: local links across 13 Markdown files,
  five Python blocks, three JSON example blocks, exact discovery-schema
  comparison, all three tool-registration examples, and the node example's
  schema and execution using the installed V3 API.

The long-session regression initially failed with `ValueError` when overhead
was charged for 1,000 archived native pairs. The fix confines projection
overhead to the active checkpoint view. The focused regression then passed
(21 focused tests), followed by the 346-test aggregate.

Baseline ComfyUI Python 3.13 run: 311 tests, 310 passed, one guarded
Credential Manager skip. Baseline system Python 3.12: 295 tests attempted,
one pre-existing import error because NumPy was missing and one environment
skip; it is not this installed ComfyUI virtual environment. Baseline JS was
26 tests.
The final zero-schema auto-fallback closing edge was inspected in source rather
than directly reproduced; the restrictive-provider regression unit test passed
and the full suite covers the iteration budget.

Commands used:

```powershell
& 'C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe' -m unittest discover -s tests
node --test tests/test_connected_text_ui.cjs tests/test_document_ui.cjs tests/test_extract_ui.cjs tests/test_vault_ui.cjs tests/test_workflow_ui.cjs tests/test_ui_registration.cjs
& 'C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe' tests/run_workflow_host.py --comfy-root 'C:\Users\ahmed\ComfyUI'
& 'C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe' tests/run_workflow_http.py --comfy-root 'C:\Users\ahmed\ComfyUI' --port 8190
& 'C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe' tests/check_workflow_http.py --base http://127.0.0.1:8190 --evidence 'C:\Users\ahmed\AppData\Local\Temp\opencode\llmclient-final-http-evidence.json'
& 'C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe' 'C:\Users\ahmed\AppData\Local\Temp\opencode\llmclient_rag_host_acceptance.py'
```

RAG acceptance captures: `C:\Users\ahmed\AppData\Local\Temp\opencode\llmclient-rag-host-evidence.json`.

The live HTTP command is for an isolated loopback fixture, not production.
ComfyUI 0.45.6 on Windows was tested; no Linux runtime matrix was available.
No real provider/model was listening at the configured or usual local ports,
so actual provider tokenization, KV performance, and template compatibility
were not measured. No LLM, diffusion, or video weights were loaded. The small
91 MB embedding model above was loaded on CPU; no download was performed.

## K. Files and dependencies

Documentation added: `docs/architecture.md`, `docs/tool-registration.md`,
`docs/implementation-report.md`, `docs/development/adding-tools.md`, and
`docs/development/adding-nodes.md`; updated README and the tools, nodes,
security, conversation-memory, and workflow-context guides.

Production tree additions include `api/routes.py`; `core/agent/{engine,policy}.py`,
`core/context.py`, `core/memory.py`, `core/stats.py`,
`core/security/credstore.py`, and `core/workflow/{workflow,frontend,profiles,context}.py`;
`services/{assets,documents,extract,platform,webfetch,websearch}.py`;
`tools/registry.py` and `tools/features/{definition,discovery,workflow,documents,search_assets,list_assets,asset_details,web_fetch,web_search}.py`;
`nodes/registry.py`; and nine `web/modules/*.mjs` files. The former
`providers/*.py` implementations were relocated into core/services/provider
modules with compatibility paths retained. Modified integration points include
root `__init__.py`/`routes.py`, `nodes/{agent,agent_config,assets}.py`,
provider compatibility modules, and `web/llmclient.js`.

Verification/fixture changes include `tests/check_workflow_http.py`,
`tests/run_workflow_http.py`, `tests/test_agent.py`, `tests/test_assets.py`,
`tests/test_provider_names.py`, `tests/test_settings_migration.py`,
`tests/test_timeouts.py`, five UI CJS suites, and new registration/policy/
architecture/fixture tests. No feature implementation was deleted; moved
implementations remain available through compatibility aliases. No dependency
was added and no Git mutation was performed. No demo tool/node is registered
in production.

## L. Limitations

Provider-specific tool handling and templates vary. The synthetic mock
captures establish request-structure comparisons, not real-provider cache
performance. Windows host evidence does not establish Linux runtime behavior;
no Linux execution matrix was available.
Resource-limit and validation errors are structured rather than silently
truncating oversized tool results; invalid inspection requests retain their
existing compact status contract.
