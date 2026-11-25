# Final registration corrections

These targeted corrections preserve the modular architecture, seven regular
tools, three discovery tools, node interfaces, frontend modules, migration,
routes, credentials, and user-data locations. No dependency, production
service, control, or socket was added. Existing uncommitted work remains unstaged.

## 1. Public invocation versus internal dispatch

**Correction:** `tools/registration.py` binds model calls to the schemas
advertised for that execution. `core/agent/engine.py` applies this gate to native,
JSON, and automatic fallback. Dynamic permits advertised available regular
tools; static permits regular tools subject to current checks; discovery permits
only its permanent meta-tools. Rejected calls return bounded `not_exposed`.

`tools/features/discovery.py` invokes the separate
`tools/registry.py::dispatch_regular` path. It rejects discovery recursion and
retains identity, permissions, dependencies, argument validation, resource
limits, and interruption propagation. Neither old discovery results nor old
successful invocations grant access.

**Regression coverage:** `test_public_surface_enforced_across_protocols_and_strategies`
in `tests/test_registration_scenarios.py` captures provider requests across all
nine strategy/protocol combinations, including forced fallback, regular calls,
meta-tool calls, recursion, and unregistered names. Existing stale-details,
revocation, validation, limits, and interruption tests remain active.
`tests/test_tool_registry.py`, `tests/test_agent.py`, and
`tests/test_registration_http.py` cover the dispatch boundary and preserved
legitimate calls. The installed HTTP fixture adds direct regular-call rejection
in discovery mode for native, JSON, and fallback.

**Evidence:** The full Python suite and 31 installed live HTTP queues pass.
The before/after snapshot matches all seven regular and three discovery schemas
and their ordered names exactly.

**Limitations:** Public exposure and current authorization are separate checks.
A known name in a static schema can legitimately return `disabled` or
`unavailable`; an unadvertised dynamic name instead returns `not_exposed`.

## 2. Permission changes and compaction checkpoints

**Correction:** `nodes/agent.py` uses independent representation and authorization
fingerprints from `tools/registration.py`. Representation covers base system
instructions, registration strategy, configured protocol, and schemas; it excludes
current grants. Permission-only static/discovery changes therefore retain
compatible checkpoints. Current policy remains execution-local, is appended only
when changed, and is restored by the existing `core/agent/policy.py` projection
when compaction removed its event. Saved transcripts are not rewritten.

Usage anchors are evaluated separately: authorization changes discard the old
anchor, workflow-aware/history sessions still do not reuse it, and ordinary reuse
requires the existing model/tools/message-prefix digest match. Checkpoint reuse
alone is not evidence of equal token accounting.

**Regression coverage:** `test_saved_session_checkpoint_survives_permission_and_dependency_changes`
uses `LLMAgent.execute(memory=True)`, isolated session files, actual HTTP provider
requests, and a checkpoint produced by the real compactor. Static and discovery
sessions exercise disabling/enabling web tools, RAG connection/disconnection,
local-network permission changes, repeated unchanged grants, stale authorized
calls, and active-policy restoration. Assertions verify unchanged checkpoint
contents, retained raw history, the summary in outbound requests, and no additional
summary requests after permission-only changes. Strategy, protocol, system, and
legacy-metadata invalidation are checked separately.

**Evidence:** This saved-session regression passes in the full suite. Additional
installed RAG queues verify connection, real retrieval, disconnection denial,
advertisement privacy, and stable system/schema prefixes.

**Necessary invalidation:** Changing strategy, configured protocol, base system
instructions, or schema catalog changes the representation fingerprint.
Dynamic permission changes may also change schemas/base guidance. Legacy sessions
with only the combined `agent_policy_signature` are invalidated once because
that metadata cannot establish representation compatibility independently.
Existing pre-version-2 workflow-history checkpoints remain incompatible because
their indices referred to a filtered rather than append-only transcript.

## 3. Historical workflow inspection through discovery

**Correction:** `core/workflow/context.py` recognizes direct native inspection,
completed direct JSON exchanges, and completed native/JSON `execute_tool`
exchanges targeting `inspect_workflow`. Discovery arguments must decode to an
object with the exact target and object-valued inner arguments. Other targets,
malformed arguments, and mismatched/incomplete discovery exchanges do not count.

JSON history reuses the execution loop's `parse_react`, including fenced and
embedded JSON and its first-accepted-object semantics. Final responses are not
classified as calls. Inspection recognition only selects historical guidance and
checkpoint safeguards; it never changes permissions or stored messages.

**Regression coverage:** History tests in `tests/test_registration_scenarios.py`
cover native/JSON direct and discovery forms, malformed and unrelated arguments,
missing/mismatched results, fenced/embedded JSON, and competing final/tool objects.
Captured multi-turn HTTP tests switch discovery to dynamic/static, disable
inspection, verify historical guidance, and preserve the prior transcript.
No synthetic workflow-summary message is introduced; enabled context management
continues to use its existing generic conversation summary.

**Evidence:** The fenced-history regression failed before the parser correction.
The repaired focused workflow/agent package passed 74 tests. Independent review
finding R-002 was rechecked and resolved; final review passed with no findings.

**Limitations:** Old transcripts lacking enough call/result information cannot
reconstruct a discovery target. Historical guidance is not current workflow data.

## 4. Registration responsibility boundaries

**Correction:** New `tools/registration.py` owns strategy validation, advertised
name selection, stable guidance, the public exposure gate, and registration
compatibility fingerprints. The registry retains deterministic schema construction
and authorized dispatch; the shared engine enforces the public boundary for
both protocols. The Agent node coordinates inputs, dependencies, memory, and
execution. Execution-policy events remain in `core/agent/policy.py`.

**Files and extension coverage:** The production changes are
`tools/registration.py`, `tools/registry.py`, `tools/features/discovery.py`,
`core/agent/engine.py`, `core/workflow/context.py`, and `nodes/agent.py`.
The explicit definition/export mechanism is unchanged. The
[architecture](architecture.md), [tool guide](development/adding-tools.md),
[registration guide](tool-registration.md), and
[memory guide](conversation-memory.md) describe the boundaries. The tool guide
demonstrates public dynamic/static/discovery invocation without engine edits.

**Evidence and limitations:** Schema snapshot comparison passes. This is a
small shared-function module, not a new hierarchy or another agent engine.

## Final verification

On Windows, using the installed ComfyUI 0.45.6 environment at commit
`45eb6e6f954a532760b2226873a8c1a131043abd`:

| Check | Observed result |
| --- | --- |
| Full Python suite | 355 run: 354 passed, one opt-in Credential Manager skip |
| Full frontend suite (six test files) | 34 passed |
| Installed executor | 28 scenarios, 36 provider requests passed |
| Installed live HTTP matrix | 31 queues, 61 captured provider requests passed |
| Real installed CPU RAG acceptance | 8 queues, 14 captured requests passed |
| Tool schema/name snapshot | All 7 regular + 3 discovery unchanged |
| Independent review | Pass; R-002 resolved |
| Documentation checks | 14 files: links, code syntax, schema equality, runnable tool and V3 node examples passed |

The real RAG check uses the already-installed small all-MiniLM-L6-v2 embedding
model on CPU. No download or LLM/diffusion/video generation weights are needed.
The observed test counts are from this checkout, not the uploaded review's
346-Python/35-frontend counts.

Nine captured permission-toggle comparisons retain the historical message prefix.
Static/discovery system and schema prefixes remain equal across the toggle;
dynamic schemas/system can change. This is **structural request-prefix
verification, not measured inference-provider KV caching**. No actual cache
performance improvement is claimed. Linux runtime and a new browser run were
not performed; frontend behavior was covered by the full unchanged regression
suite.

Commands:

```powershell
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe -m unittest discover -s tests
node --test tests/test_connected_text_ui.cjs tests/test_document_ui.cjs tests/test_extract_ui.cjs tests/test_vault_ui.cjs tests/test_workflow_ui.cjs tests/test_ui_registration.cjs
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/run_workflow_host.py --comfy-root C:\Users\ahmed\ComfyUI
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/check_workflow_http.py --base http://127.0.0.1:8190 --evidence C:/Users/ahmed/AppData/Local/Temp/opencode/llmclient-registration-corrections-http.json
```

Live queue, RAG, and structural comparison evidence is in the approved session
temporary directory as `llmclient-registration-corrections-http.json`,
`llmclient-rag-host-evidence.json`, and
`llmclient-registration-corrections-prefixes.json`. RAG and schema/documentation
validation use temporary acceptance scripts, not production endpoints or controls.
Both isolated acceptance-host instances started for these checks were stopped.
No staging, commit, push, reset, or discard operation was performed.
