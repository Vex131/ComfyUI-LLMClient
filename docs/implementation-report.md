# Unified Generate implementation and acceptance

## A. Outcome

`LLMGenerate` replaces the public Chat and Agent execution nodes. Direct generation
and configured agent execution share preparation and retain separate orchestration.
Implementation and mock-provider/installed-host acceptance passed. Real generation
provider acceptance remains unavailable.

## B. Public catalog

Exactly twelve public IDs remain: `LLMProvider`, `LLMModelConfig`,
`LLMContextManagement`, `LLMGenerate`, `LLMAgentConfig`, `LLMLoadDocuments`,
`LLMRagConfig`, `LLMPatternExtract`, `LLMTypedPatternExtract`, `LLMUnload`,
`LLMFreeComfyModels`, `LLMTextPreview`.

Generate returns four STRING outputs, in order: `output`, `reasoning`, `session`,
`stats`. The provider connection is named `model`.

## C. Configuration ownership

Generate owns connectable multiline system/prompt/schema text, JSON controls,
seed, memory and sessions. Model Config owns sampling, output budget, reasoning,
timeout and vision. Context Management owns capacity, compaction and automatic
workflow context. Agent Config owns registration, protocol, tools, permissions,
iterations and optional RAG.

## D. Execution and output validation

No Agent Config means direct provider generation without a tool registry, agent
loop or agent guidance. Connected Agent Config enables the existing engine and
registration/protocol behavior, including empty enabled-tool configurations.
Strict JSON/schema validation, exact numeric checks, native finalization and
bounded repair behavior are preserved. Text mode ignores inactive JSON settings,
including checkpoint-signature compatibility.

## E. Memory and transition

Generate uses a stable `generate` namespace across direct/agent switches. Raw
history survives; native historical tool exchanges are adapted non-destructively
for direct requests and never confer current permissions. Derived incompatible
checkpoints/anchors are invalidated, not the conversation.

Old Chat/Agent workflows require manual node replacement. Legacy session files
remain archived, not automatically imported or merged. All **34 actual legacy
session files** matched their initial SHA-256 inventory exactly after acceptance.
Versioned configuration migration retains moved or ambiguous values as metadata
for manual reconfiguration rather than guessing positional meanings.

## F. Source changes

- `nodes/generate.py`, `core/generation/{preparation,direct,agent}.py`: unified
  adapter, shared preparation and separate executors.
- `nodes/{registry,config,context,agent_config,provider,rag}.py`, `__init__.py`,
  `core/{memory,context}.py`: registration, configuration, sessions and accounting.
- Removed `nodes/chat.py` and `nodes/agent.py`; test-only legacy adapters retain
  existing behavior coverage without exposing retired production nodes.
- `web/modules/` and `web/llmclient.js`: layouts, connection visibility, migration,
  reasoning suggestions and workflow/session ownership.
- Coupled Python/CJS tests, installed-host fixtures and runtime browser helper.
- README, guides and thirteen JSON examples, with `examples/README.md` recipe index.

## G. Regression evidence

| Gate | Result |
| --- | --- |
| Baseline Python | 564 run; 1 skipped; no failures |
| Baseline frontend | 58 passed |
| Final Python discovery | **574 run; 1 skipped; no failures** |
| Final frontend | **51 passed** |
| Python compile checks | Passed |
| Installed executor | 26 scenarios; 33 mock requests |
| Installed Text Preview fixture | Passed, including expected synthetic failure path |
| Installed typed extraction | Passed fixed slots, exact conversion and rejection/blocking |
| Example parsing/link ordinals/output ordering | 13 JSON files passed |

Frontend counts changed with consolidation; they are not a claim that every
former UI test retained its old name or node-specific layout.

Commands used from the repository root included:

```text
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe -m unittest discover -s tests -q
node --test tests/*.cjs
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe -m compileall -q core nodes providers services tools tests api __init__.py config.py routes.py
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/run_workflow_host.py --comfy-root C:\Users\ahmed\ComfyUI
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/run_preview_host.py C:\Users\ahmed\ComfyUI
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/run_typed_host.py C:\Users\ahmed\ComfyUI
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/check_workflow_http.py --base http://127.0.0.1:8190
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/check_capabilities_http.py --base http://127.0.0.1:8190
git diff --check
```

HTTP checks require the explicitly authorized isolated fixture server. Additional
documents/RAG, persisted-compaction and final static/link checks used observational
scripts under `C:\Users\ahmed\AppData\Local\Temp\opencode`; browser actions used
`tests/fixtures/generate_browser.js`. These temporary scripts are not a new
project build pipeline.

## H. Installed-host and mock-provider evidence

ComfyUI **0.45.6**, frontend **1.58.5**, using the installed ComfyUI virtual
environment and isolated temporary user directories:

- HTTP workflow matrix: **31 queues / 61 generation requests**.
- Capability matrix: **63 scenarios / 135 requests**, including all nine
  registration/protocol combinations, JSON and three-image inputs.
- Direct documents and configured-agent full documents: one request each.
- RAG: two generation requests with actual installed **MiniLM-L6-v2 CPU
  embeddings**; retrieved synthetic evidence and `reference.txt` source verified.
- Real persisted compaction: eight queued turns, ten generation requests including
  one summary, checkpoint end index six; direct/agent/direct switching preserved
  the same session and complete raw history.

All generation providers above were transient loopback mocks. RAG embeddings were
real local inference, not real LLM generation. HTTP scripts share capture state
and were run sequentially after an initial parallel capture-interference failure.

## I. Browser and draft evidence

Actual installed-browser checks passed twelve-node registration, canonical
configuration layouts, conditional controls, connected text hide/restore,
inactive schema-link retention, save/reopen, workflow-copy owner isolation and
automatic draft refresh.

All three connected runtime text values reached provider requests while local
widget strings remained configuration-only. A direct/agent/direct memory run
used the same session with one/two/one requests and no active tools on return to
direct mode.

Two repeated configured-agent executions with all configs and three images each
returned **262,183-byte** JSON output. The read-only preview rendered 65,536 bytes.
Workflow size remained **10,645 bytes** and its actual native automatic draft
remained **12,342 bytes** before and after each execution. Runtime prompt, schema,
answer sentinels and encoded image payloads were absent from persisted state.

Reconnecting all three text inputs, saving (HTTP 200) and refreshing restored all
eight input links, local strings and the same session reference; the runtime
preview was empty. An earlier 26-byte size change was only the session menu label
changing from `New Session` to a timestamp in two serialized fields.

The acceptance helper was corrected to balance native canvas change events before
the final automatic-draft measurements; no global serializer patch was used.

## J. Review and documentation

Independent production review passed after restoring Model Config provider-aware
reasoning suggestions. Shared providers use the common advertised suggestions;
the free-form string stays authoritative and suggestions are not persisted.
The inactive-JSON checkpoint-signature repair also passed independent review.
Documentation review found stale workflow-context ownership and a removed anchor;
both were repaired and independently rechecked. Final review passed with no
remaining findings. The local documentation check passed 81 links/anchors,
frontend syntax passed for twelve files, and whitespace checks passed (Git
reported only line-ending warnings).

## K. Limitations

No real local generation provider was reachable on cached ports 8080, 8085, 18100
or 55291. Real-provider generation, constrained-decoding behavior, usage/counting
equivalence, latency and caching performance are **not certified** by these mocks.
The final reasoning-selector delta has focused/full CJS and review evidence, not
an installed-browser selector interaction. Separate browser processes and other
operating systems were not certified.

## L. Safety and workspace

No commits, staging, pushes, resets, dependency installation, diffusion-model
loads, destructive session migration or third-party edits were performed.
Changes remain uncommitted. Acceptance used isolated browser contexts and test
user directories; legacy user conversations were verified by hashes, not exposed.
Both explicitly started isolated acceptance servers were stopped after checks;
unrelated processes and user browser data remain untouched.
