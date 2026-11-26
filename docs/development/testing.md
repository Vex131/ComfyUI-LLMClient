# Testing and verification

Use offline regression fixtures by default. The ordinary suite should not
contact a live generation provider, download models, restart ComfyUI, unload
models or mutate user workflows. Credential-vault integration is explicitly
opt-in.

## Local developer checks

Run from the repository root with the Python environment used for development:

```text
python -m unittest discover -s tests -q
node --test tests/*.cjs
python -m compileall -q core nodes providers services tools tests api __init__.py config.py routes.py
```

The first command runs Python unit/regression tests, including architecture,
context, authorization, persistence and document fixtures. The Node command
runs frontend behavior tests. `compileall` checks Python syntax over the listed
source/test paths; it is not a type checker. For a focused test, use unittest's
module path, for example:

```text
python -m unittest tests.test_architecture -q
python -m unittest tests.test_context_corrections -q
python -m unittest tests.test_rag -q
```

The Windows Credential Manager test is opt-in via
`COMFYUI_LLMCLIENT_RUN_CREDMAN`; ordinary runs skip it unless explicitly enabled.
Do not set that flag casually on a host with real credentials: it exercises the
platform credential store. No secrets should be printed or committed.

To syntax-check all eleven frontend sources (including the ES-module entry point),
feed each file to Node in module mode. Run from the repository root:

```text
python -c "import pathlib,subprocess; files=[pathlib.Path('web/llmclient.js'),*pathlib.Path('web/modules').glob('*.mjs')]; [subprocess.run(['node','--input-type=module','--check'],input=p.read_text(encoding='utf-8'),text=True,check=True) for p in files]; print(f'{len(files)} frontend files: syntax OK')"
```

Frontend behavior still requires the Node suite; syntax checks alone do not
validate registration, serialization or workflow compatibility. To check patch
whitespace without changing the index, run both commands:

```text
git diff --check
git diff --cached --check
```

## Focused coverage by contract

| Change area | Relevant offline coverage |
| --- | --- |
| Module identity, API paths, public node registration/order | `tests/test_architecture.py` |
| Measured usage anchors, estimate provenance, cache/reasoning breakdowns, attachments and compaction | `tests/test_context.py`, `tests/test_context_corrections.py` |
| Native count endpoint discovery, bounded count/cache/fallback, final authoritative validation, runtime capacity, payload compatibility and mixed input/cache accounting | `tests/test_native_count.py`, `tests/test_context_boundary.py`, `tests/test_stats.py` |
| Active Agent call/result recovery, permission policy, cancellation and no repeated side effects | `tests/test_agent.py`, `tests/test_agent_policy.py`, `tests/test_timeouts.py` |
| Sessions/checkpoints and migration | `tests/test_memory.py`, `tests/test_settings_migration.py` |
| Extraction caps, links, PDF page attribution, malformed/encrypted/unsupported files, index freshness and CPU executor | `tests/test_rag.py`, `tests/test_document_cpu_executor.py`, `tests/test_file_integration.py` |
| Credential-store selection and masked handling | `tests/test_credstore.py` |
| Workflow/API/node serialized compatibility | `tests/test_file_host_compat.py`, `tests/test_workflow_frontend.py`, `tests/test_file_examples.py` |
| Restricted JSON Schema parsing, local validation and native format selection | `tests/test_structured_output.py`, installed HTTP feature fixture |
| Image batch validation, encoding and multimodal request behavior | `tests/test_images.py`, `tests/test_image_integration.py` |

Use fixtures/mocks for provider usage and genuine overflow response contracts.
They prove classification/recovery behavior, not a live provider's precise
capacity. A provider endpoint returning success does not certify multimodal
tokenization or absence of silent context shifting.

## Opt-in installed-host fixtures

### Text Preview acceptance

The Text Preview-specific opt-in checks use an isolated disposable ComfyUI
installation and synthetic text only. They do not contact a generation provider.
The host executor check runs the node against stock STRING-producing nodes and
checks the terminal output and exact passthrough:

```text
python tests/run_preview_host.py PATH_TO_DISPOSABLE_COMFYUI [METRICS_FILE]
```

For isolated loopback HTTP/browser acceptance, start the fixture:

```text
python tests/run_preview_http.py --comfy-root PATH_TO_DISPOSABLE_COMFYUI --port 8197
```

`tests/fixtures/text_preview_browser.js` is a DevTools helper for an isolated
browser session; its `.create` and `.matrix` actions create the node and run
the preview-size matrix. The autosave procedure exercises the host's actual
draft callback: create a workflow, wait at least the 512 ms draft debounce,
move the node, clear it, then compare the saved draft and workflow graph. Keep
the host bound to loopback and use isolated user/cache directories and browser
profiles. Stop the fixture explicitly when finished.

These are opt-in environmental acceptance checks, not ordinary docs checks.
They do not certify third-party browser storage behavior or a cross-machine
deployment.

These fixtures are separate from the portable offline unit suite. Use a
disposable ComfyUI installation/worktree with no active user workload and only
synthetic prompts and data. Neither fixture contacts a real generation provider
or loads diffusion weights; they use an ephemeral loopback mock provider. Do not
point a normal ComfyUI instance, user profile, credentials store, provider or
active queue at these scripts. A test instance can expose unauthenticated
ComfyUI routes: bind only to loopback, isolate its user/cache directories, and
stop it explicitly when authorized. They are opt-in acceptance tools, not
commands to run as part of ordinary docs verification.

The actual executor fixture uses the ComfyUI Python environment and checks host
node schema/execution compatibility without browser or HTTP queue:

```text
python tests/run_workflow_host.py --comfy-root PATH_TO_DISPOSABLE_COMFYUI
```

The HTTP fixture runs an isolated host/provider at `127.0.0.1` with a temporary
user directory; start it in one terminal:

```text
python tests/run_workflow_http.py --comfy-root PATH_TO_DISPOSABLE_COMFYUI --port 8190
```

Then run its affected browser/queue acceptance in another terminal:

```text
python tests/check_workflow_http.py --base http://127.0.0.1:8190
```

It covers queued executions, serialized workflow metadata, registration and
tool modes, policy revocation, and workflow snapshots. It does not exercise a
real LLM, diffusion generation, cross-machine upload or genuine provider
overflow. Preserve evidence only when it contains synthetic/sanitized values.

## Outstanding installed-host acceptance

The 2026-11-26 host had loaded the current Python, including compact statistics:
ComfyUI 0.45.6 started after the latest production edit and loaded this working
tree through its installed custom-node junction. Installed direct Chat/Agent
extraction passed with a synthetic unreadable page 77, readable page 78, nested
sources and mixed unreadable/unsupported files. Explicit unreadable selections,
unusable directories and invalid RAG failed without provider disclosure.

**Environmental block:** CPU embedding initialization failed in Transformers'
progress output, through Colorama/ComfyUI-Manager to ComfyUI's logger flush
(`OSError: [Errno 22] Invalid argument`). The host subsequently retained a
pending test workflow without a running workflow. HTTP responsiveness alone
does not establish executor health. No automatic restart or launcher change
was performed; recover the host's output/execution environment with owner
authorization before resuming queued acceptance.

Remaining installed-host checks, using only disposable sessions and synthetic
fixtures:

1. **Context integration:** runtime capacity with automatic/smaller/oversized/
   unknown targets; discovered capacity activating compaction; equivalent final
   counts plus explicit output reservations; advisory buffer; excessive estimates
   with management disconnected/disabled/enabled; transformed-request recounting.
2. **Recovery and accounting:** bounded fixture overflow with protected current
   files/images and active Agent exchanges, no repeated completed tool effects,
   unchanged-request avoidance and failed-turn rollback; partial/mixed usage,
   cache compatibility and anchor invalidation across actual queued executions.
3. **CPU RAG lifecycle:** successful tolerant-PDF retrieval and source freshness,
   then repeated separate workflow executions with warmup/intermediate/tail
   RSS, private-memory, thread/handle and latency samples. Establish boundedness,
   worker reuse and cache/model lifecycle; failed initialization is not a memory
   curve. Isolated executor concurrency/cancellation tests are not host evidence.

Still separate: **cross-machine upload** requires a genuinely separate
controlled computer; a second local browser context is insufficient.
**Genuine real-provider overflow** requires a safe, authorized provider test;
fixtures prove error classification/recovery only. **Native allocation
attribution** is unresolved: dead Python model references do not prove bounded
native memory. Successful response does not prove unknown backend retention or
absence of silent context shifting.

## Current verification evidence and boundaries

The final installed-Python gate ran `python -m unittest discover -s tests -q`:
**561 tests run, 560 passed, 1 opt-in skip**, after the provider error-classifier
restriction repair. The latest focused structured-output run passed **56 tests**.
Frontend checks passed **54 tests**; listed-path `compileall` and staged/unstaged
`git diff --check` passed (Windows line-ending warnings only). The independent
review findings R001–R005 are resolved.

The isolated mock-provider HTTP fixture passed **63 scenarios / 135 generation
requests** after the major structured-output repairs. It covered Chat's three
enforcement choices for schema-free and schema-bearing requests, including a
connected schema and legacy extractor; Agent's nine registration/protocol
combinations across schema-free, schema-bearing native/local, and text requests;
and three protected images on every request. The HTTP run predates only the
latest unsupported-error classifier tightening, so it is not evidence for that
specific fallback classification.

The latest classifier restriction was covered by the 56 focused structured
tests and the final full Python gate above. The actual workflow-host executor
run passed **28 scenarios / 36 requests** on the current task state.
`tests/run_typed_host.py` also passed actual V3 executor checks for fixed typed
slots, integral conversion, blocked unused outputs, and error cases.

Rendered browser acceptance passed in an isolated desktop session
(`1600×1000`, port 8193). Chat and Agent exposed only `text`/`json`, showed
the three JSON controls conditionally, and resized correctly; Agent control
ordering, conditional web controls, and the tooltip were also checked. A
`STRING` schema input was connected on both nodes. After saving
`BrowserAcceptanceStructuredConfig`, switching to a blank workflow, and
reopening the saved workflow, both configurations and schema connections
remained present. An edited Agent system prompt was saved as a browser
`localStorage` draft and restored with its config/schema connections after page
reload. Eight repeated serializations were each 6,064 bytes, and the saved
workflow API returned HTTP 200. This acceptance covered configuration
serialization and draft restoration only: no prompt was executed and no
provider was contacted. Screenshots: `config-controls-wide.png` and
`config-controls-reopened.png` (acceptance artifacts).

A subsequent rendered-browser check executed the same Chat/Agent graph twice
against the loopback fixture, with three images and connected schemas. Both
executions succeeded and each made four generation requests. Serialization
remained unchanged within each execution: 13,968 bytes for the first and 13,972
for the second. The only cross-execution changes were intentional prompt spaces;
ten further serializations stayed at 13,972 bytes. Generated output and
diagnostics remained runtime data, not serialized widget values.

These fixture results establish request and local-validation behavior, not
provider constrained-decoding implementation. No real provider was contacted
for the current acceptance. Historical real-provider observations below are
retained as historical evidence only and were not rerun for this gate.

Historical real-provider exercise: Strata **0.1.58**, model
`qwen3.8-flash-next-iq3_s-lowram`, reported **204000**
serving tokens. Seventeen native-count/generation pairs matched inclusive
prompt usage exactly: text/languages/code/JSON/system, tools/history, reasoning,
files, JSON invocation, synthetic workflow context and summary/post-compaction
requests. Images and combined file/image requests retained fallback. Initial
native counts took approximately 1-34 ms; identical cached counts were below
0.1 ms. Separate unchanged-source real-provider execution verified a two-step
Agent, cumulative cache/input totals, explicit-reservation rejection without
generation, and protected compaction from 880 to 202 input tokens. Those
executions ran outside the stalled ComfyUI queue and do **not** certify queued
node integration or CPU worker boundedness. Other optional provider runtimes
were unavailable/unverified, not proven unsupported.

Native-memory evidence is an isolated 64-cycle controlled comparison, not a
portable regression command or proof of native allocator attribution. Harnesses
and sanitized curves remain outside the repository in the managed evidence
bundle `ComfyUI-LLMClient-docs-20261126-020258/native-memory-evidence/`.
The bundle contains `cpu_compare_scoped.py`, `cpu_curve_scoped.py`,
`cpu_curve_summary.py`, `continuation/cpu-curve-per.json`, and
`continuation/cpu-curve-reuse.json` (no nested `llmchk` directory).
`docs/development/architecture.md` summarizes comparable measurements and
cautions. Reproduction depends on the existing host installation and local
model; do not invent a generic command or rerun against a live host as part of
ordinary tests.
