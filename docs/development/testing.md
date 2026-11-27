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

To syntax-check all frontend sources (including the ES-module entry point),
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

## Current Generate verification evidence and boundaries

Current acceptance used an installed ComfyUI host and isolated browser/test-user
contexts. Python regressions: **574 run, 573 passed, 1 skipped, 0 failed**.
Frontend CJS: **51 passed**; listed-path `compileall` passed. Independent review
passed with no findings after the R001 reasoning-selector correction.

The installed executor passed **26 scenarios / 33 mock requests**; preview host
checks and typed host checks passed. The installed HTTP fixture passed **31
scenarios / 61 requests**, followed by a capability matrix of **63 scenarios /
135 requests**, covering all nine Agent registration/protocol combinations,
three images, and JSON behavior. These are loopback-mock results, not evidence
that a real provider implements constrained decoding.

Browser acceptance verified connected multiline prompt/system/schema controls,
all three runtime STRING outputs captured at the provider boundary, and local
widget values retained. Native automatic draft refresh preserved the selected
session. Runtime output/prompt/schema sentinels and image payloads were absent
from workflow and draft persistence. Large generated JSON responses (262,183
bytes) were repeated with Agent/all-config/three-image execution: workflow
serialization stayed exactly 10,645 bytes, and automatic drafts exactly 12,342
bytes before/after each run. Preview rendering was capped at 65,536 bytes and
read-only. After reconnecting all three outputs, save returned HTTP 200; the
draft was 12,365 bytes, workflow 10,666 bytes, refresh preserved the same
session reference, all eight links, empty preview and local widget values.
No global serialization patch or browser-data clearing was used; contexts and
test-user directories were isolated.

Queued acceptance also verified CPU RAG with installed MiniLM-L6-v2 embeddings
retrieving synthetic Mira/lighthouse evidence and `reference.txt` source (two
mock generation requests), direct full-document mode (one request), and Agent
full-document mode (one request). Eight queued Generate turns made ten
generation requests including one summary; the persisted checkpoint end index
was 6 (exclusive transcript-message index).
Direct → agent → direct used the same storage ID, preserved raw history, and
projected historical native tool calls as text in direct mode without tools.

Legacy user-data inventory contained 34 session files; final SHA-256 comparison
matched exactly. A real LLM provider was
unavailable (cached localhost endpoints refused connections); no real-provider
constrained-decoding, full multienvironment, or cross-machine certification is
claimed. Historical 2026-11-26 results below are retained only as historical
context, not current node or test counts.

## Historical verification (2026-11-26; superseded)

The earlier snapshot reported 561 Python tests (560 passed, one opt-in skip),
54 frontend checks, and browser acceptance of the then-current separate Chat and
Agent UI. Those retired-node observations do not describe the current Generate
interface or current verification totals. The historical CPU RAG initialization
failure and remaining checks at that time are likewise not current blockers.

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
