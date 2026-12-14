# Testing and verification

Use offline regression fixtures by default. The ordinary suite should not
contact a live generation provider, download models, restart ComfyUI, unload
models or mutate user workflows. Credential-vault integration is explicitly
opt-in.

## Local developer checks

Phase 1 video configuration/preparation is qualified independently of provider
inference. Use the installed ComfyUI interpreter (which supplies PyAV and torch):

```text
host-python -m unittest tests.test_video_config tests.test_video_sampling tests.test_video_preparation -v
host-python tests/qualify_video_host_config.py
host-python tests/qualify_video_regressions.py
```

`host-python` denotes that interpreter, not a command installed by the extension.
Permanent results belong under
`docs/development/video-support/evidence/phase-01/`. Offline schema validation is
separate from installed-host browser acceptance. New backend nodes require the
user-confirmed restart gate; never stop or restart ComfyUI automatically.
Generate has no VIDEO socket in Phase 1, and none of these checks needs real LLM
inference.

Phase 2 integration checks (same host interpreter):

```text
host-python -m unittest tests.test_video_generation tests.test_video_review_export -v
host-python tests/qualify_video_generation.py
host-python tests/qualify_video_generation_regressions.py
```

The actual-media runner uses real supported host VIDEO objects and the bounded
preparation service, but captures requests with a local synthetic HTTP responder.
It does not establish model understanding. Results are stored under
`docs/development/video-support/evidence/phase-02/`. After independent review,
request restart confirmation through the question tool before installed-host
and live-provider acceptance. Never restart the host or inference server.

After browser/live evidence is complete:

```text
host-python tests/verify_video_generation_evidence.py --refresh
host-python tests/verify_video_generation_evidence.py
host-python tests/export_video_review.py
```

Use the narrow exporter, not the ordinary source ZIP exporter. It includes the
three original Phase 1 screenshots and only explicitly manifested Phase 2
browser PNGs; other media remains excluded. It verifies actual ZIP entries
against source/evidence manifests and writes a detached archive-hash receipt.
Do not refresh the historical Phase 1 manifests to match Phase 2 source changes.

Phase 3 sampled-video session qualification:

```text
host-python -m unittest tests.test_video_sessions tests.test_video_session_continuity -v
host-python tests/qualify_video_sessions.py
host-python tests/benchmark_video_sessions.py
host-python tests/qualify_video_session_regressions.py
```

The session runner uses isolated memory directories and local HTTP responses.
The benchmark uses genuine encoded PNGs in constructed canonical histories,
not inference. `tests/qualify_video_session_live.py` is an **opt-in live** runner
for the configured Strata model and installed host; it uses owned synthetic
assets/random session identities and removes only its own files. It must not
run against a busy host or be used to claim that an old process loaded new code.
Backend corrections require passing tests, independent review and explicit
question-tool restart confirmation before affected installed-host acceptance.

Final Phase 3 packaging, after all acceptance evidence is complete:

```text
host-python tests/verify_video_session_evidence.py --refresh
host-python tests/verify_video_session_evidence.py
host-python tests/export_video_review.py --phase phase-03
```

Upload `phase-03-review.zip` with its detached verification receipt, not the
ordinary media-excluding export. Historical evidence manifests remain preserved;
only the current phase's source hashes are enforced against current files.

Monitoring isolation adds `tests/test_monitoring_options.py`,
`tests/test_monitoring_benchmarks.py` and
`tests/test_monitoring_live_benchmark.py`. Run the complete suites after the
focused tests. The controlled replay command is:

```text
python tests/benchmark_monitoring_replay.py --chunks 12000 --repeats 9 --artifact artifacts/debug-config-monitoring-replay.json
```

This is identical-stream reporting overhead with virtual timing and a real local
WebSocket, not LLM inference throughput. It records formatting/file I/O,
serialization/dispatch, bounded event/log counts and separate traced-memory
trials. Browser processing must be measured in installed Chrome separately.
Live benchmark runs require the restart gate and explicit resource/headroom
approval; never infer a causal monitoring slowdown from different output digests.

Debug Config coverage is in `tests/test_debug_config.py`, including validation,
disabled collection, request payload invariance, execution-local logging, bounded
profiling, retry-boundary tracing and redaction. The replay compares seven
configurations: minimal, live-only, routine logging with live OFF/ON, DEBUG,
profiling and all diagnostics. It is not a replacement for active Direct/Agent
Chrome checks after a user-confirmed restart. Legacy widget/socket migration
fixtures and explicit canvas state/cache-validation tests are in
`tests/test_generate_ui.cjs` and `tests/test_execution_status_ui.cjs`.

Interval and retry regressions additionally live in `tests/test_retry_diagnostics.py`,
`tests/test_execution_events.py` and `tests/test_ui_registration.cjs`. The last
test exercises production feature dispatch, not just isolated migration hooks.
Controlled interval comparison:

```text
python -m tests.benchmark_monitoring_replay --interval-matrix --chunks 12000 --repeats 9 --artifact artifacts/monitoring-interval-matrix.json
```

It records actual display calculation/estimator counts, constructed forced versus
periodic snapshots, coalesced delivery and deferred timer activity. Its 0.25-second
setting is the current gated implementation at the former cadence, not an old-source
CPU baseline. The live runner's opt-in `--interval-comparison` reduces its settings
to OFF/0.25s/1s; all existing safety/restart gates still apply.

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
python -c "import pathlib,subprocess; files=[pathlib.Path('web/llmclient.js'),*pathlib.Path('web').rglob('*.mjs')]; [subprocess.run(['node','--input-type=module','--check'],input=p.read_text(encoding='utf-8'),text=True,check=True) for p in files]; print(f'{len(files)} frontend files: syntax OK')"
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

### Session inheritance

Portable regressions include `tests/test_session_examples.py` and the session
inheritance/transport cases in `tests/test_generate.py`; frontend session lifecycle
coverage is in `tests/test_generate_ui.cjs`. Run the complete suites above after
integration, not only transport helpers.

Correction coverage adds `tests/test_session_promotion.py` for empty/nonempty
promotion, receiving-request compatibility and API-only fallback identity, plus
`tests/test_continuation.py` for bounded authenticated live metadata, structural
compatibility, best-effort fallback, lifecycle invalidation and truthful accounting.
`tests/test_context_boundary.py` also runs a real fixture compactor through
empty-target promotion without redundant summary generation. Deterministic
fixtures do not demonstrate physical provider KV reuse.

After full regression and independent review, obtain the user's explicit ComfyUI
restart confirmation. Verify the loaded `LLMGenerate` schema excludes
`cache_policy`, fetch current frontend assets and check actual browser behavior.
An old process serving new files from disk is not proof of loaded backend changes.
Do not restart the user's server automatically.

The opt-in real-provider comparison runs only after that gate:

```text
python tests/qualify_session_continuity.py --host http://127.0.0.1:8189 --provider PROVIDER_URL --model MODEL_ID
```

It compares native successive requests with a memory-off connected pair, using
provider-reported cached input rather than TTFT alone. Approximate target sizes
default to 4K and 16K; actual reported counts determine the eligible-prefix reuse
ratio. It refuses a busy ComfyUI queue and never unloads or clears provider
caches. Credentials use the existing resolver, not command-line keys. Results
are written to `artifacts/session-continuity-live.json`; missing metrics remain
unverified. It is not a controlled 2% throughput-overhead certification.

Logging performance has separate opt-in checks:

```text
python tests/benchmark_inference_logging.py
python tests/benchmark_inference_logging_live.py --provider PROVIDER_URL --model MODEL_ID --tokens 4096 --blocks 6
```

The first is a synthetic reporter microbenchmark. The second compares the
pre-logging headless client path against INFO and DEBUG in a separate process,
with balanced ordering and native schema-constrained output. It performs real
inference; it never changes host/server logging, unloads models or clears caches.
It requires identical output hashes, equal measured output counts, actual DEBUG
progress and measured throughput within the stated bound before marking its
bounded measurements passed. Uncontrolled server scheduling and console-handler
differences remain limitations. An inconclusive result is not certification.

Use the existing isolated HTTP host for native executor/API acceptance:

```text
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/run_workflow_http.py --comfy-root C:\Users\ahmed\ComfyUI --port 8199
python tests/check_session_http.py --base http://127.0.0.1:8199
python tests/benchmark_session_transport.py
```

The opt-in check covers native STRING registration, the four memory combinations,
longer mixed chains, per-node direct/agent modes, fixed-seed repeated execution
and 1/5/10/20 text/multimodal persistent/temporary checkpoints. Its primary flow
uses typed extraction and `SessionFixtureImage`, a test-only node producing actual
deterministic tensor pixels dependent on both prompts, followed by image review
and correction. It loads no diffusion weights and contacts only the loopback
fixture provider. It is not real-provider or visual-quality certification.

`/acceptance/sessions` exists only in that fixture and inspects its fresh temporary
user directory. Never add it to production routes. The check writes
`artifacts/session-host.json`. Queue timing includes the mock provider and host;
`artifacts/session-transport-performance.json` separately profiles synthetic
pack/unpack wall time, CPU and traced allocations, not provider prompt processing.
Run browser checks with Playwright MCP/Chrome against this isolated instance and
stop only the fixture process you started.

The resource continuation case opt-ins to `/acceptance/resource-fixture` and
exercises the real **LLM Unload** and **Free ComfyUI Models** nodes between
generations. The loopback lifecycle provider records generation → unload →
generation; ComfyUI runs CPU-only without resident weights. This proves session
independence from resource-node execution, not real GPU reclamation.

Latest session-inheritance qualification (2026-12-12): **648 Python tests run,
647 passed, one opt-in skip; 91 frontend tests passed**. Python compile checks,
16 frontend source syntax checks and whitespace checks passed. Installed session
acceptance completed **102 queues / 248 synthetic generation requests**, including
three expected rejection queues. See `session-inheritance-report.md` for exact
scope, browser observations, measurements, review and unverified environments.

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

## Live execution-status qualification

At the earlier execution-status qualification: **604 Python tests run, 603 passed, one opt-in skip**;
**77 frontend tests passed**. Python `compileall` and all **16 frontend source
syntax checks** passed. The original installed-host fixture was missing existing
required `reasoning_effort` and `image_labels` fields; only those fixture defaults
were corrected, not node contracts or assertions.

The installed executor passed **26 scenarios / 33 mock generation requests**.
Installed HTTP workflow acceptance passed **31 queues / 61 requests**; the
image/JSON/protocol capability matrix passed **63 scenarios**, retaining all nine
agent registration/protocol combinations. Run those request-capture fixtures
sequentially: they share a synthetic provider request list.

The opt-in live-status fixture adds deliberately paced reasoning, response,
native tool calls, final usage, missing usage, repair, failure and cancellation:

```text
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/run_workflow_http.py --comfy-root C:\Users\ahmed\ComfyUI --port 8198 --execution-status
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/check_execution_status_http.py --base http://127.0.0.1:8198
```

The dedicated check passed **seven principal scenarios**, cache reuse,
headless execution, two actual WebSocket clients with queued identical node IDs,
and six memory turns containing real compaction requests. It verifies live
custom-event receipt before the matching model request finishes and checks all
four final output contracts.

`tests/fixtures/execution_status_browser.js` is served only by this isolated
fixture at `/acceptance/execution-status-browser.js`. Load it through browser
DevTools or Playwright MCP in an **isolated browser context**, then use
`statusAcceptance.create()` and `.matrix(1)`, `.matrix(4)`, `.matrix(5)`,
`.matrix(10)` for cumulative checkpoints of 1, 5, 10 and 20 executions. The
matrix mixes direct, agent, repair, failure and cancellation, using the actual
host serializers and automatic draft mechanism without clearing browser
storage. It asserts no runtime identifiers/metrics in workflow, API prompt or
draft and no execution-induced dirty notifications.

Measured workflow/API/draft sizes were **4,341 / 714 / 5,122 bytes** throughout;
node size stayed **460 × 474**, with **zero** dirty notifications. Refresh
restored the same draft ID and size and an idle “Ready” footer. A pre-feature
460 × 422 node established the new footer once at load (460 × 474), then retained
exact serialization and zero execution dirty notifications. Additional browser
checks covered light/dark themes, duplication, resizing, multiple Generate
nodes, node removal, workflow tabs reusing IDs, and two isolated browser clients.

The transport benchmark uses existing `chat_stream`, not a second consumer:

```text
python tests/benchmark_execution_status.py --duration 5 --repeats 3
```

Thirty synthetic loopback trials covered 20/80/150/250 simulated tokens/s,
10,000/100,000 chunks, slow delivery and disconnection. Normal metric frequency
peaked at **3.79 Hz**. Detailed CPU, payload, memory and variability measurements
are in `artifacts/execution-status-performance.json`; these are not proof of a
real-inference 2% target.

For an explicitly authorized real endpoint, existing host credential resolution
is used; keys are never printed:

```text
python tests/check_real_execution_status.py --provider PROVIDER_V1_URL --model MODEL_ID
python tests/benchmark_execution_status.py --provider PROVIDER_V1_URL --model MODEL_ID --repeats 4 --artifact artifacts/execution-status-real-performance.json
```

Strata at the user-specified endpoint passed five real queue scenarios: direct,
reasoning, agent/tool, direct documents and CPU RAG using an already installed
MiniLM embedding model. It supplied final-only usage in the observed streams, so live
characters and unavailable live speed were the correct presentation. The real
eight-request transport benchmark compared provider-reported timing with local
statistics; variability was too large to certify a sub-2% inference regression
bound. No new provider adapter, credential change or model download was needed.

The independent reviewer passed after four findings were resolved. See
`docs/development/execution-status-report.md` for the structured report and
evidence/limitations. Runtime artifacts are intentionally ignored by Git.

## Prior Generate verification evidence (before live status)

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
