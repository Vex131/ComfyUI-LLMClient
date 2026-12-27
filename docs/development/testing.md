# Testing and verification

Use offline regression fixtures by default. The ordinary suite should not
contact a live generation provider, download models, restart ComfyUI, unload
models or mutate user workflows. Credential-vault integration is explicitly
opt-in.

## Local developer checks

Run from the repository root with the Python environment used for development
(on an installed host this is the ComfyUI virtual environment interpreter;
below it is `python`):

```text
python -m unittest discover -s tests -q
node --test tests/*.cjs
python -m compileall -q core nodes providers services tools tests api __init__.py config.py
```

On a workstation with configured retrieval operator policies, use
`python tools/run_tests.py` for the Python command above. It runs the same
unittest discovery in a child process with disposable empty retrieval settings
and a disabled external-provider configuration, then removes that temporary
directory. Production settings are neither read through these overrides nor
modified. Focused arguments work too, for example
`python tools/run_tests.py tests.test_retrieval_native -q`.
This is offline fixture coverage, not live model or workflow qualification.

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

### Shared retrieval provider

Use disposable SQLite databases and fake model backends for ordinary checks:

The bounded opt-in `tools/qualify_reranking.py` requires `--authorize-live` and
the full expected MiniLM identity/revision arguments. Anonymous mode sends no
token. Token-mode operators may supply `COMFYUI_LLMCLIENT_QUALIFICATION_TOKEN`
privately in the process environment; never put it in command arguments or
evidence. The runner refuses missing Qwen content/compatibility identities and
reports PARTIAL even when all HTTP trials complete: idle cleanup, cancellation
and assessment of the observations remain separate live gates.

`tests.test_reranking_resources` checks model weak references at the instant
CUDA cache cleanup runs, covering on-demand eviction and cancellation both
immediately after loading and after use. It also checks admission recovery,
preservation of unrelated resident entries, and absence of process-wide cuBLAS
workspace clearing. These are mocked lifecycle checks, not hardware memory
measurements. A zero-residency result does not guarantee zero CUDA allocator
bytes; library workspaces and external caller/traceback references can outlive a
lease. Do not clear shared workspaces merely to force a zero-allocator result.

```text
python -m unittest tests.test_retrieval_runtime tests.test_retrieval_storage tests.test_retrieval_native tests.test_retrieval_api tests.test_rag tests.test_document_cpu_executor -v
python -m unittest tests.test_retrieval_corrective tests.test_retrieval_api_upgrade tests.test_retrieval_runtime_upgrade tests.test_retrieval_multimodal -v
python -m unittest tests.test_retrieval_native_media -v
python -W error::ResourceWarning -m unittest tests.test_retrieval_focused_media -v
python tests/benchmark_retrieval.py
python tests/benchmark_retrieval_runtime.py --output artifacts/retrieval-runtime-benchmark.json
python tests/evaluate_retrieval.py --synthetic --output artifacts/retrieval-pipeline-evaluation.json
```

Runtime fixtures cover finite/nonzero complete embeddings, raw versus query
prefixes, profile identity, batching, residency, admission and active release.
Storage fixtures exercise persisted restart reuse, interrupted checkpoints,
stolen leases, stale commits, unchanged vector reuse, quotas, corrupted vectors,
transaction rollback, exact phrases, provenance and context budgets. API fixtures
exercise authentication, permissions, owner-scoped collections/jobs, request
bounds and indexed response contracts without loading weights. Native fixtures
check the ephemeral privacy default and explicit persistent source updates.

Unified retrieval configuration and optional evidence verification have focused
offline coverage:

```text
<COMFYUI_VENV_PYTHON> -m unittest tests.test_retrieval_settings_discovery tests.test_retrieval_execution_config tests.test_unified_native_config tests.test_unified_retrieval_api tests.test_retrieval_verification tests.test_verification_admission tests.test_retrieval_final_selection tests.test_native_help tests.test_tooltips -v
```

Settings tests cover automatic versus explicit file selection, per-port
instance binding, execution defaults/profiles, model restrictions and
fail-closed invalid choices. Verification tests use mocked provider responses
to check bounded inputs, exact quoted substrings, classification/selection,
strict meaningful-quote enforcement, cancellation, provider failures and
distinct malformed/ungrounded outcomes. Admission tests cover normalized
endpoint sharing, queue bounds and quarantine. Search-finalization tests cover
primary-only shortlist selection, post-verification byte/token budgets,
neighbor context labeling and revision fences. These checks make no live
provider call and do not establish classification accuracy. A verification
success is not a truth guarantee; a failed, malformed or ungrounded response
cannot be interpreted as a rejected candidate.
`tests.test_retrieval_independence` exercises real native search/storage with
synthetic embeddings and reranking, verifier-free repeated hybrid search, strict
failure isolation and external-ID exclusion from native verifier prompts.
`tests/fixtures/verification_reliability.json` freezes twelve primary and four
held-out synthetic cases plus two equivalent-content repeats for an authorized
provider run. Mocked labels test mapping/grounding transport only, not semantic
quality. Do not tune against held-out results or count malformed output as a
correct negative. Record first-attempt and final validity separately, recovery
attempts/categories, exact quotes, mapping, latency and resource cleanup.
The existing opt-in runner supports this frozen set with
`python tools/qualify_evidence_verification.py --provider http://127.0.0.1:8189
--profile APPROVED_PROFILE --fixture reliability --authorize-live
--resources-confirmed --output docs/run-artifacts/REVIEW_RUN/provider-qualification.json`.
Do not execute this command without a fresh approved window and reconciled
quarantine. The reliability set is capped at 18 requests by default, 36
generations including recovery and 900 seconds; response reads share the
remaining total deadline. It stops on uncertain or unrecognized remote/resource
state, never retries transport, and refuses to overwrite evidence. The twelve
primary cases precede two ID/order repeats and four held-out cases. The runner
always reports PARTIAL scope: ordinary retrieval, physical GPU route, resource
cleanup and any affected installed workflow require separate observations.
Live provider qualification remains **PARTIAL**: schema and exact quotation
validity do not establish entailment, unsupported-claim rejection or invariant
classification. Keep bounded current measurements distinct from historical
hardware/model observations.

The benchmark uses deterministic synthetic vectors at 1,000, 10,000 and 50,000
passages with multiple collections. It records build/search/restart/incremental
times, storage bytes and Python traced peak allocations. Traced allocations are
**not peak process RSS**, and synthetic vector timings are not embedding-model
throughput or semantic-quality evidence.

The runtime benchmark uses fake model backends and a synthetic 4 MiB
installation under an explicitly pinned immutable-revision policy. It checks
tokenizer-only counting and that validated query-cache hits do not reload a
model. Its timings are orchestration diagnostics, not real-model latency.
Native media regressions use real disposable PNG/WAV sources and SQLite with
fake inference, including persistent reopen, transactional replacement at
quota, source removal, and annotation/transcript ownership. No such fixture
qualifies CLIP/SigLIP/CLAP/Whisper quality or actual provider attachment acceptance.
OCR/caption runtime configuration, comprehensive long-media coverage and temporal
video encoders remain explicitly PARTIAL.

Consolidated correctness, cache, persistence and dispatch coverage:

```text
python -m unittest tests.test_retrieval_completion tests.test_retrieval_media_completion tests.test_retrieval_tiered_storage tests.test_retrieval_dispatch tests.test_retrieval_audio_preparation tests.test_retrieval_scenes -q
python -W error::ResourceWarning -m unittest tests.test_retrieval_tiered_storage tests.test_retrieval_focused_media -q
python tests/benchmark_incremental_storage.py --chunks 50000 --output artifacts/incremental-storage.json
python tests/benchmark_incremental_storage.py --lexical-snapshot --chunks 5000 --output artifacts/lexical-snapshot.json
```

Schema migration tests use disposable legacy fixtures and inject rollback
failures. Combined quotas cover both insertion orders and concurrent writes;
payload tests distinguish immutable payload counts from per-build membership.
Media tests cover filtered streaming candidates, selected-source verification,
stale annotations, authenticated lifecycle handlers and media-only search.
Audio tests use disposable PCM WAV and locally encoded AAC, including a
125-second source; no speech model is loaded. Sampled-scene tests qualify
deterministic visual-change selection, not semantic shot understanding.
Dispatch capture tests exercise actual Agent request ordering with mocked
provider transport, not live provider acceptance.

Focused media fixtures cover 1/16/17/32/35 selected frames, smaller engine batch
limits, later-batch cancellation/identity/dimension/failure rollback, and unchanged
previous publication after failed reindexing. Evidence tests cover individual
support admission, duplicate supports, temporal events and exact serialized-byte
boundaries. Intent tests fail if an unrelated text branch runs. Disposable
connection-owner tests check last-view release and shutdown waiting for a reader.
The integrated host cleanup regression executes the callback, verifies cache
closure, and waits for an active reader to release its shared operation lock.
Storage fixtures cover scheduling/stop, obsolete versus current/pinned revisions,
WAL reader snapshots, abandoned admission locks/staging, bounded eviction,
coalesced RAM-hit access timestamps, expired-snapshot readmission, same-filesystem
temporary reservations and disposable concurrent migration/rollback.
Use the existing ComfyUI interpreter if system Python lacks optional media
dependencies; do not install dependencies merely to hide a qualification failure.
`-W error::ResourceWarning` alone is not proof of zero leaks: unraisable destructor
warnings can be printed without failing unittest. Inspect stderr as well.

Benchmarks use synthetic embeddings, not real retrieval-quality evidence.
Traced SQL statements, changed rows, database size and sampled journal size are
different measurements. Python tracemalloc excludes SQLite native memory and
OS cache; none measures SSD NAND writes. Snapshot admission compares timings
with uncontrolled OS page cache and is not HDD/SSD hardware qualification.

Before live qualification, install the selected model explicitly, record the
actual dependency versions, weight revision, tokenizer, profile identity,
dimensions and device. On a separately authorized idle host, measure cold load,
warm 16-input embedding requests, token/UTF-8 envelopes, response size and timeout,
reranking batches and cancellation while native work is running. Use the
provider-reference curl examples against the actual HTTP route, not engine-only
helpers. Record latency distributions, throughput, process memory, storage and
errors. No redirects or automatic downloads are acceptable.

Use labelled real-text queries for names, exact phrases, synonyms, ambiguous
terms, duplicate passages, missing evidence, revisions and multiple documents.
Compare recall@k and reciprocal rank across lexical, semantic, hybrid and
hybrid-reranked results using real installed models. Report failures and missing
evidence; deterministic fake vectors cannot qualify semantic quality or a
downstream application's recall target. GPU rendering coexistence requires
separate operator coordination; CPU mocks do not certify it.

The maintained labelled evaluation runner can be used after explicit live CPU
inference authorization:

```text
python tests/evaluate_retrieval.py --embedding-model-path PATH_TO_INSTALLED_EMBEDDING --reranking-model-path PATH_TO_INSTALLED_RERANKER --output artifacts/retrieval-real-model-evaluation.json
```

For Qwen3 rerankers also select `--reranker-backend qwen-reranker`. The default
cross-encoder setting is for compatible classification-head models. The
`--synthetic` mode is deliberately labelled pipeline-only and reports misses and
unsupported results, not genuine embedding quality.

Reranking regressions use offline backends for prompt construction, complete
finite scores, deterministic tie ordering, original candidate indexes,
instruction validation, precision/device policy, batch token and memory
admission, and cancellation/resource-drain behavior:

```text
python -m unittest tests.test_reranking_native tests.test_reranking_resources tests.test_reranking_quality tests.test_retrieval_api -v
```

These checks do not load Qwen weights or establish live scores, GPU suitability,
latency, memory use, identity or retrieval quality. For a live gate, use the
actual HTTP route on an explicitly authorized idle host, record installed
dependency/model revisions and observed telemetry, and test the documented
positive/negative cases. Never infer GPU ownership from discovery metadata or
weight-size estimates; an OOM is not retried or silently moved to another
device. Reranking cancellation cannot interrupt a model forward already in
progress.

Pattern extraction has focused count-growth, missing-policy and help coverage:

```text
python -m unittest tests.test_extract tests.test_extract_node tests.test_typed_extract tests.test_architecture -q
node --test tests/test_extract_ui.cjs tests/test_connected_text_ui.cjs tests/test_extract_dynamic_ui.cjs
python tests/run_typed_host.py <comfy_root>
```

Run the last command with the installed ComfyUI interpreter. It uses the real
executor on CPU without loading models. Its fixture is generated by the actual
frontend prompt mapper and exercises forty typed and thirty normal fields,
all four routed types, exact unsigned 64-bit seeds, saved direct indices,
unused-branch blocking, both missing-field policies and type-error rejection.
Unit tests separately grow to eighty fields of each type and ensure extraction
adds no help-specific widgets or browser alerts. Native help content and
distribution coverage live in `tests/test_native_help.py`. These checks do not
replace interactive verification of the installed frontend's Node Help panel.

Native Node Help regression coverage:

```text
python -m unittest tests.test_native_help tests.test_tooltips -q
```

The help tests derive filenames from the registered user-facing schema IDs,
check input/output coverage, examples and Markdown structure, and verify that
the repository distribution selection includes all help files. The packaging
smoke writes only help pages and extension entry points into an in-memory ZIP;
it does not publish or regenerate the repository archive. Browser acceptance
must use the installed frontend's own Node Info/Help action, confirm Markdown
headings/tables/code blocks render, and exercise saved workflow loading and
execution with no help-specific controls or browser dialogs.

Modular RAG and native audio preparation have focused offline regressions:

```text
python -m unittest tests.test_rag_modalities tests.test_native_audio tests.test_native_help tests.test_tooltips -q
```

These check the four typed modality settings, V2 modality requirement and legacy
RAG coordinator behavior,
audio waveform bounds/channel conversion, video audio opt-in/default and
unsupported generation transport, plus native-help and tooltip coverage. They
use fixtures/mocks; they do not qualify installed CLIP/SigLIP/CLAP models,
transcription availability, live provider audio, or media retrieval quality.
Do not run live qualification without fresh authorization.

Unified file attachment dispatch has focused loopback-provider coverage:

```text
python -m unittest tests.test_unified_file_attachments -v
```

This captures actual request payloads sent to a local loopback provider; it is
not real-model inference or live qualification. Current live qualification is
pending fresh operator authorization and restart after code changes. Historical
test totals are not current verification results.

Image metadata has focused offline coverage:

```text
python -m unittest tests.test_image_metadata tests.test_image_config tests.test_image_integration -q
node --test tests/test_image_config_ui.cjs
```

These use real synthetic PNG text chunks and a loopback HTTP provider to check
default behavior and explicit opt-out, batch association, exact seed text,
unsupported sources, bounded parsing/path containment, direct and agent
requests, and session inheritance. They do not certify real-provider behavior or
editor interaction.

Persistent attachment deduplication and inherited-only recall:

```text
python -m unittest tests.test_attachment_memory tests.test_memory_video_reuse -q
```

Captured HTTP checks cover same-node image/file/video reuse, partial image
changes and reversion, node/session isolation, memory-OFF behavior, source-file
video reuse, image metadata identity, direct/agent modes, session-only recall,
compaction reattachment and failure rollback. Reuse records persist in local
session storage rather than process-local source-object caches.

Global saved sessions and fresh memory-OFF temporary turns:

```text
python -m unittest tests.test_memory tests.test_session_runtime tests.test_session_promotion tests.test_attachment_memory tests.test_provider_names -q
node --test tests/test_generate_ui.cjs tests/test_document_ui.cjs
python tools/build_frontend.py --check
```

These cover cross-owner Generate listing/deletion, legacy storage compatibility,
read-only media restoration, stable reload selection, duplicate node owners,
fresh OFF→OFF runs, OFF→ON and ON→OFF→ON promotion, selection/socket precedence,
shared-session stale checks, temporary storage limits, serialized updates and
rollback. Loopback HTTP
fixtures verify media and file recall without a connected session socket. This
is not live-editor or real-provider certification.

Public editor templates have a focused offline check:

```text
python -m unittest tests.test_public_templates -v
```

It checks serialized links, temporary-session examples, typed extraction slots,
safe agent/video settings, and saved node rectangles (including title strips)
for unintended overlaps across all ten templates. No layout exceptions are
currently needed. Saved rectangles cannot predict frontend widget expansion,
so this is not a substitute for editor acceptance:
on a separate, isolated ComfyUI host, verify discovery under
**Workflow → Browse Templates**, open every template, serialize/reload it, and
inspect its actual `graphToPrompt()` output before execution. Configure synthetic
input media and a loopback fixture provider; never reuse production credentials
or user workflows. Classify fixture-only results separately from real-provider,
diffusion, and embedding-model verification. API recipes live in `examples/api/`
and are deliberately not template-browser entries.

| Change area | Relevant offline coverage |
| --- | --- |
| Module identity, API paths, public node registration/order | `tests/test_architecture.py` |
| Measured usage anchors, estimate provenance, cache/reasoning breakdowns, attachments and compaction | `tests/test_context.py`, `tests/test_context_corrections.py` |
| Native count endpoint discovery, bounded count/cache/fallback, final authoritative validation, runtime capacity, payload compatibility and mixed input/cache accounting | `tests/test_native_count.py`, `tests/test_context_boundary.py`, `tests/test_stats.py` |
| Active Agent call/result recovery, permission policy, cancellation and no repeated side effects | `tests/test_agent.py`, `tests/test_agent_policy.py`, `tests/test_timeouts.py` |
| Sessions/checkpoints and current settings | `tests/test_memory.py`, `tests/test_current_settings.py` |
| Compact Model Config Default/numeric controls, collapsed penalties, explicit negative values, request forwarding, validation and saved workflow migration | `tests/test_sampling_config.py`, `tests/test_sampling_config_ui.cjs` |
| Extraction caps, links, PDF page attribution, malformed/encrypted/unsupported files, index freshness and CPU executor | `tests/test_rag.py`, `tests/test_document_cpu_executor.py`, `tests/test_file_integration.py` |
| Credential-store selection and masked handling | `tests/test_credstore.py` |
| Workflow/API/node serialized compatibility | `tests/test_file_host_compat.py`, `tests/test_workflow_frontend.py`, `tests/test_file_examples.py` |
| Restricted JSON Schema parsing, local validation and native format selection | `tests/test_structured_output.py`, installed HTTP feature fixture |
| Image Config schema/defaults, shared megapixel-area sizing, lossless PNG/alpha, batch labels, video/inheritance isolation and frontend persistence | `tests/test_image_config.py`, `tests/test_images.py`, `tests/test_image_integration.py`, `tests/test_image_config_ui.cjs` |
| Shared visual calibration, trusted usage capability, raw cache reconciliation, dimensional/identity isolation, expiry/concurrency and Direct/Agent completion hooks | `tests/test_visual_calibration.py`, `tests/test_native_count.py`, `tests/test_video_accounting_prefix.py` |
| Production bounded probes, Strata version/family applicability, inclusive raw usage, persistent reuse and immediate cross-estimator visibility | `tests/test_production_calibration.py`, `tests/test_strata_calibration.py` |
| Sampled-frame video configuration, sampling, preparation, generation, sessions, unchanged connected-video reuse and export | `tests/test_video_config.py`, `tests/test_video_sampling.py`, `tests/test_video_preparation.py`, `tests/test_video_generation.py`, `tests/test_video_sessions.py`, `tests/test_memory_video_reuse.py`, `tests/test_video_session_continuity.py`, `tests/test_video_review_export.py` |
| Execution events, monitoring options and retry diagnostics | `tests/test_execution_events.py`, `tests/test_monitoring_options.py`, `tests/test_retry_diagnostics.py` |
| Hover explanations for every public node input/output, including nested fields and generated sockets | `tests/test_tooltips.py` |
| Maintained workflow files kept aligned with the current node contracts: no dead node/input references, current Model Config widget set, and sampling held at the provider-Default state | `tests/test_workflow_contract_freshness.py` |

Keep tooltip text purpose-first and understandable without reading implementation
details. Explain units, special values, relevant costs and privacy implications
where needed. Frontend-created controls also need hover descriptions; their UI
tests cover them separately. Changes to frontend modules require rebuilding
`web/llmclient.js` with `python tools/build_frontend.py` and checking it with
`python tools/build_frontend.py --check`.

Use fixtures/mocks for provider usage and genuine overflow response contracts.
They prove classification/recovery behavior, not a live provider's precise
capacity. A provider endpoint returning success does not certify multimodal
tokenization or absence of silent context shifting.

## Monitoring and debug-config checks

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
Chrome checks after a user-confirmed restart. Current widget/socket serialization
fixtures and explicit canvas state/cache-validation tests are in
`tests/test_generate_ui.cjs` and `tests/test_execution_status_ui.cjs`.

Interval and retry regressions additionally live in `tests/test_retry_diagnostics.py`,
`tests/test_execution_events.py` and `tests/test_ui_registration.cjs`. The last
test exercises production feature dispatch, not just isolated widget hooks.
Controlled interval comparison:

```text
python -m tests.benchmark_monitoring_replay --interval-matrix --chunks 12000 --repeats 9 --artifact artifacts/monitoring-interval-matrix.json
```

It records actual display calculation/estimator counts, constructed forced versus
periodic snapshots, coalesced delivery and deferred timer activity. The live
runner's opt-in `--interval-comparison` reduces its settings to OFF/0.25s/1s;
all existing safety/restart gates still apply.

### Live stats presentation qualification

`tests/test_execution_status_ui.cjs` covers layout reservation, missing and
partial metrics, native control ordering/position, responsive reflow, theme
colors and measurement provenance, alongside routing, serialization and timer
cleanup. Run the full frontend suite, not only the renderer tests. The current
offline suite passed on the development host (2026-12-23): `node --test
tests/*.cjs` (152 passed, zero failures) and `python -m unittest discover -s
tests -q` (1155 tests, one opt-in skip).
`tests/test_live_prompt_measurements.py` exercises the real
RunStats/Reporter bridge with request-scoped clocks, normalized cache accounting,
delayed usage and unchanged final statistics. `tests/test_media_stats.py` and
the image/video suites cover current media summaries and inherited-media exclusion.
These offline results are not provider certification.

Use the installed frontend in an isolated browser profile, never a user workflow.
The existing helper `tests/fixtures/execution_status_browser.js` supports both
the opt-in provider fixture and `statusAcceptance.visual()`: the latter stubs
only the queue HTTP response and injects deterministic metadata events through
normal frontend routing. It performs no inference. Use
`statusAcceptance.visualEvent({...})` for pending/reported cache, prompt reading
and terminal states. Label every resulting screenshot **deterministic fixture**.
Keep evidence under ignored `artifacts/` or an external review directory.

Call `await statusAcceptance.verifyClearance(snapshot, width, now)` with a
renderer state (`event`, `received`, `running`, `terminal`, and optional
`unavailable`) for each stage and width. It measures Chrome's actual glyph
ascent/descent and horizontal ink bounds, bar rectangles, and separator strokes.
It asserts text/bar clearance of at least 4 px and text/separator and
bar/separator clearance of at least 6 px; wrapped text rows must retain at least
3 px. Include missing, partial, zero, stale and disconnected states. Baseline-only
or text/text-only checks are insufficient.

Current evidence is in ignored `artifacts/live-stats-media/`; the earlier
`artifacts/live-stats-spacing/` evidence is historical. Installed Chrome verified
90 stage/width/theme observations at widths 240, 300, 360, 400 and 600. Current
runtime heights are 343, 343, 183, 183 and 183 px respectively, stable through
completion; OFF reserves zero. The matrix checks real glyph/bar/separator bounds.
Independent review status is recorded in the focused implementation report.
These fixtures are not real inference: real-provider behavior remains
**UNVERIFIED**, and the ≤2% monitoring-overhead objective **INCONCLUSIVE**.

For the loopback-only installed workflow fixture, run the host interpreter with
`tests/serve_stats_acceptance.py --port 18190`. In an isolated installed browser,
load `/browser.js` then `/media-browser.js` from that fixture origin. The latter
provides `statusAcceptance.runMedia("text"|"image"|"video"|"mixed", agent, enabled)`
and `measurementMatrix()`. It uses stock EmptyImage/CreateVideo nodes and the
actual Generate → stats → LLM Text Preview path; no production provider settings
are changed. The HTTP prompt uses a literal fixture provider descriptor to avoid
changing the host's persisted model-discovery list. Capture is opt-in and records
actual canvas frames after event listeners have applied each snapshot. Stop the
task-owned fixture server after verification.

For an isolated installed CPU-only host using current backend source and a paced
read-only tool, use `tests/serve_stats_installed.py --comfy-root <ComfyUI path>
--port 8190` with that host's interpreter. It reuses `run_workflow_http.py`,
registers the current node catalog and stock CreateVideo, and serves disposable
user data. This is a deterministic provider fixture, not real inference.

Check default, narrow and wide widths, both native themes, several zoom levels,
manual resize, collapsed nodes, reload and configuration usability. Record the
native Boolean's actual canvas coordinates before/after expansion and cache
availability, then click the same position to disable it. Verify immediate
collapse, unchanged serialized dimensions, no stale resurrection on re-enable
and no optional redraw timer while disabled. Exercise native Ctrl+C/V/Z/Shift+Z
with Live stats enabled and verify pasted/restored nodes retain the preference
but have no runtime measurements. Inspect screenshots visually; mock canvas
assertions alone cannot establish professional visual acceptance.

The synthetic SSE command `tests/benchmark_execution_status.py` measures
transport/reporting rather than browser drawing. Measure drawing separately on
the installed browser. Neither synthetic path certifies real-provider throughput
or the still-INCONCLUSIVE ≤2% monitoring-overhead objective. Historical
transport/render benchmarks from prior source versions are not current
certification; use fresh runs for the current implementation.

For current fixture-only installed-host evidence, the integrated queue/executor
fixture may require selecting the fixture model discovered from the isolated
fixture host (currently advertised as `SESSION_ACCEPT`). A cached
`acceptance-llm` selection can fail after model discovery changes; use the
advertised fixture model rather than changing provider configuration. The
recorded ON/OFF run in `artifacts/live-stats-fidelity/` used deterministic SSE,
not real inference. Keep provider health failures, screenshots and fixture
results distinct from real-provider qualification. Do not start a model or send
a real request unless separately authorized and available.

## Video support checks

### Shared multimodal accounting qualification

Run focused accounting tests with the host interpreter:

```text
host-python -m unittest tests.test_visual_calibration tests.test_native_count tests.test_video_accounting_prefix tests.test_context_boundary tests.test_image_integration tests.test_stats -q
```

Fixtures distinguish verified complete native counts, text-only counters,
conservative empirical estimation, missing/unreliable usage and isolated
endpoint/model identities. They are capability-contract tests, not actual
provider certification. `tests/test_production_calibration.py` covers the normal
opt-in path and persistent runtime cache. Include restart reuse, corrupted-cache
fallback, concurrent bounded updates, revision/dimension isolation, raw cached-token
contradictions, cancellation and provider errors. OFF must issue zero probe
inference requests; inherited and IMAGE-only requests must not trigger probes.

Live qualification must use actual normal execution with an isolated runtime cache,
not manually injected trust or benchmark-only qualification hooks. Record probe
counts, reasons, actual transmitted dimensions, resulting frame allowance and
reported inclusive input occupancy. Verify a second execution reuses compatible
saved evidence and an inherited follow-up does not prepare media again. A missing
supported usage contract remains **UNVERIFIED**, even when plausible deltas exist.
Automatic qualification remains **PARTIAL** and must not require OS/process/binary
inspection. Calibration is authorized only by the video toggle on actual VIDEO
preparation; never repeat a full successful video task for calibration.

Compare cold generic planning, repeated accepted/rejected observations, calibrated
planning and actual inclusive prompt usage. Record exact transmitted dimensions,
output reserve, uncertainty, sampled process memory, preparation/inference time,
and inherited media/prefix/cache evidence. Keep pre-remediation runs distinct
from final-source qualification.

Video coverage that needs the host media stack runs on the installed ComfyUI
interpreter (it supplies PyAV and torch); `host-python` denotes that
interpreter, not a command installed by the extension:

```text
host-python -m unittest tests.test_video_config tests.test_video_sampling tests.test_video_preparation -v
host-python -m unittest tests.test_video_generation tests.test_video_review_export -v
host-python -m unittest tests.test_video_sessions tests.test_video_session_continuity -v
```

The session runner uses isolated memory directories and local HTTP responses.
The actual-media runner uses real supported host VIDEO objects and the bounded
preparation service but captures requests with a local synthetic HTTP
responder; it does not establish model understanding. None of these checks
needs real LLM inference. New backend nodes require the user-confirmed restart
gate; never stop or restart ComfyUI automatically.

Historical phase qualification runners (`tests/qualify_video_*.py`,
`tests/qualify_native_video_*.py`, `tests/verify_*.py`,
`tests/benchmark_video_sessions.py`, `tests/export_video_review.py`) are
one-shot historical tools kept for reference and re-qualification; they write
generated output into the legacy `docs/development/video-support/evidence/`
tree, which is ignored by `.gitignore` so re-runs cannot recreate repository
bloat. Their original evidence now lives in the external development archive.
No current suite depends on that tree: the regular `tests/test_*.py` suites
(including `tests/test_video_review_export.py`, which builds synthetic
fixtures in temporary directories) are the ongoing, maintained checks. Any
reusable qualification procedure must keep disposable intermediate output in
ignored locations and retain focused sanitized review evidence under
`docs/run-artifacts/<descriptive-run-name>/`.

## Opt-in installed-host fixtures

### Session inheritance

Portable regressions include `tests/test_session_examples.py` and the session
inheritance/transport cases in `tests/test_generate.py`; frontend session
lifecycle coverage is in `tests/test_generate_ui.cjs`. Run the complete suites
above after integration, not only transport helpers.

Correction coverage adds `tests/test_session_promotion.py` for empty/nonempty
promotion, receiving-request compatibility and API-only fallback identity, plus
`tests/test_continuation.py` for bounded authenticated live metadata, structural
compatibility, best-effort fallback, lifecycle invalidation and truthful
accounting. `tests/test_context_boundary.py` also runs a real fixture compactor
through empty-target promotion without redundant summary generation.
Deterministic fixtures do not demonstrate physical provider KV reuse.

After full regression and independent review, obtain the user's explicit ComfyUI
restart confirmation. Verify the loaded `LLMGenerate` schema excludes
`cache_policy`, fetch current frontend assets and check actual browser behavior.
An old process serving new files from disk is not proof of loaded backend
changes. Do not restart the user's server automatically.

The opt-in real-provider comparison runs only after that gate:

```text
python tests/qualify_session_continuity.py --host http://127.0.0.1:8189 --provider PROVIDER_URL --model MODEL_ID
```

It compares native successive requests with a memory-off connected pair, using
provider-reported cached input rather than TTFT alone. Approximate target sizes
default to 4K and 16K; actual reported counts determine the eligible-prefix
reuse ratio. It refuses a busy ComfyUI queue and never unloads or clears
provider caches. Credentials use the existing resolver, not command-line keys.
Results are written to `artifacts/session-continuity-live.json`; missing metrics
remain unverified. It is not a controlled 2% throughput-overhead certification.

Logging performance has separate opt-in checks:

```text
python tests/benchmark_inference_logging.py
python tests/benchmark_inference_logging_live.py --provider PROVIDER_URL --model MODEL_ID --tokens 4096 --blocks 6
```

The first is a synthetic reporter microbenchmark. The second compares the
pre-logging headless client path against INFO and DEBUG in a separate process,
with balanced ordering and native schema-constrained output. It performs real
inference; it never changes host/server logging, unloads models or clears
caches. It requires identical output hashes, equal measured output counts,
actual DEBUG progress and measured throughput within the stated bound before
marking its bounded measurements passed. Uncontrolled server scheduling and
console-handler differences remain limitations. An inconclusive result is not
certification.

Use the existing isolated HTTP host for native executor/API acceptance.
`<COMFYUI_VENV_PYTHON>` and `<COMFYUI_ROOT>` are placeholders for your own
disposable installation and its virtual environment interpreter:

```text
<COMFYUI_VENV_PYTHON> tests/run_workflow_http.py --comfy-root <COMFYUI_ROOT> --port 8199
python tests/check_session_http.py --base http://127.0.0.1:8199
python tests/benchmark_session_transport.py
```

The opt-in check covers native STRING registration, the four memory
combinations, longer mixed chains, per-node direct/agent modes, fixed-seed
repeated execution and 1/5/10/20 text/multimodal persistent/temporary
checkpoints. Its primary flow uses typed extraction and `SessionFixtureImage`,
a test-only node producing actual deterministic tensor pixels dependent on both
prompts, followed by image review and correction. It loads no diffusion weights
and contacts only the loopback fixture provider. It is not real-provider or
visual-quality certification.

`/acceptance/sessions` exists only in that fixture and inspects its fresh
temporary user directory. Never add it to production routes. The check writes
`artifacts/session-host.json`. Queue timing includes the mock provider and
host; `artifacts/session-transport-performance.json` separately profiles
synthetic pack/unpack wall time, CPU and traced allocations, not provider
prompt processing. Run browser checks with Playwright MCP/Chrome against this
isolated instance and stop only the fixture process you started.

The resource continuation case opt-ins to `/acceptance/resource-fixture` and
exercises the real **LLM Unload** and **Free ComfyUI Models** nodes between
generations. The loopback lifecycle provider records generation → unload →
generation; ComfyUI runs CPU-only without resident weights. This proves session
independence from resource-node execution, not real GPU reclamation.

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

The opt-in live-status fixture adds deliberately paced reasoning, response,
native tool calls, final usage, missing usage, repair, failure and cancellation:

```text
<COMFYUI_VENV_PYTHON> tests/run_workflow_http.py --comfy-root <COMFYUI_ROOT> --port 8198 --execution-status
<COMFYUI_VENV_PYTHON> tests/check_execution_status_http.py --base http://127.0.0.1:8198
```

`tests/fixtures/execution_status_browser.js` is served only by this isolated
fixture at `/acceptance/execution-status-browser.js`. Load it through browser
DevTools or Playwright MCP in an **isolated browser context**, then use
`statusAcceptance.create()` and `.matrix(1)`, `.matrix(4)`, `.matrix(5)`,
`.matrix(10)` for cumulative checkpoints of 1, 5, 10 and 20 executions. The
matrix mixes direct, agent, repair, failure and cancellation, using the actual
host serializers and automatic draft mechanism without clearing browser
storage. It asserts no runtime identifiers/metrics in workflow, API prompt or
draft and no execution-induced dirty notifications.

The transport benchmark uses existing `chat_stream`, not a second consumer:

```text
python tests/benchmark_execution_status.py --duration 5 --repeats 3
```

Thirty synthetic loopback trials covered 20/80/150/250 simulated tokens/s,
10,000/100,000 chunks, slow delivery and disconnection. Detailed CPU, payload,
memory and variability measurements are written to `artifacts/`; they are not
proof of a real-inference 2% target.

For an explicitly authorized real endpoint, existing host credential resolution
is used; keys are never printed:

```text
python tests/check_real_execution_status.py --provider PROVIDER_V1_URL --model MODEL_ID
python tests/benchmark_execution_status.py --provider PROVIDER_V1_URL --model MODEL_ID --repeats 4 --artifact artifacts/execution-status-real-performance.json
```

## Live-qualified session continuity

Dated historical qualification (2026-12-12/13), not a current verification
result: physical cache reuse was live-qualified for exactly one installed
Strata engine (0.1.77, Qwen4-family model, 262,144 context). Two bounded
Direct-to-Direct text trials met a conservative ≥95% eligible-prefix reuse
lower bound (99.57% and 99.89%); native initial requests reported zero cached
tokens. Five memory chains and four Direct/Agent transitions preserved
canonical history with tool permissions disabled on return to direct mode.

Not qualified by that record: agent physical continuity, near-capacity long
context, multimodal prefix reuse, unload/restore, exact Strata build/cache
settings, same-name model changes, external eviction observability, and the
≤2% avoidable-throughput-overhead target. All other providers/configurations
are fixture- or research-based; generic OpenAI compatibility is not evidence of
KV continuity. Full reports, commands and measurements are preserved in the
external development archive and Git history; see
[architecture](architecture.md#provider-capability-and-qualification-status)
for the per-provider capability contracts.

## Video support qualification status

The earlier V2 result is **PARTIAL**, not accepted qualification. Operator
reports and independent review exposed migration, conditional visibility,
inactive-field isolation, timestamp fitting and accounting gaps despite the
passing suites below. Current correction evidence must distinguish installed
canvas/DOM behavior, actual provider acceptance and synthetic algorithm fixtures.
Do not treat the historical method-layout checks as proof that the reported
all-fields-visible installation was fixed.

Correction regressions include `tests/test_video_reporting_corrections.py`,
the V2 resource/integration suites and local synthetic video workflow fixtures.
Report source/analyzed/selected/submitted counts separately. Compare content-aware
methods against timestamp-based temporal baselines at equal submitted budgets
and resolution; contact sheets and timelines are required alongside metrics.
Native video remains **DEFERRED**, independently of sampled-video acceptance.

The generated temporal fixture qualification is offline and CPU-side. Use the installed
host interpreter, with `COMFYUI_ROOT` set if ComfyUI is not under the current
user's home directory:

```text
host-python -m unittest tests.test_video_corrections_sampling tests.test_video_resource_v2 tests.test_video_v2_integration tests.test_video_reporting_corrections -q
host-python tests/qualify_video_sampling_corrections.py
host-python tests/qualify_video_sampling_matrix.py
host-python tests/qualify_video_movement_study.py
host-python tests/qualify_video_performance.py --source <video-file> --annotations <frozen-annotations.json> --output artifacts/video-performance/equal-budget
```

The runners write contact sheets, labeled timelines and measurements under
ignored `artifacts/video-correction/`. The matrix runner also streams a generated
ten-minute 30-FPS physical file for sparse-versus-sequential comparison. Record
the actual fixture scale, codec, selected PNG/timestamp equality and decoded
work; do not extrapolate these results to all codecs or a two-hour source.
Raw-frame retention measurements do not establish peak process RSS.

Historical offline regression gate (2026-12-17): **962 Python tests** with one
opt-in credential-store skip and zero failures or errors, **119 frontend tests**,
and **34 workflow/example validation tests** passed. Python compilation, 18
frontend module syntax checks and both tracked/staged whitespace checks passed.
These are offline fixture results on a single Windows host with one Python and
one Node version; they do not certify installed-host browser behavior, other
operating systems or real-provider acceptance.

The current catalog runners exercise All Frames, Fixed temporal and Uniform
Count, not removed content-aware methods. The full-source runner records complete
preparation time, decoded work, exact selected timestamps and frozen annotation
opportunities at equal budgets. Annotation hits are not semantic recall or model
understanding. Its representative-window contact sheets require visual
adjudication; no automated action-progression score is claimed. Keep historical
measurements intact and distinguish CPU from genuinely executed hardware decode.

Installed-provider continuity qualification must record both exact outbound
message/configuration-prefix agreement and provider-reported cache usage. An
unchanged local session alone is not physical KV-reuse evidence. An installed
Strata count endpoint was observed to omit image expansion; do not use that
text-only count to justify an 800-frame request or infer a universal vision cost.
Historical larger-context qualification was **BLOCKED** by conservative generic
accounting. The former dedicated video GPU subsystem and its GPU-only runners
are intentionally removed. Historical hardware measurements remain in the video
guide as historical evidence, not a supported execution path or a fresh speed
claim. Current qualification must use CPU preparation, record candidate and
duplicate-preview counts, and distinguish estimated input from actual provider
usage. Do not restore hardware processing to reproduce a historical benchmark.

Focused workflow and example validation uses the ComfyUI host interpreter
(`C:\path\to\ComfyUI\venv\Scripts\python.exe` on Windows) because video fixtures
depend on the host media stack:

```text
<COMFYUI_VENV_PYTHON> -m unittest tests.test_public_templates tests.test_session_examples tests.test_file_examples tests.test_video_final_examples tests.test_video_node_v2 tests.test_video_resource_v2 tests.test_video_final_workflows -v
```

These checks validate saved graph structure and offline implementation
contracts; they do not execute a real inference request.
`tests.test_video_final_workflows` exercises current local synthetic transport
workflows, including segment selection, mixed references, repair, session
chain, frame-limit failure and cancellation, against a loopback fixture
responder; it does not contact a live provider.

Earlier installed-host V2 fixture checks (method/policy layouts, legacy linked
migration/reload/upgrade, native copy/paste/clone/undo/redo/export/import,
rendered widget/socket hover text and Live Stats ON/OFF) are historical and
predate the current-only schema cleanup; they do not qualify this changed build.
Nine V2 recipes previously passed native import, value/default checks, installed
node-rectangle checks and generated-prompt equality after serialization/reload;
input/model placeholders were not submitted to real inference. The original
all-fields-visible cause remains **INCONCLUSIVE**, and the node-title description
tooltip was not observed on that host. Configured real-provider endpoints were
unavailable, so actual provider token consumption and physical multimodal KV
reuse remain **BLOCKED / UNVERIFIED**. Overall sampled-video qualification
remains **PARTIAL**, not accepted solely from the passing offline gates.

Historical V2 implementation regression gates passed on 2026-12-16: 921 Python
tests (one opt-in credential-store skip), 149 frontend tests, Python syntax and
patch whitespace checks. Independent review passed after remediation.
End-to-end qualification remained **PARTIAL**; those were not real-provider
certification results. Historical installed-host loopback execution passed with
40 video frames and two reference images, both Live Stats ON and OFF. Browser
checks at that time covered all seven method layouts, four policies, a
native-deferred tooltip, legacy import, serialization/reload and keyboard
copy/paste; keyboard undo/redo remained **INCONCLUSIVE**. Resource measurements
used synthetic CPU tensors, including 33,001 analyzed frames; they do not
certify physical-file throughput or decoder peak memory. Real-provider
multimodal inference, provider-observed KV reuse, and exhaustive codec coverage
remain **UNVERIFIED**. Native provider video remains **DEFERRED**, and
investigation is **blocked at investigation**; explicit `native` fails. Audio is
outside scope. User-facing behavior and limits are in
[Sampled-frame video](../video-support.md).

## Current Generate verification evidence and boundaries

Current offline regression evidence is recorded in
[Video support qualification status](#video-support-qualification-status); it is
fixture-only on one Windows host and does not certify installed-host browser
behavior, other operating systems, real providers, constrained decoding,
diffusion or GPU resource behavior. Installed-host and browser acceptance remain
separate, explicitly gated procedures documented above.

Historical repository-consolidation regression gate (2026-12-15, offline,
superseded): the Python suite ran 863 tests with one opt-in skip and no failures;
the frontend suite passed 123 checks; Python compile checks, frontend syntax
checks and whitespace checks passed.

## Verification history (superseded snapshots)

Chronological qualification snapshots are preserved in the external
development archive and Git history, not as permanent repository documents.
Their counts describe the node catalog and test suite of their date and must
not be read as current: roughly 561–574 Python / 51–58 frontend before the
Generate consolidation; 604–732 Python / 77–117 frontend during the
execution-status and monitoring work; 863 / 123 at the Phase 5 video gate.
Distinguish at all times: loopback or mock results from real-provider
certification; synthetic replay from live throughput; code-fixture acceptance
from full acceptance. Retained limitations: no real-provider constrained-
decoding, cross-machine or visual-quality certification; the ≤2% monitoring
overhead target remains INCONCLUSIVE; historical Chat/Agent node observations
refer to retired public nodes and do not describe the current interface.

### Historical evidence verification

Restoring an evidence directory alone is insufficient to reproduce a
historical integrity verification. The retained historical verifiers can
require, together with the matching evidence tree:

- the original source files as of the qualification date;
- the original test files as of that date;
- the original documentation as of that date;
- the original evidence directories;
- the matching historical integrity manifests; and
- the appropriate host environment (interpreter, dependencies, extension
  build) recorded for that qualification.

Historical verification must therefore be performed against the matching
historical snapshot in an isolated recovery workspace: check out the
baseline commit (recorded in the archive manifest) into a separate
directory, restore the archived evidence tree there, and run the verifiers
against that snapshot. Do not overwrite current source files to reproduce a
historical qualification, and do not refresh or rewrite historical manifests
to certify the current working tree.

This is distinct from fresh qualification of the current implementation:
re-running the current suites (`tests/test_*.py`) qualifies today's code and
produces new results, while a historical verification only re-examines the
snapshot it was run against.

## Artifact and documentation policy

Local review evidence belongs in `docs/run-artifacts/<descriptive-run-name>/`
and stays uncommitted: the folder is ignored by `.gitignore` and excluded from
repository zips. Keep one concise report, a verification manifest
and necessary sanitized supporting evidence per run. Keep disposable intermediates
in ignored `artifacts/`, `.tmp/` or an external workspace. Downloads, laptop
delivery and SSH transfer are not default gates, and their absence is not a
BLOCKED result. Exclude credentials, source videos, weights, raw base64 and private
conversations; do not create recursive archives or duplicate repository exports.
Required regression fixtures and examples remain permanent. See
[AGENTS.md](../../AGENTS.md).

### Current-only schema cleanup

Historical workflow conversion and obsolete input aliases are not part of the current contract. Use freshly created current nodes and verify native save/reload, connected sockets, dynamic visibility, and output labels in the installed frontend. Earlier qualification records do not qualify this changed build. Real-host and real-provider qualification of the current-only cleanup remains PARTIAL.
