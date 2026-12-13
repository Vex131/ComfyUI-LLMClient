# Live execution status — implementation and qualification report

Historical qualification: fixed 250 ms timing and earlier layout descriptions
below are superseded by the compact Debug Config update and the
[one-second interval/retry update](live-stats-interval-and-retry-report.md).

## Continuous context enhancement — 2026-12-11

This section supersedes earlier runtime geometry and qualification counts.
Pre-existing staged changes were preserved; this task did not stage, commit,
push, reset or discard anything.

### Behavior and scope

The existing version-1 runtime snapshots now include current logical context,
its provenance, effective capacity and current-request generated usage.
Context is separate from cumulative generated tokens. The native runtime area
is a stable **110 px** with a dedicated context line, percentage and subtle
4 px utilization bar; saved dimensions remain unchanged. Unknown capacity
omits percentage/bar. Approximate context and percentages carry `~`.

Every transport attempt uses the existing effective-capacity resolution.
The denominator is not an output limit, compaction buffer or physical KV-cache
measurement. Compaction retains the primary context while summarizing, then
publishes the accepted reduced count. It reuses counts already computed by
`Compactor.prepare()`; temporary mandatory/summary candidates are not displayed.

A constant-space weighted-character estimator consumes only new fragments.
Fresh provider completion usage anchors output; later fragments add an
explicitly estimated suffix. Cached normalized usage does not freeze output.
The next fresh usage replaces the provisional contribution, including downward
corrections. Missing final usage preserves the estimate. Unsuitable text falls
back to characters and input-only context rather than implying complete
occupancy from a known output prefix. Ambiguous hidden output categories retain
estimated context provenance even when cumulative output usage is reported.

No new nodes, settings, dependencies, provider/count requests, polling,
full-response tokenization or persistent metrics were introduced. Existing
throttling, deferred delivery, identity/stale-event checks, cancellation,
statistics, twelve-node public surface and Text Preview remain intact.

Production changes: `core/execution_events.py`, `core/token_estimation.py`,
`core/stats.py`, `core/context.py`, `providers/client.py` and
`web/modules/execution-status.mjs`. Related regression/HTTP/browser fixtures,
qualification/benchmark scripts and this report were updated.

### Regression and installed-host acceptance

| Gate | Result |
| --- | --- |
| Baseline Python | 618 run, OK, one skip |
| Baseline frontend | 85 passed |
| Final complete Python suite | **629 run, 628 passed, one opt-in skip** |
| Final complete frontend suite | **88 passed** |
| Installed HTTP, final imported source | **8 principal scenarios passed**, cross-client isolation, cached/headless execution and compaction |
| Installed capability matrix | **All synthetic scenarios passed**, including image/schema variants and agent registration/tool-mode combinations |
| Frontend syntax | **16 production sources plus browser fixture passed** |

Commands:

```text
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe -m unittest discover -s tests -q
node --test tests/*.cjs
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/check_execution_status_http.py --base http://127.0.0.1:8198 --artifact artifacts/context-status-http-final.json
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/check_capabilities_http.py --base http://127.0.0.1:8198
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/benchmark_execution_status.py --duration 3 --repeats 2 --artifact artifacts/context-performance-final.json
```

Installed Chrome used ComfyUI **0.45.6 / frontend 1.58.5**, isolated local
drafts, a temporary-user loopback host and 100% canvas zoom. Actual screenshots
under `artifacts/` cover idle, waiting, estimated/reported input, reasoning,
response, tool execution, next agent request, finalization, repair, cancellation,
unknown capacity, fallback, high utilization, width 280 and native light theme.
Full-node captures were inspected. Representative files are
`context-tool-full.png`, `context-agent-next-full.png`,
`context-finalization-full.png`, `context-repair-full.png`,
`context-cancelled-full.png`, `context-unknown-capacity-full.png`,
`context-high-utilization-full.png` and `context-completed-full.png`.
`context-native-controls-completed-full.png` additionally exercises the native
Run toolbar and confirms terminal status remains visible with native routing.

Final-source compaction captures are `context-compaction-before-full.png` and
`context-compaction-after-full.png`. Their paired event evidence,
`context-compaction-evidence.json`, records primary input **3,428 → 73** with
the same **65,536** denominator and nonzero cumulative summary output retained.
These are synthetic provider inputs, not a real-model compaction certification.
`context-final-reconciliation.json` verifies final context **103,591 =
103,521 input + 70 reported output**, replacing the provisional estimate.
Its context remains marked approximate because exposed reasoning/categories
do not establish exact retained logical output.

### Persistence and reload

The new context/bar was exercised through **20 executions**. At cumulative
checkpoints **1 / 5 / 10 / 20**, workflow/API sizes stayed **4,341 / 714 bytes**,
active draft size stayed **5,122 bytes**, saved size stayed **460 × 422**, and
execution-induced dirty notifications stayed **zero**. All **48 snapshots
matched exact workflow, API prompt and draft contents**, not merely byte counts.
An actual reload restored the identical workflow/API prompt, one runtime widget
and idle saved/rendering dimensions **460 × 422**.

Evidence: `context-draft-{1,5,10,20}.json`,
`context-serialization-equality.json`, `context-draft-restored.json`;
`artifacts/check_context_restoration.py` checks exact restored contents.

### Real estimator qualification and limitations

An initial real Strata run completed **27 generations**, nine categories at
short/medium/long lengths, using the existing configured endpoint/model.
Numbers below are absolute relative errors against final reported output
usage, **not intermediate-prefix accuracy**:

| Category | Short | Medium | Long |
| --- | ---: | ---: | ---: |
| Prose | 25.0% | 31.2% | 30.3% |
| Creative prose | 28.9% | 18.8% | 13.8% |
| Code | 8.3% | 6.2% | 2.5% |
| JSON | 20.8% | 22.4% | 20.7% |
| SDXL tags | 35.4% | 47.4% | 55.5% |
| Multilingual | 64.6% | 89.6% | 96.7% |
| Unicode | 37.5% | 16.7% | 4.9% |
| Reasoning | 31.2% | 31.2% | 27.9% |
| Tool-like JSON arguments | 12.5% | 12.1% | 8.5% |

Evidence: `context-estimator-strata.json`, including actual usage, character
counts, fragment counts, durations and provider timings. These are a small
model-specific sample, not universal error bounds. Strata did not provide
authoritative usage at intermediate prefixes. The tool-argument category is
generated JSON text, not a native real tool-call transport certification.

The large multilingual/tag errors motivated sticky conservative fallback
gates documented in `docs/execution-status.md`. Surrogates, dense non-ASCII and
dense unstructured comma streams fall back to characters. Short prefixes can
show an estimate before rejection; other eligible text can still differ
substantially from the model tokenizer.

**Blocked real follow-up:** the existing endpoint subsequently returned
HTTP **401**, `authentication_error: missing or wrong API key`.
Read-only diagnostics found `win-dpapi-file` and an available configured key;
credentials were neither changed nor exposed, and the unchanged failing
request was not retried. Consequently the revised fallback policy, extended
queued real multi-request/large-context/structured/compaction checks and a real
**≤2% throughput target are not certified**. Initial successful samples remain
valid; mock results below do not substitute for this blocked qualification.

### Cost and performance evidence

Final transport mock benchmark: two three-second repetitions at each rate,
with previous reporter enabled versus final reporter enabled:

| Simulated tokens/s | Previous median seconds | Final median seconds | Difference |
| ---: | ---: | ---: | ---: |
| 40 | 3.012854 | 3.018225 | +0.178% |
| 80 | 3.018754 | 3.010265 | −0.281% |
| 150 | 3.019600 | 3.009738 | −0.327% |
| 250 | 3.010877 | 3.015179 | +0.143% |

These differences are noisy synthetic timings, not measured inference
throughput guarantees. Final benchmark contains 22 runs, including disabled
reporting, 10k/100k-fragment stress and slow/disconnected delivery. Normal metric
delivery peaked at **3.66 Hz**; mean serialized event size was **736 bytes**.
100k-fragment stress completed in **18.93 s** with 42 total events / 39 metric
events. Whole-benchmark traced peaks include transport/test allocations and
must not be interpreted as estimator state growth.

The separate estimator-only microbenchmark reached **100,000 fragments /
4.9 million characters**, roughly **9–16 µs per 49-character fragment** and
**568–640 bytes** traced feature peak. The attempted million-fragment run
exceeded 120 seconds; no million-fragment result is claimed.
Installed detached Canvas2D rendering measured a median **0.0715 ms/draw**
over five 10k-draw batches; this excludes inference and whole-editor redraw.

Evidence: `context-performance-previous.json`,
`context-performance-final.json`, `context-estimator-cost.json` and
`context-render-performance.json`.

### Independent review and completion boundary

Independent semantic review returned **pass, no open findings** after:
**R-001**, stale usage freezing live output, was fixed with fresh anchors and
suffix reconciliation; **R-002**, incomplete output prefixes presented as
complete context, was fixed with input-only fallback. **R-003** was withdrawn
after confirming production resolves effective capacity before constructing
the compactor. Focused regressions and the final complete suites cover fixes.

Implementation and local/synthetic acceptance are complete. Real follow-up
certification remains explicitly partial because of the provider 401; no
universal accuracy, live-prefix accuracy or real sub-2% regression claim is made.
Production source hashes were recorded before final acceptance and confirmed
unchanged afterward (`artifacts/context-source-hashes.json`). Final whitespace
checks passed. The task-owned temporary host and isolated browser were cleaned
up after acceptance.

## Prompt-processing enhancement — 2026-12-10

This section extends the accepted two-row refinement below; it does not replace
its rendering geometry or persistence design. The pre-existing staged work was
preserved. This task made no Git mutations.

### Behavior and measurement sources

Every actual provider attempt now starts `waiting_prompt` (“Waiting / reading
prompt”), including agent iterations, requests after tools, compaction,
native finalization, JSON repair and compatibility retries. Preparation and
counting remain separate. Request kind and iteration remain existing metadata.
Nonempty reasoning, response and native function-name/argument fragments start
their generation stages; headers, keepalives, roles, call IDs and final usage do
not. Tool-presence detection for existing final statistics is preserved, while
the first-generation timing sample requires actual content.

The exact current payload reuses its already computed context estimate or
authoritative equivalent native count. Early normalized provider prompt usage
can replace an estimate. The optional fields are `input_tokens`,
`input_token_source` (`reported` / `estimated`) and `prefill_speed`. Estimates
have `~`; missing counts are omitted. Prompt stages temporarily prioritize
current input tokens; cumulative output accounting resumes unchanged.
Input context is not labeled processed work: prefix caches can reduce that work.

Documented NInfer `prompt_progress` chunks confirm `prefill` (“Reading prompt”)
only after actual uncached work commits (`cache < processed <= total`).
Valid accompanying prompt-only `timings.prompt_per_second` is the provider's
processed-suffix rate, not total input divided by waiting time. Invalid/boolean
telemetry is rejected. No progress bar or inferred prefill speed is produced.
Generation timing and speed remain separate.

No new request flags, provider/count calls, polling, monitoring connections,
tokenizer resources, dependencies or production runtime files were introduced.
The existing metadata reporter owns all state. A single bounded deferred metric
flush prevents sparse early usage from remaining hidden inside the existing
250 ms throttle window; immediate stages cancel pending metric flushes.
No-op role chunks do not consume the metric-update budget. There is no new
frontend timer, redraw loop, widget, persistent property or sizing behavior.

### Provider capabilities and real evidence

- **Strata:** examined upstream chat SSE implementation and existing supported
  API. Usage/prompt timings are final-only; its optional monitor is separate
  and is not used. Real observed streams retain the combined waiting label.
- **llama.cpp:** normal chat usage/prompt timings are final-only, not live
  prefill confirmation.
- **vLLM:** documented optional per-request metrics in final usage do not
  establish live prompt processing.
- **Standard OpenAI-compatible:** no generic live prefill guarantee.
- **NInfer:** documents opt-in `return_progress` / `timings_per_token` streaming
  extensions. LLMClient does not enable either option or modify request semantics;
  it recognizes the documented response shape only if it already arrives.
  A synthetic fixture exercised this handling; no real NInfer deployment was
  available/certified.

Source links and prefix-cache/rate semantics are in `docs/execution-status.md`.
Final-only provider timings continue through existing statistics, not the
live-prefill field.

Real Strata at the existing configured endpoint/model processed **343,950 input
characters / 111,426 reported input tokens**. The installed browser displayed
waiting at 59 ms, response at 19,606 ms and completion at 19,732 ms, with eight
reported output tokens and the correct “violet” answer. No confirmed prefill or
live prompt rate appeared. Four additional installed-queue real-provider checks
passed: direct, reasoning→response, two-request agent/tool execution and document
reference. Outputs, transcript validity and existing statistics were checked.

Evidence: `artifacts/prompt-status-strata-browser.json`,
`artifacts/prompt-status-strata-regression.json`,
`artifacts/prompt-status-strata-waiting-full.png`.
This verifies the available Strata deployment, not every provider/version or
a performance-regression percentage.

### Installed-browser visual acceptance

Installed ComfyUI **0.45.6 / frontend 1.58.5**, existing Chrome, isolated browser
context, loopback-only temporary-user host, **100% canvas zoom**:

| State | Actual screenshot under `artifacts/` |
| --- | --- |
| Waiting without metrics | `prompt-status-no-metrics-full.png` |
| Reported input count | `prompt-status-reported-full.png` |
| Estimated input count | `prompt-status-estimated-full.png` |
| Reasoning | `prompt-status-reasoning-full.png` |
| Response | `prompt-status-response-full.png` |
| Agent request 2 after a tool | `prompt-status-agent-next-request-full.png` |
| Completed | `prompt-status-completed-full.png` |
| Width 280 | `prompt-status-narrow-full.png` |
| Native light theme | `prompt-status-light-full.png` |
| Synthetic documented prefill and rate | `prompt-status-confirmed_prefill-canvas.png` |

All full-node viewport screenshots were inspected. The canvas-only prefill
capture is synchronous from the actual installed renderer at an actual fixture
event; separate DOM editors are absent. It is application handling of synthetic
telemetry, **not proof of real NInfer live throughput**. The no-metrics fixture
deliberately suppresses its existing estimate to exercise optional-metric absence.
Frame events, zoom and dimensions: `artifacts/prompt-status-frame-metadata.json`.
Native backgrounds, typography, units, separation, alignment, stable runtime
height, completed presentation and `renderingSize` compatibility are preserved.

### Serialization, drafts and regression results

Twenty executions mixed direct, agent/tool, repair, failure and cancellation,
with deliberately prolonged 1.5-second pre-generation pauses:

| Cumulative executions | Workflow bytes | API bytes | Active draft bytes | Saved size | Dirty notifications |
| ---: | ---: | ---: | ---: | --- | ---: |
| Before | 4,341 | 714 | 5,122 | 460 × 422 | 0 |
| 1 | 4,341 | 714 | 5,122 | 460 × 422 | 0 |
| 5 | 4,341 | 714 | 5,122 | 460 × 422 | 0 |
| 10 | 4,341 | 714 | 5,122 | 460 × 422 | 0 |
| 20 | 4,341 | 714 | 5,122 | 460 × 422 | 0 |

**48 during/after/checkpoint snapshots matched contents exactly**, including
automatic drafts. Runtime field/identity leakage checks passed. Actual reload
restored the same graph, local prompt, one status widget and idle **460 × 422**
saved/rendering dimensions. No user browser storage was cleared.
Evidence: `prompt-status-draft-{1,5,10,20}.json`,
`prompt-status-serialization.json`, `prompt-status-restored.json` in `artifacts/`.

- Baseline: **605 Python run, 604 passed, one opt-in skip; 83 frontend passed**.
- Final complete suites: **610 Python run, 609 passed, one opt-in skip;
  85 frontend passed**.
- Installed HTTP: **seven principal scenarios**, cross-client isolation,
  cached/headless execution and six-turn compaction passed on final source:
  `artifacts/prompt-status-http.json`.
- Changed Python compilation, all **16 frontend source syntax checks**, and
  `git diff --check` passed.
- Coverage includes input provenance/missing counts, sparse usage flush,
  documented synthetic progress, malformed telemetry, no false generation,
  request retries, cumulative accounting, bounded state and metric cadence.
  Existing full regressions preserve all other public nodes/contracts.

Commands retain the existing ComfyUI venv interpreter:

```text
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe -m unittest discover -s tests -q
node --test tests/*.cjs
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/check_execution_status_http.py --base http://127.0.0.1:8198 --artifact artifacts/prompt-status-http.json
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/check_real_execution_status.py --host http://127.0.0.1:8198 --provider http://100.84.76.75:18086/v1 --model qwen4-35b-a3b-ud-q6_k_xl-ple-bf16 --artifact artifacts/prompt-status-strata-regression.json
```

### Change scope and review

Production: `core/execution_events.py`, `core/stats.py`,
`providers/client.py`, `core/agent/engine.py`, `web/modules/execution-status.mjs`.
Tests/fixtures: `tests/test_execution_events.py`,
`tests/test_execution_status_ui.cjs`, `tests/execution_status_fixture.py`,
`tests/check_execution_status_http.py`, `tests/fixtures/execution_status_browser.js`.
Documentation: this report and `docs/execution-status.md`.
Ignored artifacts hold acceptance evidence only.

Independent review identified **R-001**, boolean `predicted_n=False` being
accepted as zero for prompt-only speed. Strict non-boolean numeric validation
and a regression resolve it. Final semantic/visual recheck returned
**pass, no findings**. The reviewer also inspected the bounded deferred-flush
delta, installed-browser screenshots and HTTP/serialization/Strata evidence.

Limitations: no real NInfer/llama.cpp/vLLM deployment certification, no universal
live prefill claim, no sub-2% performance claim, and no expansion into
Nodes 2.0/Vue or unsupported host geometry. LLM Text Preview is unchanged.

## Current refinement — 2026-12-10

This section supersedes the **visual design, sizing, speed presentation and
verification counts** in the historical implementation report below. The
existing dirty implementation was preserved; no Git mutation was performed.

### A. Visual implementation

The dark three-line debugging footer is replaced by an integrated two-row canvas
status area: native node background, a faint inset separator, static vector state
indicator, 14 px stage text, 17 px semibold monospaced metric values and muted
12 px units. Insets are 14 px; row baselines are 29 px apart, leaving readable
space between the heading and numerical metrics. No nested fill, border, emoji,
new dependency, global canvas patch or global CSS was added.

The installed **ComfyUI 0.45.6 / frontend 1.58.5**, Chrome at DPR 1, distinguishes
durable `size` from `renderingSize`. A node-instance getter adds a stable 72 px
drawing area only after an execution snapshot. The non-serializing custom widget
itself occupies zero layout height (`computeSize` -4 cancels the native 4 px gap).
Native node drawing, bounds, collapse and resizing use the rendering dimensions;
workflow/API/draft serialization still reads the unmodified durable dimensions.
Other Generate widgets and sockets retain their layout and behavior.

An idle node is **460 × 422** with no status panel; active and terminal drawing
bounds are **460 × 494**, without changing saved size. Waiting omits the empty
metrics but retains the same runtime height to avoid stage-by-stage relayout.
Manual 460 × 560 sizing remained exactly unchanged throughout execution, with
460 × 632 runtime drawing. Collapsed nodes do not draw the status area.

### B. Actual before/after and visual acceptance

Equivalent-width/zoom comparison, using the original installed-browser capture:

- Before: `artifacts/execution-status-completed.png` — width 460, zoom 90%.
- After: `artifacts/status-redesign-comparison-90.png` — width 460, zoom 90%.

The redesigned component materially increases text size and breathing room,
aligns the metrics at opposite edges, removes the competing dark rectangle and
unconditional diagnostic row, and differentiates numbers from units. Full-node
screenshots show the surrounding sockets, prompt editors and existing controls.

| Required state | Actual installed-browser evidence |
| --- | --- |
| Before execution / complete node | `artifacts/status-redesign-idle-full.png` |
| Waiting | `artifacts/status-redesign-waiting-full.png` |
| Reasoning | `artifacts/status-redesign-reasoning-canvas.png` |
| Response | `artifacts/status-redesign-response-canvas.png` |
| Tool execution | `artifacts/status-redesign-tool-canvas.png` |
| Context compaction | `artifacts/status-redesign-compaction-canvas.png` |
| JSON repair | `artifacts/status-redesign-repair-canvas.png` |
| Successful completion / complete node | `artifacts/status-redesign-completed-full.png` |
| Failure | `artifacts/status-redesign-failed-canvas.png` |
| Cancellation | `artifacts/status-redesign-cancelled-canvas.png` |
| Narrow node, width 280 | `artifacts/status-redesign-narrow-full.png` |
| Native light palette | `artifacts/status-redesign-light-full.png` |

These captures use normal **100% canvas zoom**, except the explicitly named
90% comparison. `*-full.png` files are viewport screenshots including DOM editors.
`*-canvas.png` files are synchronous, unmodified captures of the actual full
native canvas at real queue events; the DOM editors are separate layers and
therefore absent from those images. This captures short-lived application stages
without reconstructing or simulating their rendering. Event/size/zoom metadata:
`artifacts/status-redesign-frame-metadata.json`.

Initial modal-obscured viewport captures are **not acceptance evidence**. They
were replaced by the unobscured files listed above. All listed images were
inspected for alignment, overlap, clipping, spacing and theme legibility.

### C. Metric presentation

- Reported counts use grouping (`103,521 tokens`); estimates retain `~`.
- Values and units are separately drawn; presentation rounding never changes
  event accounting or stored measurement precision.
- Missing token usage falls back to cumulative `characters`. Partial reported
  token sums also use the complete character count rather than implying a full
  token total.
- Unavailable speed and zero-character pre-generation counters are omitted.
- Current speed appears only during actual generation and expires after one
  second. Application-only stages retain known cumulative counts but no speed.
- Successful completion uses explicit `final_generation_speed` only. It never
  divides tokens by total execution time. Terminal elapsed time is omitted,
  avoiding duplicated native timing; active elapsed time remains visible.
- Ordinary direct-request diagnostics are gone. Tool names appear in the
  heading; agent iteration is subordinate on the second row when speed does not
  take priority. Repair attempts remain concise in the heading.
- Measured text widths determine truncation and omission, not font shrinking.
  Stage and count take precedence over speed and context. Tests include
  estimates, single digits, six-digit counts, decimal speed, long tool names,
  large iteration numbers and widths 240–700.

### D. Narrow backend correction and preservation

Only the already existing `RunStats.render()` generation-window throughput was
exposed, unrounded, through `Reporter.final_speed()`. It is attached to the
existing terminal snapshot as optional `final_generation_speed`. Missing timing
or usage remains unavailable; completed reporters ignore later updates.

No provider request, tokenizer, polling, event stream or extra event was added.
Existing stats output formatting and accounting are unchanged. Execution/client
identity, ordering, routing, throttling, cancellation and provider behavior were
not redesigned. The installed HTTP acceptance again passed cross-client
isolation, cache, headless execution, repair and six-turn compaction.
LLM Text Preview source is unchanged.

### E. Runtime and performance

Production retains the existing shared 1 Hz elapsed redraw timer and approximately
4 Hz backend metric cadence. There is no animation loop, extra frontend timer,
DOM reconstruction or per-metric node resize. The test-only synchronous capture
hook deliberately draws at event receipt; it is not production update behavior.

A detached native Canvas2D microbenchmark ran 10,000 redesigned draws, with a
median **0.0579 ms/draw** across five batches (0.0252–0.0665 ms/draw). This is a
renderer microbenchmark, **not** an end-to-end inference comparison or a claim of
zero overhead: `artifacts/status-redesign-render-performance.json`.

Shared listeners/timers stop on terminal states or removal as appropriate.
Removal/re-addition reuses one widget, getter and lifecycle installation, without
stacking height. Unit tests and installed-browser reattachment confirm this:
`artifacts/status-redesign-reattachment.json`.

### F. Workflow and automatic-draft safety

Actual automatic drafts in an isolated Chrome context, with a loopback-only
temporary-user host:

| Cumulative executions | Workflow bytes | API prompt bytes | Active draft bytes | Saved Generate size | Execution dirty notifications |
| ---: | ---: | ---: | ---: | --- | ---: |
| Before | 4,339 | 714 | 5,122 | 460 × 422 | 0 |
| 1 | 4,339 | 714 | 5,122 | 460 × 422 | 0 |
| 5 | 4,339 | 714 | 5,122 | 460 × 422 | 0 |
| 10 | 4,339 | 714 | 5,122 | 460 × 422 | 0 |
| 20 | 4,339 | 714 | 5,122 | 460 × 422 | 0 |

Forty-four during/after/checkpoint snapshots matched workflow, API and draft
contents **exactly**, not only byte counts. The matrix mixes direct, agent,
repair, failure and cancellation. Runtime identities, counters, speed (including
the new final speed), stages and presentation geometry were absent.

Refresh restored the same graph identity, local prompt, single runtime widget,
460 × 422 saved and idle drawing dimensions, with no stale status. After later
deliberate viewport changes the restored draft was 5,120 bytes: the only
differences were user zoom 0.9 → 1 and native `updatedAt`, not execution data.
No user browser storage was cleared or modified.

Evidence: `artifacts/status-redesign-draft-checkpoints.json`,
`artifacts/status-redesign-serialization-equality.json`,
`artifacts/status-redesign-browser.json`,
`artifacts/status-redesign-draft-restored.json`,
`artifacts/status-redesign-restored-draft-diff.json`.

Installed-browser checks additionally cover native workflow-tab switching with
the same node ID (`status-redesign-tab-isolation.json`), duplication, manual
resizing and collapse (`status-redesign-size-duplicate-collapse.json`). A cached
native Run produced no custom events and returned to idle rendering dimensions,
not fabricated metrics (`status-redesign-cache.json`). These files are under
`artifacts/`.
The existing prompt editor was also filled through Chrome and executed using
the actual native Run toolbar button; completion retained exactly one status
widget (`artifacts/status-redesign-native-controls.json`).

### G. Regression and independent review

- Baseline: **604 Python tests, one opt-in skip; 77 frontend tests passed**.
- Full Python: **605 run, 604 passed, one opt-in credential-store skip**.
- Full frontend: **83 passed**, including all existing routing/accounting
  assertions and new presentation/reattachment cases.
- Focused reporter/statistics: **43 passed**.
- Installed HTTP: **seven principal scenarios**, cross-client isolation,
  cached/headless execution and six compaction turns passed.
- Python compilation, **16 frontend source syntax checks** and whitespace
  checks passed.

Commands:

```text
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe -m unittest discover -s tests -q
node --test tests/*.cjs
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe -m unittest tests.test_execution_events tests.test_stats -q
C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe tests/check_execution_status_http.py --base http://127.0.0.1:8198 --artifact artifacts/status-redesign-http.json
```

The default system Python lacks project dependencies; regressions use the
existing ComfyUI virtual environment. No dependencies were installed.

Independent review found **R-001**, instance re-registration stacking geometry and
widgets. A WeakSet-backed reusable installation, `onAdded` reactivation and a
three-cycle regression resolved it. Final functional/visual recheck is recorded
as **pass, no findings**. The independent reviewer inspected the unobscured
dark/light/narrow full-node images, equivalent-scale comparison and all seven
native-canvas stage captures. No unresolved functional or visual defects remain
in that review. The final full Python run subsequently passed unchanged counts.

### H. Changed files and limits

This refinement changes only:

- `web/modules/execution-status.mjs`
- `core/stats.py`
- `core/execution_events.py`
- `tests/test_execution_status_ui.cjs`
- `tests/test_execution_events.py`
- `tests/fixtures/execution_status_browser.js`
- `docs/development/execution-status-report.md`

Evidence and small extraction/check scripts are ignored under `artifacts/`.
All other pre-existing modifications remain untouched. No commit, push, reset,
staging, core modification, new dependency or persistent service was introduced.

Qualification is for the installed canvas frontend and native light/dark
palettes. A host without the native `renderingSize` getter intentionally skips
the status feature rather than changing persistent geometry. Nodes 2.0/Vue,
other frontend versions, arbitrary third-party palettes and subgraph routing
are not certified. Backend execution is unaffected by that UI compatibility
guard. No real external provider was contacted for this visual refinement.

---

## Historical implementation qualification (before visual refinement)

The following original report is retained for its backend and earlier
qualification evidence. Its 48 px footer design and associated sizing/test
counts are superseded above.

## A. Overall result

Implemented the targeted LLM Generate enhancement, with independent review
passed after corrections. All twelve public nodes, Generate's input contract and
four ordered STRING outputs remain unchanged. No dependencies were added.
LLM Text Preview source is unchanged and remains final-result-only.

- Full Python regression: **604 run, 603 passed, one opt-in credential-store skip**.
- Full frontend regression: **77 passed**.
- Installed executor: **26 scenarios / 33 mock generation requests passed**.
- Existing installed HTTP: **31 queues / 61 requests**, plus **63 capability
  scenarios** across images, JSON and all nine registration/protocol pairs.
- Dedicated live HTTP: **seven principal scenarios**, six-turn compaction,
  cache, headless and actual two-client queue isolation passed.
- Installed Chrome rendering, actual automatic drafts, tabs, duplication,
  resizing, multiple nodes and two isolated browser clients were exercised.
- User-specified Strata: **five real scenarios passed**, including direct
  documents and CPU RAG.

Qualification limit: real throughput variability does **not** establish a
sub-2% inference-performance regression bound. This is explicitly not a claim of
zero overhead or tokenizer-independent token accuracy.

## B. Frontend design and captures

One native read-only, non-serializing custom-widget footer, fixed at 48 pixels,
is inside Generate's bounds. Its three compact rows show stage/elapsed,
request/agent/tool/purpose metadata, and count/speed. Theme colors are read from
the existing ComfyUI variables. Idle displays “Ready”; terminal states retain a
summary. No execution-dependent resizing occurs.

The fixed minimal row is established by normal layout on creation/configuration.
A pre-feature 460 × 422 node became 460 × 474 once at load, then retained exactly
the same serialization and geometry through execution. This initial layout
change is distinct from execution-induced workflow growth.

Actual installed-renderer captures:

| Activity | Evidence |
| --- | --- |
| Waiting | `artifacts/execution-status-waiting.png` |
| Reasoning | `artifacts/execution-status-reasoning.png` |
| Response and measured synthetic speed | `artifacts/execution-status-response.png` |
| Authorized `inspect_workflow` execution | `artifacts/execution-status-tool.png` |
| JSON repair purpose / attempt | `artifacts/execution-status-repair.png` |
| Completion | `artifacts/execution-status-completed.png` |
| Failure / cancellation | `artifacts/execution-status-failed.png`, `artifacts/execution-status-cancelled.png` |
| Light theme | `artifacts/execution-status-light.png` |
| Real Strata streaming / completion | `artifacts/execution-status-real-streaming.png`, `artifacts/execution-status-real-completed.png` |

The tool capture is the actual native canvas captured synchronously at the
tool event, before the deliberately short tool finishes. It is not a simulated
or reconstructed display; DOM editor overlays are absent from a canvas-only
capture. Other images are browser viewport screenshots.

## C. Event architecture

`core/execution_events.py` owns the version-1 `llmclient-execution` contract.
Generate owns one task-local reporter around its entire execute contract,
including configuration and memory persistence.

Every snapshot carries prompt, node, UUID execution identity, monotonic
`execution_started_ms`, sequence, stage and elapsed milliseconds; request number,
request purpose, optional iteration/limit/tool/repair metadata; cumulative
generated characters and nullable reported tokens with provenance; and nullable
current speed with provenance.

Installed host inspection established:

- `comfy_execution.utils.get_executing_context()` provides task-local prompt and
  node identity.
- The matching running prompt-queue item provides client ownership. It is
  captured once; mutable `PromptServer.client_id` is not used.
- Missing ownership means no delivery, never a broadcast.
- Installed `send_sync` schedules into an unbounded host queue. The reporter
  instead uses targeted `send_json` on the host loop with one in-flight send,
  one coalesced latest snapshot and a bounded send timeout.

Events contain metadata only. They do not carry prompts, response/reasoning
text, tool arguments/results, documents, image payloads, credentials or raw
provider errors.

The frontend captures node/graph instances before `graphToPrompt` resolves,
binds returned prompt IDs, uses actual execution-start ordering rather than
submission order, rejects retired/out-of-order executions and unknown versions,
and handles coalesced first snapshots of repeated list executions.
Shared listeners and a shared elapsed timer are released when no relevant
nodes remain. Disconnect/stale states stop claiming activity.

## D. Token accounting

Existing stream consumers and `RunStats` normalized usage are reused.
Completion tokens—not input or total billed tokens—are accumulated. A single
active contribution plus constant-size completed aggregates prevents repeated
request-history scans or response duplication.

Final reported usage replaces the active provisional contribution. Ordinary
generation, tool calls, compaction, native finalization, repair and transport
fallback requests belong to the same cumulative execution. Interrupted known
contributions are retained. Missing request usage keeps the execution partially
measured rather than producing a fabricated exact total.

No reliable inexpensive local output tokenizer exists in the current project:
the context planner's characters-per-token heuristic is not repurposed.
Characters are therefore the truthful live fallback. They include exposed
reasoning, response and native function name/argument fragments, not inputs or
tool results. Hidden reasoning is not inferred. The frontend can label
estimated values, but this backend does not manufacture token estimates.

Final `stats` rendering fields and semantics remain unchanged. Live character
counts are an additional measurement category, not competing final statistics.

## E. Timing and speed

Backend elapsed time uses a monotonic clock; the browser interpolates between
snapshots, including provider waiting. Terminal states stop the timer.

Current speed requires sufficient incremental reported completion counts and a
generation-phase timing sample. It excludes preparation, provider waiting before
content, application work, tool/retrieval/validation time and idle between
requests. It is local **token-arrival throughput**, not an assertion about
provider-internal decoding. Short network/buffering pauses cannot be identified
independently. Gaps over one second reset the sample; stale frontend speed clears
after one second. No final-only usage is divided by a guessed decode window to
invent a live speed.

On the observed Strata streams, usage arrived at the end. Live characters and
speed “—” were correct; final reported token counts reconciled after usage
arrived. Existing final stats still contained its documented throughput.

## F. Execution integration

Stages follow actual preparation, images, documents, counting, summary
generation, provider wait, exposed reasoning/answer/tool fragments, authorized
tool dispatch, retrieval, native finalization and JSON validation/repair.
Request-purpose metadata survives streaming stage changes.

Direct execution still avoids an agent loop or tool-registry construction.
Instrumentation makes no extra model or count requests. The existing
character-length versus token-limit progress callback was removed; normal host
node/workflow execution lifecycle remains intact.

The installed paced fixture exercised repair, compaction and native finalization
with live events. Existing full regressions and capability fixtures retained all
nine registration/protocol combinations, image batches, strict JSON, permission
and cancellation contracts. Failure/cancellation reporting rethrows original
execution failures; safe terminal categories are sent instead of raw errors.

## G. Performance

### Synthetic loopback SSE

`tests/benchmark_execution_status.py --duration 5 --repeats 3` ran 30 transport
trials through the existing stream consumer, with and without a reporter:

| Simulated tokens/s | Baseline median seconds | Enabled median seconds | Wall-time difference |
| ---: | ---: | ---: | ---: |
| 20 | 5.01865 | 5.02769 | +0.180% |
| 80 | 5.02091 | 5.02528 | +0.087% |
| 150 | 5.01951 | 5.02237 | +0.057% |
| 250 | 5.01753 | 5.01875 | +0.024% |

Normal metric snapshots peaked at **3.79 Hz**, excluding transitions/terminal
events. Average serialized snapshots were approximately **505–515 bytes**.
Normal enabled CPU medians over five-second trials were 0.0156 / 0.1406 /
0.4063 / 0.3906 seconds, versus baseline 0.0313 / 0.1406 / 0.2500 / 0.3594.
Coarse CPU timing and run-to-run noise prevent treating negative differences as
an improvement or these small samples as precise CPU qualification.

The deliberately unpaced stress tests exposed nonzero hot-path cost:

- 10,000 chunks: 1.395 → 1.608 seconds; traced peak 507,996 → 513,316 bytes.
- 100,000 chunks: 14.413 → 15.846 seconds; CPU 14.0625 → 15.3438 seconds;
  traced peak 1,030,033 → 1,044,891 bytes.

That extreme stream is far above the tested inference rates; the additional
CPU at 100,000 chunks is roughly 12.8 microseconds per chunk in this instrumented
benchmark. It is not zero overhead. Inspection and deterministic tests verify
constant-size feature state; traced transport peaks include existing response
strings and buffers and are not a pure feature-memory measurement. A slow sink
and a disconnected sink both stayed at **one** maximum in-flight send. No
feature-owned event queue accumulated with output length.

### Actual Strata

Eight real transport requests (four baseline/four enabled, alternating order),
each with 768 reported completion tokens and the same request-payload hash:

| Measurement | Baseline | Enabled |
| --- | ---: | ---: |
| Provider decode TPS median | 264.41 | 270.26 |
| Provider decode TPS range | 219.59–288.92 | 246.85–287.66 |
| Provider decode TPS standard deviation | 31.48 | 21.74 |
| Local statistics TPS median | 265.16 | 270.83 |
| Total duration range | 2.69–21.22 s | 2.70–59.02 s |

Provider timing metadata and local statistics differed by less than about 0.4%
in these runs. This is timing reconciliation, not independent tokenizer
certification. Large provider-wait and decode variation prevents resolving a
2% instrumentation effect. The benchmark uses a bounded local delivery sink,
not the complete rendered browser pipeline; no full-system sub-2% claim is made.

Detailed measurements: `artifacts/execution-status-performance.json` and
`artifacts/execution-status-real-performance.json`.

## H. Serialization and automatic drafts

Actual automatic drafts in an isolated Chrome context—not a synthetic serializer:

| Cumulative executions | Workflow bytes | API prompt bytes | Active draft bytes | Execution dirty notifications |
| ---: | ---: | ---: | ---: | ---: |
| Before | 4,341 | 714 | 5,122 | 0 |
| 1 | 4,341 | 714 | 5,122 | 0 |
| 5 | 4,341 | 714 | 5,122 | 0 |
| 10 | 4,341 | 714 | 5,122 | 0 |
| 20 | 4,341 | 714 | 5,122 | 0 |

Measurements include before/during/after serialization and direct, agent,
repair, failure and cancellation. Both widget serialization flags are false;
runtime metrics/identities were absent from workflow, API prompt and draft.
Refresh restored the same native draft identity, local prompt and 460 × 474
geometry, with “Ready” rather than stale execution data.

No user browser data was cleared. Separate named isolated browser contexts and
temporary host user/cache directories were used.

Evidence: `artifacts/execution-status-browser.json`,
`artifacts/execution-status-restored.json`,
`artifacts/execution-status-legacy-layout.json`.

## I. Verification and real-provider evidence

Commands are in `docs/development/testing.md`. Final full regressions,
Python syntax compilation, all 16 frontend source syntax checks, and
`git diff --check` passed. Windows line-ending warnings were informational.

Dedicated HTTP evidence: `artifacts/execution-status-http.json`.
Rendered isolation evidence: `artifacts/execution-status-tabs.json`,
`artifacts/execution-status-multiple-nodes.json`,
`artifacts/execution-status-browser-client-isolation.json`. The last check used
two actual isolated browser contexts with distinct clients and the same numeric
Generate ID; the uninvolved client received zero custom status events.

Strata `http://100.84.76.75:18086/v1`, model
`qwen4-35b-a3b-ud-q6_k_xl-ple-bf16`, was reached using existing API-key resolution.
No key was printed or changed. Latest real queue results:

| Scenario | Generation requests | Final reported generated tokens |
| --- | ---: | ---: |
| Direct | 1 | 170 |
| Reasoning + response | 1 | 500 |
| Agent / workflow-inspection tool | 2 | 65 |
| Direct document reference | 1 | 18 |
| CPU RAG / document search | 2 | 48 |

Direct documents and RAG retained the synthetic reference fact. RAG used the
already installed `all-MiniLM-L6-v2` locally, with no downloads. Real event
sequences included reasoning, tool-call generation, authorized tool execution
and retrieval. Final output, reasoning, session and stats were checked.
Evidence: `artifacts/execution-status-real.json`.

Not certified: other real provider implementations, every possible deployment,
provider-internal hidden reasoning accuracy, a sub-2% real-inference regression
bound, or composite/subgraph frontend node routing. Unsupported routing does not
affect backend execution; no numeric-ID-only fallback is used.

## J. Independent review

Initial review found four concrete defects:

1. Footer drawn outside node bounds — replaced with fixed native in-node widget.
2. Coalesced start could hide repeated executions — added monotonic execution
   start identity to every snapshot and ordered replacement.
3. Stale speed — sample reset/expiry and explicit local-arrival timing semantics.
4. Chunk-type alternation bypassed throttling — chunk-derived phase changes now
   share the bounded cadence after initial generation activity.

Focused regressions were added. Named-finding recheck returned **pass, no
findings**. Review distinguished one-time footer layout from execution growth
and indistinguishable within-stream buffering from idle between requests.
The requested pre-feature-load check subsequently passed as recorded above.

## K. Files and preservation

New production files: `core/execution_events.py`,
`web/modules/execution-status.mjs`.

Modified production integration: `nodes/generate.py`,
`core/generation/preparation.py`, `core/generation/direct.py`,
`core/generation/agent.py`, `core/agent/engine.py`, `core/stats.py`,
`providers/client.py`, `tools/registry.py`, `web/register.mjs`,
`web/nodes/layouts.mjs`.

New tests/qualification: `tests/test_execution_events.py`,
`tests/test_execution_status_ui.cjs`, `tests/execution_status_fixture.py`,
`tests/check_execution_status_http.py`, `tests/check_real_execution_status.py`,
`tests/benchmark_execution_status.py`,
`tests/fixtures/execution_status_browser.js`.

Updated tests/fixtures: `tests/test_timeouts.py`,
`tests/test_ui_registration.cjs`, `tests/test_file_host_compat.py`,
`tests/run_workflow_http.py`, `tests/run_workflow_host.py`,
`tests/check_workflow_http.py`, `tests/check_capabilities_http.py`.
Required-input fixture corrections preserve existing assertions and contracts.

Documentation: `README.md`, `docs/nodes.md`, `docs/execution-status.md`,
`docs/development/architecture.md`, `docs/development/testing.md`, this report.

No removed files, dependency changes, ComfyUI-core changes, third-party-node
changes, new production servers, monitoring services or persistent feature
runtime files. Test-only host/processes and temporary data are separate from the
production feature. Runtime evidence is retained under ignored `artifacts/`.
Initial worktree was clean; no unrelated work was discarded. No commit, stage,
push, reset or other Git mutation was performed.
