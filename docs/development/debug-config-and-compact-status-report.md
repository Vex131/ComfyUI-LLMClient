# Debug Config and compact execution status

Date: 2026-12-13. **Implemented; automated/replay and bounded installed-host
qualification pass. Live throughput attribution remains inconclusive, and two
monitoring-disabled structural-boundary checks remain unverified.** This report distinguishes
synthetic evidence from live observations. No automatic host/provider restart,
cache clearing, inference-server reconfiguration, staging or commit is authorized.

Historical qualification below used the former approximately 250 ms refresh.
The subsequent [interval and retry update](live-stats-interval-and-retry-report.md)
adds a one-second default and an appended `live_stats_interval` field; historical
six-field schemas, event counts and timings below are not current defaults.

## 1. Implementation summary

The existing unified Generate, session, memory and provider architecture is
retained. The task moves optional diagnostics into a reusable typed Debug Config
and combines context/request-cache metrics in the existing status renderer.
Backend/frontend implementation is complete; independent code review and named
rechecks pass. No installation or generation-engine redesign was
introduced.

## 2. Confirmed rendering defect

An active Agent iteration draws its detail with `textAlign="right"`. The old
standalone cache block subsequently draws its heading at x=14 without restoring
left alignment. Real Chrome Canvas2D instrumentation recorded
`Prompt cache · request 2` at x=14 with right alignment; thus its text extends
outside the left node edge. See `artifacts/compact-debug-before-reproduction.json`.
This is a targeted synthetic active-state reproduction in the installed browser,
not an active-inference correction qualification.

The frontend owner also ran a failing regression before correction:
`'right' !== 'left'`; explicitly initializing cache-section alignment/baseline made
the initial 37 renderer tests pass. Final automated and active-inference evidence
are recorded below.

## 3. Rendering correction

The renderer explicitly initializes alignment/baseline for independent metric
sections, font/style for each label/value, and its local alpha inside one balanced
save/restore boundary. It retains the host transform and clips to its own runtime
panel. Independent review passes. Actual Direct and multi-request Agent reasoning
screenshots and native draw-call records show context/cache labels left-aligned,
without the old left-edge leak. Active resizing to 300px and changing canvas
zoom to 90% retained readable metrics.

## 4. Compact layout

Target: phase/elapsed; one context/cached/new metrics section; request cache-hit
row; generated count and speed/iteration; final divider and Live stats.
The implementation retains the context-capacity bar only and removes the
prompt-cache bar, standalone cache diagnostics and continuation line.
Current-event cache fields reserve a 130px panel, compared with the old 210px
expanded block; legacy events without cache fields use 110px and disabled
terminal summaries 40px. Saved node geometry is unchanged. Pending-to-measured
values do not change height. The screenshot gallery in section 17 records the
actual compact footprint.

## 5. Cache validation

Required: derive compatible measured percentages from valid counts, never round
a partial hit to 100%, suppress contradictory/malformed claims, retain unknowns
and reset current-request metrics at request boundaries. Frontend regressions
cover near-total partial hits, unknowns, contradictory values, pending requests,
phases, narrow/wide nodes, capacity bars and balanced canvas state.
Final-host Agent events show every new request starting with null cache counts
and percentage, not a stale prior request's confirmed measurements. Final request
3 reported 12,287 cached / 890 new / 93.2458% while aggregate stats reported
51.4%; these intentionally different scopes are not conflated.

## 6. Standard stats output

The internal `Cache continuity: ...` line is removed independently of Debug Config.
Input, Output, Reasoning, Cache Read and Total must retain established aggregate
semantics. Context is the latest completed non-compaction request input/fallback,
not aggregate execution input or live input-plus-output occupancy. Steps excludes
compaction requests; aggregate usage includes them.

Actual final-host Agent output (no raw continuation line):

```text
Context:    13,177 / 262,144
Steps:      3
Input:      12,873
Output:     1,396
Reasoning:  958
Cache Read: 13,627
Cache Rate: 51.4%
Total:      28,854

TPS:        107.1 tok/s
PP:         2450.1 tok/s
TTFT:       1.59 s
Run Time:   00:00:27
```

## 7. Debug Config contract

`LLMDebugConfig`, display **LLM Debug Config**, category **LLM Client**, output
`debug: LLM_DEBUG_CONFIG`; optional Generate input `debug`.
Fields: `console_logs=true`, `log_level=INFO` (INFO/DEBUG),
`request_diagnostics=false`, `cache_diagnostics=false`,
`performance_profiling=false`, `effective_prompt_trace=false`.
Validation and reporter initialization occur before generation. The config is
not session state, signed continuation metadata or provider request data.

## 8. Default behavior

No config: Live stats ON by default; routine logs and advanced diagnostics OFF.
Live OFF plus no config retains terminal notification/final stats and the
minimal-overhead path. Connected default config restores routine lifecycle logs.
Master console logging OFF suppresses optional diagnostic collection/emission.
Errors and critical security/data-integrity warnings remain independent.

## 9. Logging implementation

The existing reporter owns verbosity. Explicit DEBUG constructs a DEBUG record
and delivers it through the existing handler chain without changing logger levels,
bypassing logger/handler level thresholds only for that opted-in record. Handler
filters still apply and may suppress it; there is no INFO fallback or guarantee
against arbitrary host filters. Actual installed-host DEBUG delivery was observed.
Routine lifecycle, final accounting and memory commit
messages remain separate from advanced categories. Periodic progress is bounded
to once per ten seconds on existing stream updates. No per-token console loop,
new background thread or global logging configuration is introduced.
The 4,096-token installed run emitted three progress lines at approximately
10-second spacing. Final-host cancellation logged cancelled, not completed, and
emitted its bounded profile. A no-Debug invalid-schema execution retained its
genuine error with no routine lifecycle lines.

## 10. Request and cache diagnostics

The shared outbound provider boundary observes each actual attempt, including
compatibility retry transformations; request-purpose metadata comes from the
existing execution reporter for Direct, Agent, compaction, repair and finalization.
Cache diagnostics translate internal identifiers into compatibility explanations.
The privacy boundary is metadata only, no complete bodies,
credential-bearing URLs, tool payloads, images or historical conversation content.
Multi-request boundary uncertainty is not proof of physical cache loss.
Installed verification exposed and corrected reason-only changes being
deduplicated by status alone. Diagnostic deduplication now uses `(status, reason)`,
and significant incompatibility warnings remain in routine logging even when
detailed cache diagnostics are OFF. Actual final-host examples:

```text
Agent inference boundary cannot be verified as one completed request.
This is not evidence of physical cache loss.
Multiple provider requests prevent verification of one completed inference boundary.
This is not evidence of physical cache loss.
```

## 11. Profiling methodology

Profiling aggregates session pack/unpack, instruction resolution, context
preparation, request construction, existing request-size-validation serialization,
stream processing, live dispatch, logging, and persistent memory JSON/digest
operations. Provider prompt/decode timings are included only when reported.
**Wire JSON serialization and browser processing remain unmeasured**, explicitly
listed as unavailable rather than zero. CPU, client elapsed, network waiting,
provider timings and total execution must remain separately labeled; nested
measurements cannot be summed as independent overhead. Thread CPU can include
other coroutines on that thread and is labeled accordingly, not attributed as
isolated execution computation. Bounded aggregates only,
no per-chunk sample history. Disabled profiling must avoid profiling-only work.
Profiling adds its own overhead and does not measure browser rendering or prove
causal inference throughput loss.

Actual final-host Agent profile (elapsed, overlapping/nested stages):
context preparation 0.662ms; request-size-validation serialization 0.746ms;
stream processing 94.584ms; live dispatch 24.585ms; logging 3.702ms; session pack
0.362ms; total execution 27,410.921ms. Provider-reported prompt/decode totals were
5,254.1ms/22,005.1ms. These are not independent overhead terms to add.
See `artifacts/debug-config-console-evidence.json` for selected correlated values.

## 12. Effective instruction tracing

The transport observes the actual leading outbound system representation after
compatibility transforms, without altering it. Known custom/operational/protocol
components label provenance; unchanged instruction digests suppress duplicate
traces. Output is bounded to 2,048 characters plus a truncation marker. Data
wrappers, schema/tool-description values, references and resolved credential
material are redacted. Explicit opt-in can expose confidential system instructions to local
logs. It must exclude user/history/generated/reasoning/tool/document/image data,
known credentials, and frontend status events. No separate trace file is created.
Pattern redaction cannot guarantee recognition of every unmarked secret embedded
in custom instruction prose; users must treat enabling this feature as sensitive.

## 13. Workflow/API migration

A prior installed Generate was serialized before frontend changes with a prompt
sentinel, Live stats OFF and Logs ON. Its exact legacy representation is in
`artifacts/compact-debug-before-reproduction.json`, for post-restart migration.
Old Logs values must be discarded without shifting inference widgets or links.
Obsolete named API `console_logs` is ignored, not a hidden functional switch.
No migration inserts Debug Config nodes. Example
`examples/generate-shared-debug-api.json` shares one config between independent
Generate histories.
Native Chrome configure, clone, ChangeTracker undo/redo, and a full page/workflow
reload preserved the legacy prompt sentinel, Live stats, current Debug Config
values and connected model/debug sockets. No Logs widget reappeared. The literal
legacy converted-input fixture additionally tests preservation of occupied saved
input positions offline. Native clipboard UI itself was not separately exercised.

## 14. Minimal-overhead execution

Disabled-path tests and identical-event replay pass. The required bypass includes:
intermediate events/estimators, optional formatting, profiler timers/accumulators,
prompt tracing and extra provider calls. Correctness accounting, context,
authorization, validation, signed sessions and memory remain active.

## 15. Automated regressions

Final-source frontend aggregate: **113 passed, zero failures**, 411.260ms:

```text
node --test tests/test_workflow_ui.cjs tests/test_vault_ui.cjs tests/test_unload_ui.cjs tests/test_ui_registration.cjs tests/test_text_preview_ui.cjs tests/test_structured_controls_ui.cjs tests/test_reasoning_ui.cjs tests/test_prompt_autogrow_ui.cjs tests/test_generate_ui.cjs tests/test_extract_ui.cjs tests/test_execution_status_ui.cjs tests/test_document_ui.cjs tests/test_connected_text_ui.cjs
```

Final post-installed-fix Python aggregate: **720 tests, OK, one opt-in skip**, 81.781s:
`C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe -m unittest discover -s tests -q`.
`compileall -q core nodes providers tools tests` and `git diff --check` passed
(line-ending notices only). The session-example unit check also passed.

## 16. Controlled replay

Standalone replay: **VALID_ISOLATED_REPLAY**, 12,000 identical chunks, virtual
240 seconds, nine rotated measured trials/configuration plus excluded warmups
and separate allocation trials. Artifact:
`artifacts/debug-config-monitoring-replay-reviewed.json`. The earlier
`debug-config-monitoring-replay.json` lacked representative prompt-redaction
work and is superseded for all-diagnostics qualification (R-002 below).

| Configuration | Median replay ms | Handler CPU ms | Events | Logs |
| --- | ---: | ---: | ---: | ---: |
| Live OFF, no Debug Config | 139.697 | 31.250 | 1 | 0 |
| Live ON, no Debug Config | 611.946 | 281.250 | 927 | 0 |
| Live OFF, routine INFO | 194.412 | 62.500 | 1 | 5 |
| Live ON, routine INFO | 598.104 | 281.250 | 927 | 5 |
| Live ON, DEBUG | 623.481 | 296.875 | 927 | 29 |
| Live ON, profiling | 741.194 | 421.875 | 927 | 6 |
| All diagnostics | 731.681 | 453.125 | 927 | 44 |

DEBUG emitted 24 periodic messages over the virtual schedule. Profiling adds
approximately 143.1ms median replay elapsed versus routine INFO in this synthetic
run; this is instrumentation cost, not inference throughput loss. Separate traced
allocation peaks span 35,358–3,499,092 bytes; the JSON retains per-mode peaks,
handler wall time, timing variability, formatting/I/O and profiler aggregates.
The WebSocket receiver itself retains bounded fixture evidence; allocation is
not an isolated production-reporter heap measurement. Windows callback CPU deltas
are quantized; high-resolution handler wall measurements are retained separately.
Synthetic replay does not certify a live throughput percentage or browser cost.
Each all-diagnostics trial now processes representative bounded system/schema,
file-wrapper and synthetic credential content: exactly two redacted instruction
traces across three requests (unchanged instructions deduplicate), zero private
fixture-marker leaks. The same outbound fixture is used for every configuration.
The subsequent cache-reason-only fix does not alter the standalone replay's
exercised path; the final full Python suite also reran and passed its shorter
three-trial, seven-configuration replay with the trace/redaction assertions.

## 17. Installed host and Chrome

Both mandatory restart requests used the actual question tool; the user confirmed
**Restarted — continue verification** each time. No process was automatically
stopped, restarted or relaunched. The second restart loaded the final diagnostic
reason/deduplication correction, confirmed by correlated native console output.

`http://127.0.0.1:8189/object_info` exposes the six-field typed Debug Config,
optional Generate debug input, no Generate console_logs field, and unchanged four
output sockets. Served frontend SHA-256 values match local files:
execution-status `fb9a2d1474fa25cb2843558c16fc36a3de0852123459245dacf816c297fd7afa`;
generate-layout `44ca03cab613b270757c25afb9cef98b3e2ebe07a2e1b4081b766cf09854e5bf`;
layouts `5c9da3643c3fc07773ba31437c0f9934370e40af19220d595729ff8325ca8000`.
Evidence: `artifacts/debug-config-installed-host.json`.

Chrome used an owned isolated context. Direct reasoning/response, active Agent
iterations 1–3, two completed read-only tools, current-request pending cache,
completion, cancellation, failure, narrow resizing, zoom changes, context capacity,
shared Debug Config and native reload/undo/redo/clone were exercised. Live OFF
produced one terminal event and retained final stats; failure with both optional
paths OFF produced one failed event without stale metrics. Cancellation was sent
only after checking that the sole running prompt was this test's own prompt.
No unrelated inference was interrupted.

Evidence: `debug-config-browser-{direct,disabled-and-agent,native-lifecycle,
reloaded,cancellation,failure}.json`, `debug-config-agent-final-host.json`, and
`debug-config-console-evidence.json` under `artifacts/`.
Existing third-party browser warnings/errors and expected restart disconnections
were observed, not silently repaired or attributed to this change.

Representative screenshots (actual inference, not synthetic render fixtures):

![Direct generation active](../../artifacts/debug-config-direct-in-progress.png)
![Agent reasoning on a later request](../../artifacts/debug-config-agent-iteration2-final.png)
![Completed generation](../../artifacts/debug-config-completed.png)
![Narrow node during generation](../../artifacts/debug-config-narrow-active.png)
![Live stats disabled](../../artifacts/debug-config-live-stats-disabled.png)
![Shared Debug Config and migrated legacy node](../../artifacts/debug-config-shared-and-legacy.png)
![Legacy workflow after full reload](../../artifacts/debug-config-legacy-workflow-reloaded.png)

Cleanup removed only the nine disposable nodes, retained the exact original
ten-node set, removed test-owned sessionStorage keys, checked the host queue idle
and closed only the owned Chrome tab. See `debug-config-browser-cleanup.json`.

## 18. Live inference and KV cache

Current connection discovery confirmed Strata, loaded
`qwen4-35b-a3b-ud-q6_k_xl-ple-bf16`, and 262,144 context capacity. The user
separately confirmed **Idle with sufficient resources** for the focused context
and sustained-output tests; capacity alone was not treated as resource approval.

- **Installed short/minimal:** 56 input / 126 output, Live OFF/no Debug, one
  terminal event, final stats retained. Routine inference messages were absent.
- **Installed sustained:** 85 input / 4,096 output, all diagnostics, 38.026s,
  existing generation-only speed 112.3 tok/s, three periodic DEBUG opportunities.
  This is a real browser run, not a causal configuration comparison.
- **Final installed Agent:** three requests, two successful read-only tools,
  2,354 cumulative output tokens including reasoning; final-request hit 93.2458%.
  Standard stats retain their aggregate 51.4% cache rate and no continuity line.
- **Long local-reporter benchmark:** one focused block at **32,742 actual input**
  and 512 output, seven valid trials (cold baseline plus six warm settings).
  Warm minimal 113.34 tok/s; live-only 108.37 tok/s (observed −4.38%).
  Warm cached/new input matched at 32,737/5, but generated output hashes differed.
  This is a local reporter sink, not the installed browser or typed-node lifecycle.
  No causal monitoring regression or 2% failure/success is inferred.
  Artifact `artifacts/debug-config-live-32k.json`; job
  `7d9f765c-2b0c-422a-894e-3a1e5fd35955`.
- **Final inherited-session comparison:** all seven diagnostic configurations
  retained four identical canonical messages, inherited effective custom
  instructions and valid continuation descriptors. Minimal measured
  4,882 cached / 21 new; other configurations measured 4,898 cached / 5 new.
  Five Live ON configurations have compatible-boundary evidence and conservative
  eligible-prefix reuse **99.89756%**, consistent with the historical baseline.
  Two Live OFF configurations deliberately omit structural telemetry; their
  structural-boundary assessment remains **UNVERIFIED**, not PASS or cache loss,
  despite the reported high reuse and identical canonical digest.
  Artifact `artifacts/debug-config-session-continuity-final.json`; job
  `4c535793-0d94-4399-914f-1aa1c8bf968e`.

Exact outbound equality across diagnostic configurations is independently covered
by actual local HTTP Direct/Agent fixtures. Live output-sequence differences
remain observational. The previous 2% certification is still **INCONCLUSIVE**.

## 19. Independent review

Independent read-only review identified:

- **R-001 (major):** `should_interrupt()` stream exits could log completed request
  outcomes. Direct/Agent paths now mark cancellation before finishing existing
  accounting; no-stats streams also report cancellation. A real local-HTTP
  regression covers both paths with and without stats and rejects completed logs.
- **R-002 (major):** the all-diagnostics replay used empty messages and therefore
  did not measure representative redaction. The corrected fixture and explicit
  trace/redaction/privacy assertions are described in section 16.
- **R-003 (installed discovery):** untranslated unavailable reasons and
  status-only deduplication hid a meaningful multi-request reason change.
  Human-readable explanations and pair-wise deduplication were added with a
  regression; routine significant incompatibility warnings were retained.
- **R-004 (minor report correction):** the draft incorrectly described an INFO
  fallback for filtered DEBUG records. Section 9 now describes actual DEBUG
  delivery and the remaining host-handler filter limitation; no code changed.

Independent named rechecks returned **pass, no findings** for R-001/R-002,
R-003 and R-004. Final full Python and frontend gates pass; the unchanged frontend's
113-test evidence was reused. R-003's final-host log confirms the newly loaded
backend explanation. Final independent evidence/report acceptance returned
**pass, no findings**, explicitly retaining the two unverified Live OFF structural
checks and inconclusive live-throughput attribution. Final compile, whitespace,
shared-example JSON validation and empty-index checks passed; no production source changed
after the final automated and installed-host qualification.

## 20. Remaining limitations/blockers

There are no known unresolved blocking code findings. Qualification is bounded:
wire JSON serialization and browser CPU/render cost are not measured by profiling;
thread CPU is not coroutine-isolated; redaction cannot identify every unmarked
custom-instruction secret. Clipboard UI and every cross-provider/device/theme
combination were not exhaustively requalified; deterministic fixtures cover the
unexercised rendering/migration phases, including compaction.
Arbitrary host logging-handler filters may suppress opted-in DEBUG records;
execution-local delivery bypasses thresholds, not filters, and has no INFO fallback.

Two Live OFF structural-boundary assessments remain unverified because monitoring
correctly withholds that evidence. Live throughput attribution remains
inconclusive, not a fresh 2% certification. Existing memory, authorization,
signed-transport and persistent-revision regressions pass; no new live persistent
memory matrix was required or run, and user sessions were not modified.
Artifacts/screenshots are local evidence under the existing ignored `artifacts/`
directory, not staged Git additions. No dependencies were installed; no staging,
commit, push, cache clear, inference-server reconfiguration or automatic restart
was performed.
