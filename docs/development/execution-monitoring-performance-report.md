# Execution monitoring refinement and performance qualification

Date: 2026-12-13. **Implementation verified; live performance qualification
is observational, not a ≤2% certification.** No ComfyUI/provider restart, cache clearing,
model configuration change, staging or commit is performed automatically.

This is historical qualification of the approximately 250 ms implementation.
Current console configuration lives in LLM Debug Config and periodic metrics
default to one second; see the
[interval and retry update](live-stats-interval-and-retry-report.md).

## 1. Executive summary

The existing Generate/session architecture is retained. Monitoring preferences
are execution-local and independent of conversation, persistent memory and
provider cache compatibility. Local implementation, regression, replay and
independent review evidence is recorded below; pending evidence is not a pass.

## 2. Headless logging correction

Headless streaming phase is now compared against the active request's phase,
not the once-per-execution `log_first` flag. Reasoning → response → tool call and
subsequent provider requests therefore remain observable after the first-token
lifecycle message. Unchanged phases do not call `stage` again. Existing browser
phase throttling is retained. Finalization, repair and compaction remain request
purposes separate from the streaming phase. RunStats retains per-request first
content timing independently of reporter lifecycle logging.

## 3. Updated cache statistics layout

A dedicated compact Prompt cache block separates the hit percentage/static bar,
cached input and newly evaluated input from logical context utilization.
Context/capacity, approximate markers, generated counts and generation speed
remain. Native monitoring controls follow the final divider, including before
the first execution and with live monitoring disabled. Installed visual
qualification uses real Chrome screenshots at 100% zoom, including a later
two-column readability correction and compact 40px monitoring-disabled summary.

## 4. Cache-accounting semantics

Cache fields are current/latest **request** measurements, not aggregate execution
input or logical current context. Request labels distinguish multi-request
executions. The continuation line describes the extension's tracked boundary,
not physical cache availability. Unavailable continuation tracking can coexist
with measured prompt-cache hits. Unknown measurements are not fabricated zeroes;
malformed/contradictory data is suppressed. MoE expert caching is not used.

Eligible inherited-prefix reuse has its own denominator and requires compatible
boundary evidence; it cannot be inferred from a cache-hit percentage alone.

## 5. Monitoring controls

`live_stats` and `console_logs` are optional, socketless Boolean API inputs,
defaulting to true. They are per Generate node, not process-global settings.

| Live stats | Logs | Execution monitoring |
| --- | --- | --- |
| ON | ON | Canvas and routine inference logs |
| ON | OFF | Canvas only; genuine errors retained |
| OFF | ON | Lifecycle/progress logs; terminal canvas summary only |
| OFF | OFF | Minimal monitoring; terminal summary and final stats retained |

Backend values are captured for the queued execution. Local changes do not
reconfigure an already-running backend; the next queued execution uses them.

## 6. Preference persistence and migration

The frontend uses named values and layout version 3, with explicit support for
previous version-2 positional layouts and converted widgets. Existing inference
fields and connected sockets are not shifted to accommodate new preferences.
Old API workflows may omit both options; optional schema inputs preserve this
contract. Native widget edits retain the host's graph-edit lifecycle.

## 7. Minimal-overhead execution path

Both OFF bypasses nonterminal reporter calls and streaming presentation work.
The small reporter remains for targeted terminal identity/error handling, not
generation accounting. No second generation pipeline is introduced.
Live OFF skips intermediate snapshots, estimator creation/feeding, presentation
context/speed/timing work and status delivery. Logs OFF skips routine message
formatting, lifecycle/cache diagnostics, DEBUG progress and logging-only tool
duration measurement. No process-global logger level changes implement these
preferences; benchmark-only level changes occur in their own process.

Required provider response processing, normalized usage, context estimates and
anchors, compaction/overflow checks, signed transport, canonical history,
validation, authorization, memory decisions and final `stats` remain active.

## 8. Disabled monitoring verification

Offline tests cover all four combinations, concurrent context-variable
isolation, targeted terminal events, retained final stats, identical repair
request payloads, no live estimator with Live OFF, errors with Logs OFF and
skipped logging-only tool timing. The controlled replay validates one terminal
event for Live OFF and zero routine messages for Logs OFF.

Installed-host traffic/log evidence confirms the same distinction (section 10).

## 9. Automated regression results

Initial complete aggregate: 700 Python tests, one opt-in skip, one failure:
the host rejected old API inputs because the new preferences were initially
required. Corrected to optional inputs with true defaults; the original host
validation test passes unchanged. Initial frontend aggregate: 100 passed, one
obsolete layout-version assertion; updated that assertion to the documented v3
migration while preserving named-value checks.

Focused integration correction gate: 14 Python tests passed; focused structured
controls: 3 frontend tests passed. Complete aggregates then passed: **700 Python
tests, one opt-in skip (69.404s), 103 frontend tests**. Additional installed-browser
corrections and token-target calibration have focused tests; their final
aggregate is recorded below when complete.

Final expanded aggregate after review safety fixes: **708 Python tests,
one opt-in skip, 76.226s** (`python -m unittest discover -s tests -q`,
job `14ed1d36-2704-44fd-b2ab-4d261aca6899`); **109 frontend tests passed**
(`node --test tests/*.cjs`, job `79e221fd-27ae-440a-84d0-ff289c115c47`).
`python -m compileall -q core nodes tools tests`, `git diff --check`,
served-asset hash comparison and original-index/source-integrity checks passed.
Windows line-ending notices are warnings, not whitespace failures.

## 10. Installed-host and browser verification

The actual question tool requested the mandatory restart and the user selected
**Restarted — continue verification**. `/object_info/LLMGenerate` independently
exposes both optional true-default socketless Boolean inputs, no cache policy,
and the existing four outputs. Served assets matched local bytes. Host:
ComfyUI 0.45.6, frontend 1.58.5, port 8189.

An isolated Chrome context preserves the ten preexisting nodes, adding only
disposable qualification nodes. Actual native execution confirms Live OFF
emits one terminal event, including a clear failure with both controls OFF.
Native pointer-event hit testing toggled a control; native configure before
graph attachment, serialization/reload, duplication and the actual host
ChangeTracker undo/redo preserve both preferences.

Installed testing exposed a detached-node layout exception: `redraw()` could
call `arrange()` before native configure attaches a cloned node to a graph.
The narrow graph-presence guard and regression fix this. Installed detached
configure and undo/redo subsequently succeeded.

Evidence: `artifacts/execution-monitoring-host.json`,
`monitoring-browser-{reloaded,undo-redo,controls-matrix}.json`,
`monitoring-cache-final-wide.png`, `monitoring-failed-off-final.png`.
The first wide cache screenshot motivated a final rounding correction:
partial hits near 100% use `>99.9%`, never a rounded complete-hit claim while
new input remains nonzero. Final-source screenshots are recorded below.

Final served-source Chrome evidence is
`artifacts/monitoring-browser-final-source-execution.json` and
`monitoring-cache-qualified-{narrow,light}.png`: readable at 300px/460px and
100% zoom, with separate cached/new columns and `>99.9% hit` for 13,543 cached
plus 5 new tokens. Final native clipboard execution produced no new detached
layout errors. Both clone layout paths now defer arranging until graph attachment;
transient never-attached clones do not retain global status subscriptions.

Actual final-source dispatch measured **2.9ms across 23 events**, 29 dirty
requests and 300 native canvas draws over a 4.96s generation. Dispatch includes
other subscribers, and native draws include editor work; neither isolates
extension-only cost. Earlier dispatch hooks missed delivery, so their timings
are **unmeasured/null**, not zero. Actual Canvas2D status-only microbenchmark
medians were 0.1174/0.1165/0.1087ms per draw at widths 280/460/700
(seven batches of 1,000 draws); this excludes controls/full-editor layout.

Installed console evidence (`monitoring-console-evidence.json`) correlates only
disposable execution IDs: Logs OFF completed runs emitted zero routine lines,
and the deliberate invalid-schema failure retained its genuine error.
Final cleanup restored the original ten-node set and palette, removed owned
test storage, and closed only the two owned isolated browser tabs.
Unrelated VideoHelperSuite listener warnings and existing host console errors
were observed, not silently repaired or attributed to monitoring.

## 11. Controlled replay methodology and results

`tests/benchmark_monitoring_replay.py` feeds identical fragments and normalized
usage through production RunStats/Reporter, bounded asynchronous delivery, JSON
serialization and a real local aiohttp WebSocket. Three requests include
reasoning, response, generated tool content, tool execution and finalization.
All trials use the same 20 ms virtual schedule. Virtual 240 seconds exercises
periodic DEBUG without waiting 240 real seconds per synthetic replay.

Each configuration has one excluded warmup and nine rotated/reversed-order
measured trials, with separate memory-instrumented trials. Formatting and flushed
file I/O are measured separately. Browser processing/redraw is explicitly
unmeasured here, not reported as zero. The first replay artifact is
`artifacts/monitoring-replay.json`; final-source standalone rerun completed,
job `6ff0863b-b359-4182-88c1-2207226738a3`. An earlier concurrent regression/replay
run is not used as the final timing measurement.

Final replay: identical fixture and final accounting digests; Live OFF one
terminal event; Live ON median 927 events over virtual 240 seconds; Logs OFF
zero routine messages; INFO five messages; DEBUG 29 messages including 24
periodic messages. Timing is synthetic replay cost, not LLM tokens/second.
Windows per-callback CPU deltas can be quantized; high-resolution handler wall
times are also retained. Variability and high-percentile CPU are in the artifact.

| Replay configuration | Wall median ms | Min–max ms | Wall SD ms | Events | Logs | DEBUG progress |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OFF/OFF | 132.407 | 41.593–140.249 | 45.387 | 1 | 0 | 0 |
| ON/OFF | 540.877 | 229.745–625.301 | 116.105 | 927 | 0 | 0 |
| OFF/ON INFO | 184.021 | 59.546–186.954 | 49.127 | 1 | 5 | 0 |
| ON/ON INFO | 556.407 | 231.662–585.754 | 111.500 | 927 | 5 | 0 |
| OFF/ON DEBUG | 194.491 | 61.675–201.023 | 59.689 | 1 | 29 | 24 |
| ON/ON DEBUG | 564.605 | 234.735–656.863 | 150.584 | 927 | 29 | 24 |

These unpaced replay percentages are large relative to an intentionally tiny
baseline (full INFO +320.2%, full DEBUG +326.4%). They are **not inference
throughput loss**: the complete replay represents 240 seconds of scheduled
stream content but consumes less than one second of actual replay wall time.
No synthetic PASS against the live 2% target is inferred.

## 12. Live-provider methodology and results

`tests/benchmark_monitoring_live.py` uses existing production streaming
and accounting with a local asynchronous sink, not an installed browser.
It requires approved context headroom, current-model discovery, queue checks and
safe preflight. Actual usage, output/reasoning digests, prefill/decode timings and
missing/invalid trials are recorded without raw generated payloads or secrets.
Live output/cache differences remain observational, not attributable monitoring
cost. No synthetic result alone certifies the ≤2% throughput target.

The current provider independently reports Strata with model
`qwen4-35b-a3b-ud-q6_k_xl-ple-bf16` and 262,144-token capacity. Its ordinary
health/properties do not expose reliable available RAM/VRAM or active workloads.
After a question-tool clarification distinguishing capacity from availability,
the user confirmed **Idle with sufficient resources** for staged 128K input
plus 4,096 output. Current engine version/precise configuration are not inferred
from the historical 0.1.77 qualification.

One excluded engine warmup precedes each invocation. Each block uses one
independent-prefix cold calibration with OFF/OFF, then all six warm variants
share the exact same payload and seed. Trial order rotates across blocks.
Native token counting calibrates approximate construction to within 5% of
target before generation; real counts/output headroom gate every trial.
Cold calibration is not a cross-configuration causal comparison.

The first uncalibrated 4K target measured only 2,906 input tokens. It remains
explicit exploratory evidence in `monitoring-live-4k-short.json`, not substituted
for the calibrated context matrix.

Calibrated short-context matrix completed **63 measured trials** at actual
approximately 4,065 / 16,352 / 32,740 input tokens, 512 output tokens, three paired
blocks. Warm cache counts match within pairs; output digests do not.
Paired median decode-throughput changes across the nine warm workload/block
pairs were ON/OFF −0.50%, OFF/ON INFO −1.52%, ON/ON INFO −1.66%, OFF/ON DEBUG
+3.84%, ON/ON DEBUG −0.15%. Individual full-INFO comparisons ranged
−15.90% to +14.39%. These observations cannot attribute those changes to
monitoring or certify the 2% bound.

## 13. Short- and long-context comparison

Current provider/resource checks passed as above. Staged targets: approximately
4K, 16K, 32K, 64K and 100K–128K where resource headroom permits. Actual reported
input, not the construction target, labels results. No maximum-context claim or
unsafe near-capacity run is authorized implicitly.

The idle rerun completed **42 valid trials**, two blocks per long workload,
at approximately **65,503 / 99,967 / 127,965 actual input tokens** and 512
output tokens (`artifacts/monitoring-live-long-contexts-idle.json`).
All six warm configurations use identical input/cache counts per block.
Paired median changes across six workload/block pairs were ON/OFF −5.28%,
OFF/ON INFO −4.51%, ON/ON INFO −1.30%, OFF/ON DEBUG −1.90%, ON/ON DEBUG −0.34%.
Full-INFO individual comparisons ranged −8.08% to +4.36%; output digests differ,
so these remain observational, not evidence of monitoring-caused degradation.

An earlier long matrix was interrupted by the safety gate when an unrelated
image workflow entered the host queue: 8 valid/34 skipped trials, not a complete
matrix (`monitoring-live-long-contexts.json`). No workload was stopped. After
the user requested waiting, an event-driven idle waiter stopped unexpectedly
without diagnostics; an independent queue check then confirmed idle and the
complete rerun above proceeded. No timing from the busy/partial matrix is used
for final comparisons.

## 14. Short and sustained output comparison

Short workloads used 512-token caps. Initial 2,048/4,096-limit exploratory
requests often stopped early; merely increasing a cap did not qualify sustained
generation (`monitoring-live-sustained.json`). The sustained prompt was therefore
changed to request genuinely long content, with an offline regression ensuring
this is distinct from the short prompt.

The revised run completed both 2,048-token blocks across all six settings:
actual 4,040 input, 4,035 cached/5 new, 2,048 generated. Median decode throughput
was OFF/OFF 123.69, ON/OFF 129.87, OFF/ON INFO 131.24, ON/ON INFO 132.95,
OFF/ON DEBUG 135.12 and ON/ON DEBUG 135.75 tok/s. Full-INFO paired differences
were −1.37% and +17.54%, demonstrating why different generated sequences cannot
certify a monitoring effect. DEBUG emitted one periodic message per 2K trial.

That invocation's 4,096-token stage stopped at a later native-count safety
gate (`BLOCKED_NATIVE_COUNT_UNAVAILABLE`, 21 recorded rows); the unavailable
authoritative measurement was not bypassed. Provider instance metadata has a
300s freshness lifetime and refresh uses a bounded probe; this run exceeded
five minutes, but the artifact does not establish the exact reason counting
became unavailable. The completed 2K subset is retained, not represented as a
completed original matrix. A shorter independent 4K block follows below.

The independent bounded block completed **7/7 valid trials** at actual 4,044
input and **4,096 output tokens in every configuration**, artifact
`artifacts/monitoring-live-sustained-4k-bounded.json`. Warm OFF/OFF used 32.616s
decode at 125.58 tok/s; full INFO 26.788s at 152.91 tok/s; full DEBUG 30.363s at
134.90 tok/s. Full INFO/DEBUG observational paired changes were +21.76%/+7.42%,
not a causal speedup claim. Both DEBUG variants emitted **three periodic progress
messages**, satisfying actual multiple-interval coverage. One bounded block is
not a variance estimate or certification; the earlier partial 4K trials are
not pooled with this independent-prefix block.

## 15. Prefill and decode performance

Provider prompt timings/cached/new input, local TTFT, provider/client decode
timings and end-to-end wall duration are separate measurements. Prompt input
is not uncached work. Independent early prefixes avoid globally clearing caches;
compatible warm prefixes isolate sustained decode better than long cold prefill.
Transport/preparation/persistence costs require separate evidence, not inference
from overall TPS.

### Performance comparison

Warm medians below; missing values are **unmeasured**, not zero. Backend handler
wall time is instrumentation time, not inferred inference slowdown. Browser
measurements are separate installed-host runs, not the live benchmark sink.

| Evidence | Context | Output | Configuration | Cached/new | TTFT / prefill | Decode / TPS | End-to-end | Backend overhead | Browser updates | Logs | Relative to OFF/OFF | Variability | Qualification |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Controlled replay | 32K–34K synthetic request usage | 12K fixture output tokens | Six INFO/DEBUG variants | 31K–33K / 1K per request | Virtual, not provider | Not inference | See replay artifact | Handler/serialization/dispatch measured separately | Unmeasured | 0 / 5 / 29 | Unpaced replay only | Nine repeated trials | Valid isolated replay; not live certification |
| Live | 4,065 | 512 | OFF/OFF | 4,060 / 5 | 79ms / 54ms | 3.878s / 132.02 | 3.987s | 0.060ms | Separate | 0 | Baseline | 125.67–135.85 TPS | Observational |
| Live | 4,065 | 512 | ON/ON INFO | 4,060 / 5 | 55ms / 34ms | 3.944s / 129.83 | 3.996s | 9.826ms | Separate | 4 | Paired summary above | 115.58–135.88 TPS | Observational |
| Live | 16,352 | 512 | OFF/OFF | 16,347 / 5 | 57ms / 35ms | 3.694s / 138.60 | 3.752s | 0.058ms | Separate | 0 | Baseline | 112.41–144.76 TPS | Observational |
| Live | 16,352 | 512 | ON/ON INFO | 16,347 / 5 | 59ms / 34ms | 3.924s / 130.49 | 3.975s | 9.336ms | Separate | 4 | Paired summary above | 113.28–149.68 TPS | Observational |
| Live | 32,740 | 512 | OFF/OFF | 32,735 / 5 | 59ms / 31ms | 3.884s / 131.82 | 3.943s | 0.058ms | Separate | 0 | Baseline | 130.31–138.63 TPS | Observational |
| Live | 32,740 | 512 | ON/ON INFO | 32,735 / 5 | 61ms / 32ms | 4.047s / 126.52 | 4.108s | 9.652ms | Separate | 4 | Paired summary above | 116.58–150.78 TPS | Observational |
| Live | 65,503 | 512 | OFF/OFF | 65,498 / 5 | 74ms / 34ms | 4.140s / 124.48 | 4.214s | 0.077ms | Separate | 0 | Baseline | 114.43–134.53 TPS | Observational |
| Live | 65,503 | 512 | ON/ON INFO | 65,498 / 5 | 67ms / 31ms | 4.216s / 121.48 | 4.284s | 9.102ms | Separate | 4 | Paired summary above | 119.30–123.66 TPS | Observational |
| Live | 99,967 | 512 | OFF/OFF | 99,962 / 5 | 81ms / 35ms | 4.008s / 128.01 | 4.090s | 0.059ms | Separate | 0 | Baseline | 122.11–133.91 TPS | Observational |
| Live | 99,967 | 512 | ON/ON INFO | 99,962 / 5 | 79ms / 32ms | 3.992s / 128.26 | 4.071s | 9.078ms | Separate | 4 | Paired summary above | 127.43–129.09 TPS | Observational |
| Live | 127,965 | 512 | OFF/OFF | 127,960 / 5 | 90ms / 32ms | 3.838s / 133.44 | 3.928s | 0.059ms | Separate | 0 | Baseline | 131.44–135.44 TPS | Observational |
| Live | 127,965 | 512 | ON/ON INFO | 127,960 / 5 | 88ms / 35ms | 3.890s / 131.72 | 3.978s | 8.276ms | Separate | 4 | Paired summary above | 128.31–135.14 TPS | Observational |
| Live | 4,040 | 2,048 | OFF/OFF | 4,035 / 5 | 59ms / 33ms | 16.624s / 123.69 | 16.683s | 0.057ms | Separate | 0 | Baseline | 115.90–131.48 TPS | Observational, two blocks |
| Live | 4,040 | 2,048 | ON/ON INFO | 4,035 / 5 | 65ms / 37ms | 15.413s / 132.95 | 15.479s | 36.873ms | Separate | 4 | −1.37% / +17.54% paired | 129.68–136.23 TPS | Observational, two blocks |
| Live | 4,044 | 4,096 | OFF/OFF | 4,039 / 5 | 76ms / 36ms | 32.616s / 125.58 | 32.693s | 0.059ms | Separate | 0 | Baseline | One block | Observational |
| Live | 4,044 | 4,096 | ON/ON INFO | 4,039 / 5 | 53ms / 31ms | 26.788s / 152.91 | 26.842s | 70.818ms | Separate | 4 | +21.76% | One block | Observational |
| Live | 4,044 | 4,096 | ON/ON DEBUG | 4,039 / 5 | 62ms / 39ms | 30.363s / 134.90 | 30.426s | 75.267ms | Separate | 7 (3 periodic) | +7.42% | One block | Observational |

All six configurations, per-trial event/log counts, formatting/I/O time and
individual paired differences are retained in the source JSON artifacts and
`artifacts/monitoring-live-summary.json`; the table emphasizes minimal/full INFO
without presenting differences between independent medians as paired effects.

## 16. KV-cache regression verification

Existing full-suite session/memory/instruction/image/provider accounting
regressions remain required. The new HTTP repair fixture compares actual
provider payloads across all four settings. Live inherited-prefix and memory
matrix qualification after restart passed:
`tests/qualify_session_continuity.py --extended --targets 4096 16384`,
artifact `artifacts/monitoring-session-regression.json`.
Actual initial inputs were 4,877 and 19,341 tokens. Conservative eligible-prefix
reuse was **99.5694% / 99.8914%**, matching the historical ~99.57%/~99.89%
baseline. Extended memory transitions, instruction/model boundaries, and image
inheritance passed; the qualifier cleaned its disposable sessions.

`tests/qualify_monitoring_controls.py` separately passed all four monitoring
combinations on the same inherited branch: 4,901 input tokens, 4,880–4,896
cached, 21–5 new; eligible-prefix reuse **99.5696–99.8975%**.
OFF executions emitted exactly one terminal event. Canonical message counts
and effective inherited instructions remained intact. Exact outbound fixture
payload equality is structural proof, distinct from live usage-based reuse.

## 17. Independent review findings and resolutions

Independent local-code review found:

* **R-001 (major):** compact terminal events omitted the frontend-required
  `elapsed_ms` field. Fixed backend contract; literal compact completed/failed/
  cancelled frontend fixtures and Python payload assertions pass.
* **R-002 (minor):** idle/locally disabled controls lacked a final divider.
  Fixed the native status widget's idle draw without changing saved geometry.
* **R-003 (major):** the older continuity qualification artifact copied raw
  provider identifiers and untyped health/property values. Identifiers now use
  SHA-256 correlation only; metadata retains bounded integer capacities, Boolean
  capabilities and fixed status values, rejecting arbitrary strings/nesting.
* **R-004 (major):** anomalously small authoritative token counts could expand
  calibration construction before the approval gate. Preparation now enforces
  an absolute bounded construction cap, rejects implausible counts and checks
  actual output headroom before rebuilding. Offline adversarial tests cover
  tiny counts, oversized counts and construction-cap rejection.

Initial named-finding recheck returned **pass, no findings** using the 700/103
aggregate evidence. The later installed-browser lifecycle, typography,
boundary-rounding and benchmark-calibration delta was independently reviewed;
R-003/R-004 above were fixed. Their named recheck returned **pass, no findings**
with the final 708/109 aggregate evidence. **Final independent evidence/report
acceptance: pass, no findings.** The reviewer checked live-summary figures and
trial counts, final browser execution/cleanup artifacts and durable long-context/
sustained outcomes, explicitly retaining the inconclusive ≤2% result, single-block
4K sustained limitation and lack of a new Chrome cancellation run. Existing
aggregate evidence was reused without redundant workloads.

## 18. Remaining limitations and blockers

Formal live **≤2% certification remains INCONCLUSIVE**, not PASS: outputs differ,
sample sizes are small and provider scheduling/thermal/workload telemetry is
unavailable. Replay isolation verifies reporting work, not a live inference
percentage. No maximum-context, cold cross-configuration, whole-editor CPU,
cross-provider or production-wide performance certification is claimed.
Installed cancellation presentation has regression-fixture coverage, not a new
Chrome cancellation run. Browser dispatch includes other listeners; status draw
microbenchmarks exclude editor layout. Source/index integrity and owned-browser
cleanup passed; no staging, commit, restart, unload or global cache clearing was
performed. Historical artifacts and partial safety-stopped matrices remain
explicitly separate from final measurements.
