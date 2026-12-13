# Live statistics interval and compatibility-retry diagnostics

Date: 2026-12-13. **Implemented; automated, replay, independent review and bounded
installed/live qualification pass.**
Live throughput remains observational, not a causal certification. No automatic restart, inference-server
reconfiguration, cache clearing, staging or commit is authorized.

## Implementation and default behavior

The compact Generate footer and its existing Live stats switch are retained.
`core/monitoring.py` owns the one-second default; the configuration node and
reporter import it. Frontend metadata describes the effective interval rather
than defining another default.

### Debug Config contract and migration

`LLMDebugConfig`, display **LLM Debug Config**, retains output
`debug: LLM_DEBUG_CONFIG` and Generate's existing `debug` socket. Its appended
`live_stats_interval` FLOAT is seconds, default 1.0, range 0.1–10.0, step 0.1.
The optional API input and execution default support old named API inputs and
six-widget positional saves. Valid legacy dictionaries missing only this field
normalize to the shared default. Validation rejects unexpected/missing unrelated
keys, non-Boolean switches, invalid enumerations, Boolean intervals, nonnumeric,
nonfinite and out-of-range intervals, without mutating the input.

Configuration is captured before the reporter's first event, independently of
console logging. It is execution-local, never session memory, canonical history,
continuation metadata, sampling or outbound provider data. Live stats OFF ignores
the interval and retains the minimal monitoring path and final accounting.

Frontend migration restores named values over append-only positional values,
uses schema-provided defaults and serializes named values. Generate socket
indices, widgets and output order are unchanged.

## Monitoring calculations and scheduling

`Reporter.emit()` applies the monotonic refresh gate before `_metrics()`,
`_context()` and displayed speed division/rounding. Full before/after display
tuple comparisons no longer run for every streamed fragment. Per-fragment
characters, weighted estimator state, usage anchors, reasoning/category flags,
phase detection and bounded arrival samples remain incremental. Cache usage
retains the latest validated measurements; no raw chunks are queued.
Per-fragment estimator feeding is retained; it is not claimed to fall
proportionally with event count.
The refresh interval controls monitoring, not console progress frequency,
provider streaming, inference parameters or generation speed.

### Immediate lifecycle events

Distinct preparation/request, prompt processing, reasoning/response/tool,
iteration, compaction/repair/finalization and terminal transitions must bypass
the numerical gate. Repeated unchanged states are not new transitions. Forced
snapshots must contain current measurements and reconcile pending timers.

`_defer_metric()` uses the captured interval and schedules at most one handle;
`_flush_metric()` reads accumulated current state, not a saved old payload.
Forced emissions cancel pending handles, reset the numerical deadline and
replace the single pending delivery snapshot. Request end reconciles current
context and cumulative contribution before clearing active state. Terminal
events cancel pending metric work and block later callbacks from publishing.
Delivery retains one in-flight send and one latest snapshot, with its existing
one-second send timeout; disconnected sends remain best-effort and cannot
interrupt inference. There is no new polling loop, thread or queue.

### Speed and frontend freshness

Arrival sampling and numerical refresh have separate purposes. The frontend
validates interval metadata and permits one configured interval plus a
one-second delivery margin; legacy events keep their previous one-second expiry.
Non-generating, disconnected and terminal states suppress live speed. The
existing one-second elapsed-time redraw remains separate from numerical updates;
idle/terminal nodes do not own a continuing timer. Compact geometry is unchanged.
The independent 250ms minimum arrival-sampling window is retained; it is not
replaced with the refresh interval. Only bounded previous/current sample tuples
and last-content time are kept. A genuine content-arrival gap over one second
resets the sample, while an ordinary long display interval does not. Displayed
rate division and rounding run at snapshot time. Measured and estimated sources
remain distinct, and unsuitable/insufficient samples produce no fabricated rate.

## Retry defect and logical purpose

Previously `next_kind` was consumed by the first transport attempt. A retry could
therefore log generation instead of compaction, particularly with Live stats OFF;
the live path's stage-based fallback also happened after diagnostic formatting.
The correction captures one logical purpose before the compatibility loop and
passes it explicitly to every transport attempt, before diagnostic formatting.
It must not leak into the next logical request or change the retry policy.

### First-token logging

The ordinary once-per-execution lifecycle log excludes compaction and all its
retries. Repair and finalization retain the established non-compaction semantics.
Per-request first-content timing and final `stats` TTFT keep their distinct,
existing accounting scopes. Request diagnostics remain bounded metadata only.

## Automated regressions

Full Python aggregate:
`C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe -m unittest discover -s tests -q`
— **732 tests, OK, one opt-in skip, 69.337s**.
Initial frontend aggregate: `node --test tests/*.cjs` — **116 passed, 410.152ms**.
Final aggregate after the dispatcher integration correction:
**117 passed, 414.981ms**, same command.
Expected negative-test errors/warnings remain in the Python output.
After adding an explicit concurrent-reporter isolation regression, the focused
configuration/live-runner gate passed **15 tests, 0.529s**. Production source
was unchanged after the full aggregate. Compileall and `git diff --check` pass
(line-ending notices only).

Focused backend owner gate: 49 passed across execution events, retry diagnostics
and monitoring options. Deterministic interval tests cover 0.1, 0.5, 1, 2 and
10 seconds, fresh deferred/forced data, cancellation/boundary cleanup and OFF
bypass. Actual local HTTP matrices exercise all four purposes with Live stats
ON/OFF and diagnostic/no-config/logs-disabled modes, three consecutive option
removals, exhaustion, cancellation and a subsequent new generation request.
Existing final accounting, session, memory, authorization and payload-invariance
coverage remains in the aggregate. Config payload-invariance tests additionally
exercise minimum and maximum intervals in Direct and Agent.

## Controlled replay

Command:
`C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe -m tests.benchmark_monitoring_replay --interval-matrix --chunks 12000 --repeats 9 --artifact artifacts/monitoring-interval-matrix.json`.
Outcome **VALID_ISOLATED_REPLAY**, identical fixture/final accounting digests,
one excluded warmup per setting, nine rotated/reversed measured trials per
setting, separate allocation trials, no other task test workloads running.
The historical 250 ms replay reported 927 delivered events over 240 virtual seconds.
Historical timing is not a matched current-run CPU baseline. A new 0.25-second
interval comparison must be identified as the optimized implementation at the
old cadence, not a preserved pre-change implementation.

| Refresh interval | Periodic snapshots | Forced snapshots | Metric calculations | Handler CPU ms | Replay duration ms | Relative monitoring overhead* | Observed live throughput |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 0.25 seconds | 918 | 17 | 934 | 281.250 | 616.350 | 1.000 | 140.02 tok/s |
| 0.5 seconds | 477 | 17 | 493 | 218.750 | 464.414 | 0.772 | Not planned |
| 1.0 second (default) | 237 | 17 | 253 | 234.375 | 459.900 | 0.870 | 107.24 tok/s |
| 2.0 seconds | 117 | 17 | 133 | 203.125 | 406.868 | 0.795 | Not planned |
| 5.0 seconds | 45 | 17 | 61 | 156.250 | 288.019 | 0.535 | Not planned |
| Live stats OFF | 0 | 1 | 0 | 46.875 | 155.357 | 0 | 132.76 tok/s |

Counts measure constructed snapshots; delivery coalesces them. Delivered totals
are respectively **927, 483, 243, 123, 51, 1**. Context calculation counts equal
metric calculation counts. The new default has **74.2% fewer periodic snapshots**
and **72.9% fewer metric calculations** than the same implementation at 0.25s.
All Live ON settings retain exactly **12,001 estimator feeds / 144,001 characters**;
OFF has zero. Created/fired/cancelled timers are 924/918/6, 480/477/3,
240/237/3, 120/117/3, 48/45/3 and 0/0/0.

*Relative monitoring overhead is incremental handler **wall** median above OFF,
divided by the 0.25s incremental median, not an inference-throughput ratio.
Handler wall medians are 308.042, 250.311, 275.154, 256.052, 190.357,
55.062ms. Nonmonotonic timings and broad variation preclude a proportional CPU
claim. Replay min–max / sample SD ms are: 0.25s 270.040–715.016 / 182.525;
0.5s 203.082–549.953 / 143.140; 1s 158.699–575.749 / 131.083;
2s 144.345–415.373 / 89.855; 5s 124.855–386.582 / 116.983;
OFF 46.576–158.549 / 48.144. Per-trial CPU variability is retained in JSON;
Windows short callback CPU deltas are quantized.

Emit-gate/construction wall medians are 81.485, 48.705, 39.801, 29.171,
17.093 and 0.083ms; serialization 18.386, 9.702, 5.488, 3.114, 1.044,
0.019ms; socket-write dispatch 43.509, 25.575, 13.295, 6.946, 2.282,
0.070ms. These nested measurements are not independent costs to sum.
Separate traced peaks are 4,148,775 / 2,280,667 / 1,246,659 / 754,289 /
419,898 / 36,031 bytes, including retained receiver fixture evidence, not just
the production reporter heap. Instrumentation wrappers add overhead.

Synthetic handler/replay timings measure monitoring work, not provider inference
throughput. Reduced update counts do not establish a proportional CPU reduction
or guaranteed inference-speed improvement.

## Independent review

Independent read-only pre-restart review returned
`<build-review-result>{"status":"pass","findings":[]}</build-review-result>`.
It examined validation/migration, gated computations, lifecycle/timers, speed
and frontend behavior, minimal monitoring, purpose propagation, first-token
semantics, accounting and regression/replay evidence. It reused the successful
aggregate rather than rerunning it. Installed/live evidence remains outside this
pre-restart pass. No confirmed blocking/substantive findings were reported.

Installed discovery **R-001**: `web/nodes/layouts.mjs` initially omitted
`WorkflowMigration` from Debug Config's explicit feature list. Isolated migration
tests passed but did not prove production dispatch. Added that existing feature
to the node's dispatcher entry and a production-registration regression in
`tests/test_ui_registration.cjs`. The 117-test aggregate passes. An actual browser
reload initially reused the cached old dispatcher; a cache-reloading fetch
confirmed the new hash, followed by a full page reload. Final native old-node
reconfiguration now resets a missing interval from 5 to 1, and named serialization
is installed. No backend correction or additional ComfyUI restart was required.
Independent named integration/evidence recheck returned **pass, no findings**.
It confirmed the production dispatcher regression, final native migration/
lifecycle/cleanup evidence and honest report scope, reusing the 117-test
frontend aggregate and backend results. No unchanged full re-review or duplicate
provider workloads were run.

## Installed host, browser and live provider

The actual question tool issued the exact mandatory restart request; the user
selected **Restarted — continue verification**. No process was stopped/restarted
automatically. `/object_info/LLMDebugConfig` independently exposes the seventh,
optional FLOAT field with default/range/step and unchanged output identity.
Generate retains its existing input/output contract and has no interval widget.
Served SHA-256 matches:

- execution-status: `1197482efc057b890172a96f67d0d955905e59b2dbed710e2588dedb5f34c707`
- migration: `1e4ec260362350197a7fe8a6d58c8e8a05b5e3436c788e75865930c67d5b77d1`
- final dispatcher: `396d1786b2c570416896d0fc1aeba6856653074dd85a13f3b5f6cd27702577b9`

Chrome used an owned isolated context and disposable, memory-OFF nodes.
The first two exploratory submissions replaced the captured API output object,
so their metadata arrived but native footer routing deliberately rejected them.
The harness was corrected to filter that object in place; only the subsequent
**routed** runs qualify actual footer rendering. This was not a source defect.

Actual routed Direct with console logs OFF and interval 5s:
waiting at 9ms, response at 418ms, numerical updates at **5,423 / 10,427ms**,
final request snapshot at 14,424ms, finalizing at 14,425ms, completion at
14,426ms. Native footer draw at approximately 12s retained **~206.1 tok/s**
more than a second after its preceding measurement. The saved node remained
400×486; runtime rendering was 400×616, preserving the compact 130px footer.
Actual routed Agent shows iteration 1/3 and immediate reasoning, then roughly
one-second updates and response/finalization/completion. Its screenshot records
active reasoning rather than a synthetic injected state. The estimator
appropriately falls back to characters where unsuitable; no speed is fabricated.
Short Live OFF execution emits exactly one compact completed event and valid
final stats. Invalid schema fails immediately without provider inference.
Terminal metadata does not resume during a subsequent 2.1s idle observation.

Native six-value Debug Config configuration, duplication, keyboard copy/paste,
ChangeTracker undo/redo and full page reload were exercised. After the dispatcher
fix, legacy interval restores to 1 even after a prior value of 5, custom 2 remains
2, clipboard/clone preserve values, and undo/redo restores 2/0.5. Reload retains
the Generate Live stats control without adding a refresh widget. The reload
fixture detaches test links; existing link/socket migration contracts are also
covered by the full frontend regressions. Existing host/third-party browser
warnings/errors were not silently repaired.

Evidence under `artifacts/`: `interval-installed-host.json`,
`interval-browser-{direct,agent}-routed-active.{json,png}`,
`interval-browser-direct-final-and-agent-start.json`,
`interval-browser-agent-final-and-off-start.json`,
`interval-browser-off-and-native-migration.json`, `interval-browser-failure.json`,
`interval-browser-reload-final.json`, `interval-browser-final-native-lifecycle.json`,
`interval-browser-asset-cache-refresh.json` and `interval-browser-final-cleanup.json`.
Earlier exploratory/cache-stale artifacts are not final acceptance.

### Focused live-provider observation

Strata `/health` confirmed the currently loaded model and 262,144-token capacity.
The idle host queue was checked before trials; no cache was cleared, model
reconfigured or unrelated workload interrupted. Command:

`C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe -m tests.benchmark_monitoring_live --provider <current-Strata-root> --approved-max-context 65536 --targets 32768 --outputs 2048 --blocks 1 --interval-comparison --artifact artifacts/interval-live-32k.json`.

The job completed successfully in 73 seconds. One excluded tiny engine warmup,
one cold prefix calibration and three identical-payload warm observations:
**32,713 actual input / 2,048 output** each. Warm cache input was identically
**32,708 cached / 5 new**. The 0.25s setting uses the optimized reporter at the
old cadence, not preserved pre-change CPU code.

| Warm setting | Events | Observed periodic gap median (range) | Client TTFT | Provider prompt ms | Provider decode tok/s | Synchronous reporter callback wall ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| OFF | 1 | None | 76.9ms | 42.5 | 132.76 | 0.063 |
| 0.25s | 60 | 254ms (250–264) | 74.3ms | 43.6 | 140.02 | 27.036 |
| 1s | 21 | 1,003ms (1,000–1,015) | 65.1ms | 35.0 | 107.24 | 26.884 |

Provider rates use reported output/decode duration; client arrival rates were
132.89 / 140.15 / 107.33 tok/s respectively. Output hashes differ. These are
single observational trials, not causal monitoring regression/speedup evidence,
and do not reopen or certify a formal ≤2% effort. Callback wall measurements
exclude deferred callbacks and browser/host processing; replay measures those
backend paths separately. Zero quantized thread-CPU deltas are not proof of zero
computation. Full per-trial evidence is `interval-live-32k.json`; the bounded
derived table is `interval-live-summary.json`.

### Inherited-session continuation

A separate actual installed-host Direct branch established explicit custom
instructions and synthetic evidence, then continued with empty system prompt,
no Debug Config and the new default interval. Final stats were **5,470 context,
5,449 cached / 21 new, 16 output, 99.6% aggregate cache rate**, with valid final
timings and continuation metadata. The inherited instruction object and original
two-message canonical prefix were unchanged; final history contains exactly four
messages, not duplicated retries. No debug preference is inserted into session
memory. Evidence: `interval-browser-continuation-root.json` and
`interval-browser-continuation.json`. Existing local HTTP invariance and retry
tests complement this representative real-provider continuity check.

Cleanup restored the original ten-node set, persisted that isolated-context
state, removed owned sessionStorage keys, confirmed an idle host queue and closed
only the owned Chrome tab. No user session or persistent memory was modified.

## Limitations and blockers

There are no known unresolved blocking/substantive code findings. Live throughput
attribution remains inconclusive; there is no preserved old-source matched CPU/live baseline.
Browser CPU and wire serialization are not measured by the synchronous live
callback timer. No new live persistent-memory matrix or multi-provider/device
certification was run; existing automated memory/security/accounting coverage
passes. Actual cancellation uses the local HTTP matrix, not a new installed
browser interrupt run. Shared/concurrent reporter isolation has deterministic
coverage rather than simultaneous live inference. Existing user work is
preserved; no dependencies, background threads or polling services are added.
No staging, commit, push, destructive Git operation, cache clearing or automatic
host/provider restart was performed.
Final whitespace checks and both updated example JSON validations pass.
The Git index remains empty; pre-existing modified/untracked work is retained.
