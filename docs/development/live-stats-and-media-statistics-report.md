# Live stats and media statistics

## Acceptance classification

Historical implementation and deterministic installed-host qualification for
this media-statistics snapshot were **PASS**. Current offline regression checks
pass below; overall provider/performance qualification remains **PARTIAL**;
real-provider behavior is **UNVERIFIED** and the ≤2% monitoring-overhead
objective is **INCONCLUSIVE**. Historical results do not qualify the later
current-only schema cleanup.

| Area | Status | Recorded evidence |
| --- | --- | --- |
| Cache/generation layout | PASS | Three-column cache and Generated/PP/decode groups; 90 installed Chrome theme/width/stage observations and inspected screenshots |
| Independent prompt/decode measurements | PASS | Provider-rate priority, compatible duration/count fallback, request-boundary TTFT estimate, delayed usage and invalidation regressions |
| Last-valid lifecycle and iterations | PASS | Execution-local atomic cache groups, owning-request invalidation, terminal reconciliation, stale/OFF/reset tests; installed two-iteration/tool capture |
| Concise current-media statistics | PASS | Actual text/image/video/mixed Generate → stats → Text Preview workflows, independent received-payload counts/dimensions/byte oracle and inherited-media tests |
| Compatibility and regression | PASS | Current offline suite: 119 frontend tests; 962 Python tests, one opt-in skip; syntax and whitespace checks |
| Real-provider and monitoring qualification | PARTIAL | Loopback SSE, isolated WebSocket replay and Chrome draw timings measured; real-provider qualification UNVERIFIED, ≤2% target INCONCLUSIVE |

## Implementation

`web/modules/execution-status.mjs` preserves the existing native toggle,
context bar, typography, spacing conventions and runtime-only node extension.
Cached/Cache hit/New align left/center/right; the hit value has restrained green
emphasis, without a redundant heading or cache bar. Generated, PP speed and
Decode speed have separate slots, and `tok/s` stays inline. Narrow layouts
reflow whole groups. Character fallback is explicitly **Generated chars**.

One bounded runtime snapshot retains valid context/capacity, generated counts,
cache groups, independent speeds and actual agent iteration. Cache counts and
hit never borrow components from different requests. Contradictory evidence
invalidates only its originating cache group/estimated PP; newer compatible
measurements and final decode reconciliation supersede retained values. Missing
samples do not erase measurements. New executions, OFF/reset/configure and
node ownership changes clear state; existing stale-event rejection remains.

`RunStats.chunk()` passes the existing normalized input/cache accounting to
`Reporter.prompt_metrics()`. Provider prompt throughput wins over compatible
provider prompt count/duration; otherwise known newly processed input divided
by first reasoning/response/tool-fragment TTFT supplies an approximation.
Unknown cache usage never means zero cached input. `request_sent()` marks the
outbound boundary after continuation hashing and diagnostics, immediately
before the transport request. Local preparation/counting/tools do not contribute
to this display-only interval. Delayed usage can establish a result later.
Existing final PP, TTFT, throughput and accounting calculations are unchanged.

`core/media_stats.py` appends separate Images and Video Frames blocks after the
unchanged statistics. Existing image preparation metadata and compact first-frame
video summary metadata provide observed counts, sampling method/effective average,
frame-budget/duplicate reductions, grouped original/transmitted dimensions and
base64 attachment bytes in decimal MB. Small nonzero payloads keep sufficient
precision. Requested targets are not claimed to be observed candidates.
Current prepared frames replace inherited frame accounting for this display;
agent resends do not multiply the current attachment counts. No decoding,
resizing, sampling or provider request behavior was changed for statistics.

## Installed verification and outputs

The existing installed frontend at port 8189 was exercised with a loopback
deterministic provider. Final corrected backend runs used the repository's
isolated CPU-only installed ComfyUI host at port 8190, loading current source.
Its maintained read-only workflow handler delay makes the genuine tool stage
observable; an `unresolved` inspection result is expected fixture data, not
successful model reasoning or a production tool qualification.
Both paths used literal fixture provider descriptors, not persisted provider
settings. No model weights or real inference were used.

The 90-observation matrix covers dark/light, widths 240/300/360/400/600 and nine
stages, including finalizing and completed. Runtime footer heights are
343/343/183/183/183 px. Minimum measured text/text, text/bar, text/separator and
bar/separator clearances are 6/4/6.5/6.5 px. Default durable geometry stays
400×506 with toggle Y=474; its runtime rendering is 400×689. OFF adds zero
footer height. Browser-loaded renderer SHA-256 matched local source.
Synthetic stage-matrix finalizing coverage is distinct from real workflow
captures: brief coalesced stages need not produce a separate socket frame.

Fresh successful runs cover text agent (two iterations), image only, video only,
mixed agent and Live stats OFF. Stage captures show retained values through
the paced tool and second request, and completed iteration **2/6** rather than
the configured maximum. The final text PP line remains `N/A`, while live
estimated PP remains available: the display estimate does not alter final stats.

Received-payload oracle and actual mixed output agree:

```text
Images:        2
Resolution:    1024x512 (2)
Payload:       0.00724 MB

Video Frames:  4
Sampling:      Uniform, 0.444 frames/s, frame budget reduced
Resolution:    320x240 -> 128x96 (4)
Payload:       0.00157 MB
```

The image payload totals 7,240 encoded bytes; four video attachments total
1,568 bytes. Payloads are not source file sizes, HTTP wire bytes or VRAM.
Full actual execution-statistics strings, event snapshots and screenshots are
included in the external evidence bundle, not embedded as permanent fixtures.

## Checks and performance limits

Final regression commands:

- `node --test tests/*.cjs`: **119 passed**, zero failures.
- `python -m unittest discover -s tests -q`: **962 tests**, **OK**, one opt-in skip.
- `python -m compileall -q core nodes providers services tools tests api __init__.py config.py`: exit 0.
- `git diff --check` and `git diff --cached --check`: exit 0.

The transport regression deliberately adds 80 seconds of local continuation
work and four seconds of provider wait: live PP uses four seconds, while final
statistics retain their existing 84-second TTFT contract. Media tests cover
missing metadata, zero/nonzero small payloads, grouping, current-versus-inherited
attachments and actual preparation metadata.

`benchmark_execution_status.py --duration 1 --repeats 3` measured synthetic
loopback SSE at simulated 40/80/150/250 tok/s. Baseline/enabled median seconds
were 1.0166/1.0198, 1.0148/1.0142, 1.0154/1.0221 and 1.0204/1.0234.
These short paced trials are not model-throughput or ≤2% certification.

`benchmark_monitoring_replay.py --chunks 12000 --repeats 9` returned
`VALID_ISOLATED_REPLAY`: minimal/monitoring median wall time was
148.8324/409.2858 ms, with 1/243 events and 46.875/203.125 ms median handler CPU.
This accelerated identical-stream replay exposes material monitoring work;
its relative wall-time difference is not inference slowdown. Windows CPU
quantization and trial variability remain explicit in the artifact.

Installed Chrome canvas microbenchmarks (9×1,000 draws per width) measured
median 0.1394/0.1520/0.1375 ms per draw at widths 240/400/600. They exclude
networking, inference and whole-application rendering.

## Review and evidence

Independent read-only source, screenshot and output review identified:

- **R-001:** PP timing began before local continuation hashing. Fixed by the
  outbound `request_sent()` boundary and public-transport regression.
- **R-002:** Tiny nonzero payloads rounded to zero. Fixed with small-payload
  precision and zero/nonzero regression coverage; installed outputs recaptured.

Independent focused recheck **PASS**: both findings resolved; no outstanding
findings. The reviewer reused the final aggregate evidence rather than rerunning
unchanged suites, and inspected the refreshed tool-stage and corrected payload
screenshots/outputs.
Current ignored evidence lives in `artifacts/live-stats-media/`:
`automated-results.json`, `evidence-summary.json`,
`final-installed-retention-and-payloads.json`, `installed-*-stats.txt`,
`installed-layout-matrix.json`, screenshots and benchmark JSON.
The copied before screenshot is explicitly the historical accepted spacing
baseline, not a rerun. The existing redesign report retains its historical
qualification with a successor note. The external review bundle includes a
manifest, file hashes and an archive SHA-256; no credentials or private provider
configuration belong in it.
