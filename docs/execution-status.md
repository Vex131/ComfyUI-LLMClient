# Live execution status

LLM Generate automatically shows a compact runtime status panel in supported
ComfyUI frontends. It supplements the normal active-node/workflow lifecycle.
Advanced diagnostics use the optional LLM Debug Config node, not cache-management
switches. The panel does **not** send
response or reasoning text to the browser. LLM Text Preview remains unchanged
and final-result-only.

The integrated status uses the native node background. It is absent
while idle; execution adds a stable runtime drawing area through `renderingSize`,
without changing saved geometry. Unavailable numerical metrics use a muted `—`
in their reserved positions.

## ComfyUI console

Routine inference logging is OFF without a connected **LLM Debug Config**.
Connecting its default configuration enables concise lifecycle logs through the
existing Python logging architecture without changing global logging or other
nodes. INFO covers start, node/execution
identity, mode/model/provider identity, session inheritance, instruction handling,
first token, completed compaction/tools, completion and durable memory commits.
The final summary uses the same accounting as node statistics, labels estimates,
and leaves unavailable counts as N/A. Input totals across requests are separate
from the latest context size.

WARNING identifies known incompatible request changes or provider-reported zero
cached input, without claiming physical eviction. Generation continues normally
for cache incompatibility; there is no cache-miss retry or explicit cache clear.
DEBUG progress uses existing streaming updates at most once every ten seconds;
short runs need no periodic log. Genuine failures use ERROR and interruption
uses INFO.

Ordinary logs contain neither system/user prompts, responses, reasoning contents, images,
file contents, complete tool payloads nor signed sessions. Provider endpoints are
reduced to hostnames, labels are bounded, and raw provider errors are not printed.
Tool logs contain only the registered name, outcome and duration. These console
logs complement the live panel.

### Debug configuration

Connect **LLM Debug Config** (`LLMDebugConfig`, output `debug` of type
`LLM_DEBUG_CONFIG`) to Generate's optional `debug` input. Its defaults enable
routine console logs at INFO; all four advanced categories default OFF.
Without a connection, all optional diagnostic collection and emission are OFF.
Errors and critical security/data-integrity warnings remain enabled.

- **Console logs** is the master control. When OFF, advanced switches do not
  collect expensive data solely for suppressed console output. The node also
  hides the dependent rows (log level, request/cache diagnostics, performance
  profiling, effective prompt trace) and reserves no space for them; their saved
  values persist and the rows return when the switch is enabled again. The live
  stats interval is independent and remains visible.
- **Log level** selects INFO or DEBUG for this execution, not other Generate
  nodes or the host logger. DEBUG adds bounded progress (at most once per ten
  seconds per execution), never a log for every token/chunk.
  Opted-in DEBUG records bypass logger/handler level thresholds without changing
  them. Existing handler filters still apply and may suppress records; there is
  no INFO fallback for arbitrary host filters.
- **Request diagnostics** reports request index/purpose, adapter/model, streaming,
  safe sampling metadata, output limit, message/tool/image counts, structured
  enforcement, outcome, duration and usage availability where available. It does
  not dump bodies, tool arguments/results, image data or credential-bearing URLs.
- **Cache diagnostics** explains structural compatibility, measured cached/new
  input and unavailable continuity boundaries. Multiple requests prevent verification
  of one completed boundary; this is **not proof of KV-cache loss**.
- **Performance profiling** collects bounded aggregate timings and prints a
  summary. It does not start a server/thread or retain per-chunk histories.
- **Effective prompt trace** can print confidential system instructions to local
  logs. Enable deliberately. It inspects the prepared outbound representation,
  bounds/redacts content, marks truncation and avoids duplicate unchanged Agent
  instructions. It excludes full user prompts, history, generated responses,
  reasoning, raw tool payloads, documents and images. It does not write a separate
  trace file or send instruction contents through frontend status events.
- **Live stats interval** (`live_stats_interval`) sets periodic numerical refreshes
  in seconds: default **1.0**, range **0.1–10.0**, step **0.1**. It works even with
  console logs OFF. No Debug Config and older valid configs omitting the field
  use the same one-second default. Live stats OFF ignores it and schedules no
  periodic monitoring. Shorter intervals increase monitoring overhead; longer
  intervals show less frequent numerical updates. Provider streaming frequency,
  generation settings, session inheritance, memory and KV-cache continuity are
  unchanged. Important phase/request/tool/terminal transitions remain immediate.

Debug configuration is execution-local, reusable and independent of Live stats.
It is not conversation state: downstream session inheritance does not inherit
debug preferences. Sharing one config between Generate nodes shares neither
history nor profiler state. Changing diagnostics must not alter request contents,
sampling, authorization, persistent memory or cache compatibility.

#### Profiling interpretation

Client CPU, client elapsed, provider-reported timings and end-to-end duration
are different measurements. Network waiting is not client computation. Nested
or overlapping stage timings must not be summed as independent overhead.
Browser rendering cost is not measured by the backend profile. A single profiled
inference cannot establish causal throughput loss; profiling adds measurement
overhead of its own. Disabled profiling avoids profiling-only timers, accumulators
and serialization. See the implementation report for measured coverage and limits.

## Stages

Visible states follow actual work, not inferred provider progress:

| State | Display | Evidence/boundary |
| --- | --- | --- |
| `preparing` | Preparing request | Local construction, discovery, accounting checks and continuation hashing |
| `loading_session` | Opening session | Acquiring and loading selected persistent memory |
| `saving_session` | Saving session | Writing the successful turn to persistent memory |
| `images` / `video` / `documents` | Processing images / Preparing video / Preparing documents | Actual attachment preparation |
| `compacting` | Compacting context | Preparing an eligible history-summary request |
| `waiting` | Waiting for provider | Outbound dispatch boundary, before provider progress or generated content |
| `prefill` | Processing input | Valid provider progress proving input processing |
| `reasoning` / `response` / `tool_call` | Generating reasoning / Generating response / Generating tool call | Actual nonempty streamed fragments |
| `tool` / `retrieving` | Running registered tool / Retrieving documents | Authorized handler execution |
| `finalizing` | Finalizing response | Final-answer request preparation or local result finalization |
| `validating` / `repairing` | Validating JSON / Repairing JSON | Local schema validation or a bounded repair attempt |
| `completed` / `cancelled` / `failed` | Completed / Cancelled / Execution failed | Terminal outcome; no later transition is accepted |

Agent execution also displays the iteration/limit. Generation request numbers
remain internal event metadata, not canvas labels. Only registered tool names
are exposed, never arguments or results.
Fast operations can finish before their intermediate status is rendered.

“Waiting for provider” starts at the outbound dispatch boundary, after local
request construction and continuation hashing. Queueing, model loading, network latency and prefill cannot generally
be distinguished. HTTP headers, keepalives and role-only chunks do not prove
prefill or generation. “Processing input” is reserved for reliable provider-confirmed
live prefill; compatibility with an OpenAI API alone does not establish it.
Internal counting checks remain preparation work, not a visible “Counting context”
phase. Older `counting` and `waiting_prompt` events map to the corresponding
preparation/waiting labels. Actual reasoning,
response or tool-function content starts generation immediately.

The reporter accepts only known states and phase-appropriate metadata. Tool names,
video progress and repair fields are cleared when no longer applicable; internal
video-budget summaries are not live-event fields. Request input/context fields
are populated only by equivalent native counts or provider measurements, never
by heuristic request estimates. With only input measured, estimated generated
suffixes do not turn into context occupancy. A retained measurement from an older
request is explicitly labeled last known.

This applies to every agent request, including requests after tools, compaction,
native finalization and JSON repair. Request purpose and iteration remain event
metadata; input metrics never reset cumulative generated-token accounting.
No provider polling, extra inference/count requests, generation progress percentages or
monitoring connections are used.

## Measurements

- **Elapsed time** uses a backend monotonic clock, includes application work and
  all requests, and is interpolated locally while running.
- **Input tokens** during prompt reading belong to the current request, not
  cumulative execution output. Existing native counts or provider prompt usage
  are reported. Heuristic input/context estimates are neither published in live
  event count fields nor displayed: missing
  measurements show `—` with no utilization percentage or filled context bar.
  When only input is measured, the panel shows that input rather than adding an
  estimated output suffix. Generated-output and speed estimates keep their
  existing `≈` markers.
  Total input tokens are not “processed tokens”: prefix caching can reduce
  actual prefill work substantially. No uncached-token count is inferred.
- **PP speed** is independent of decode speed. Valid provider prompt throughput
  takes priority, followed by provider `prompt_n / prompt_ms`. Otherwise, compatible
  newly processed request input divided by request TTFT supplies an **≈** estimate
  at the first reasoning, response or tool-function fragment. It excludes measured
  cached input. Unknown cache usage is not zero: total input divided by TTFT is
  not substituted. Delayed usage can establish the estimate later; higher-quality
  timings replace it. TTFT includes transport, queueing and scheduling, so this
  is effective throughput, not exact model prefill. Local preparation/counting
  and tools precede the request boundary and are excluded. Final `stats.PP`
  calculations are unchanged and never consume this estimate.
- **Reported generated tokens** use normalized provider completion usage, not
  input/prompt or total billed tokens. They accumulate across ordinary
  generation, tool-call generation, compaction, finalization, repair and
  compatibility retries. Final usage replaces the current request contribution;
  it is not added again.
- **Partial measurement** means one or more requests lack usable token accounting. A
  reported subtotal is not an exact execution total. The cumulative character
  count remains available.
- **Generated characters** count exposed reasoning, answer and native
  tool-function name/argument fragments. They do not count input text, documents,
  images or tool results. Hidden reasoning that the provider does not expose
  cannot be counted locally.
- **Decode speed** is available only with sufficient incremental reported or estimated token
  samples during generation. It excludes waiting before content and application
  phases such as tool execution, retrieval and validation. It is not cumulative
  tokens divided by workflow duration. Missing or very short measurements show
   no new speed.
  Locally measured speed is exposed-token **arrival throughput**, not an exact
  measurement of provider-internal decoding. Network buffering and short
    within-stream pauses cannot reliably be distinguished from decoding. A gap
    over one second resets the incremental arrival sample. Non-generating phases
    and request boundaries stop sampling, but the last valid display value remains.
    Idle time between requests is always excluded from new samples.

### Last-valid display measurements

Context/capacity, generated count or compatible character fallback, independent PP
and decode speeds, and the actual iteration/maximum remain visible across tools,
subsequent requests, finalization, completion, cancellation and failure. Values are
the latest valid measurements, not a claim of instantaneous activity. Valid final
decode reconciliation supersedes the retained sample. Missing data does not erase
it; original approximation markers remain. Zero is a measured value.

Cached/new counts and cache hit are retained as one request-associated group.
A newer partial group replaces that group without borrowing missing components
from another request. Contradictory evidence invalidates its owning group and PP
estimate; it does not invalidate an unrelated earlier request. Retention uses one
bounded runtime snapshot per node, not a history. New execution, reset/configure,
node ownership changes and the existing Live stats OFF lifecycle clear it.
Re-enabling does not resurrect an old execution. Late/stale events remain rejected.
Agent iteration survives terminal states without advancing to the configured
maximum; direct execution keeps its existing elapsed-time presentation.

### Continuous logical context

Once available, context stays visible through reasoning, response, tools,
retrieval, compaction, finalization, JSON validation/repair and terminal states.
It is **current-request input plus current-request generated context**, never
input plus cumulative execution output. A second request resets only its own
generation contribution; cumulative generated tokens include all applicable
requests, including summaries and repairs. Unmeasured tool results are not
added: the next request's existing preparation/counting measures them.

Capacity reuses `effective_capacity`: the lower applicable positive explicit
`max_context` and reliable provider/model serving limit. Output limits, buffers
and compaction thresholds are not the denominator. Unknown capacity shows the
token measurement without a denominator, a `—` percentage and a neutral unfilled
track. Unavailable context shows `—`, retaining any known capacity, rather than
being displayed as zero. If generated occupancy is unavailable,
the count is labeled input tokens; an unmeasured new request retains only an
explicit last-known context.

The context bar is utilization, **not generation progress**. Its numerical
percentage is usage/capacity. Estimated values carry `≈`; exact reported values
have no estimate marker. Presentation colors do not affect execution or
compaction. Only bar width is clamped on overflow; the actual count and percentage
remain visible, including at narrow widths.

Compaction retains the primary conversation's last-known context instead of
substituting the temporary summarization request. Summary generation still
contributes cumulative usage. The next measured main request reflects successful
compaction and can show a lower count. Failed compaction fabricates no reduction.

Logical occupancy is not physical KV-cache residency, allocated GPU memory,
uncached prefill work, billed totals, all execution input, or transcript size on
disk. Completion does not guarantee that a provider still retains its KV cache.
Existing final `stats` output contracts remain unchanged; presentation estimates
are never used for context rejection, compaction decisions or authoritative stats.

### Live estimator and reconciliation

Reliable incremental completion usage takes precedence for cumulative generated
tokens. No inexpensive tokenizer-equivalent local output counter is available
in this project. The presentation fallback is therefore a small, constant-space
weighted-character estimator: ordinary ASCII letters/digits/whitespace/underscore
contribute a quarter token, ASCII punctuation half a token, and non-ASCII
characters one token. Integer rounding is performed on the accumulated weight,
not per fragment. Empty chunks add nothing; chunks are **not tokens**.

This heuristic neither retains a second response nor repeatedly tokenizes
accumulated text. It handles fragment boundaries consistently, but is not a
model tokenizer. Code, JSON, tags, languages, emoji, repetition and hidden
reasoning can have substantial error. Suitability becomes permanently false for
a request on a surrogate, or after at least 16 non-ASCII characters exceed one
quarter of characters seen. Tag-like streams also fall back after at least eight
commas exceed one fortieth of characters, provided no JSON brace, bracket or
double quote has appeared. These are conservative presentation gates, not
language detection or tokenizer accuracy guarantees. Short prefixes can still
show an estimate before a gate fires. Sparse Unicode remains eligible.
Unsuitable text falls back to generated characters; characters are never added
to tokens.
No tokenizer resources are loaded/downloaded, no dependencies are introduced,
and no extra provider counting requests are made.

Reported final usage replaces the request's provisional generated contribution,
including downward reconciliation. Estimated values carry `≈`; unavailable
contributions cannot become an exact total. Live estimated
speed also carries `≈`, uses generation-only arrival samples, and retains its last
valid value during application work. Completed throughput uses existing generation-only
statistics, not total execution duration.

The initial 27 real Strata samples found absolute relative errors of 2.5–8.3%
for code, 25–31.3% for ordinary prose, 20.7–22.4% for JSON, and 8.5–12.5% for
JSON tool-like arguments. Dense multilingual and tag samples were substantially
worse (64.6–96.7% and 35.4–55.5%); those categories motivated the conservative
fallback gates above. These are small, model-specific qualification samples,
not universal bounds. Provider usage at intermediate prefixes was unavailable.

Provider output accounting is not universally equivalent to retained context:
reasoning, audio and speculative prediction categories require care. OpenAI's
documented reasoning/rejected-prediction usage counts toward context-window
limits, but does not certify retained next-turn text or physical KV occupancy.
Hidden reasoning cannot be inferred from visible fragments. Ambiguous context
reconciliation stays approximate even when cumulative completion usage is
reported. Measured errors and provider-specific limits are summarized above and
in the [testing guide](development/testing.md); no universal accuracy guarantee
is claimed.

### Provider telemetry limits

- **Strata / llama.cpp:** ordinary chat usage and prompt timings are final-only;
  these do not establish live prefill. No terminal logs or monitor endpoint is read.
- **vLLM:** optional per-request metrics in final usage do not establish live prefill.
- **OpenAI-compatible:** compatibility alone supplies no prefill guarantee.
- **NInfer:** documented `prompt_progress` chunks can confirm prefill; accompanying
  prompt-only `timings.prompt_per_second` measures the processed suffix, excluding
  cached prefix tokens. These options are opt-in upstream. LLMClient does not add
  `return_progress` or `timings_per_token` to requests: handling applies only if
  those documented chunks already arrive through the existing stream.

References: [NInfer streaming](https://github.com/iamwavecut/ninfer-all/blob/master/docs/serving.md),
[llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md),
[Strata implementation](https://github.com/niko1221/strata/blob/main/serve/server.py),
[vLLM metrics](https://docs.vllm.ai/en/stable/features/per_request_metrics/),
[OpenAI stream events](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events).
Server versions vary; this is not universal live-prefill support or certification
of a real NInfer deployment.

## Lifecycle and isolation

Completed appears only after Generate's full contract, including validation and
memory persistence, succeeds. Failure and cancellation retain concise terminal
states without raw exception messages. Cancellation still propagates normally.
Connection loss or stale status stops the live clock rather than claiming
unending activity. A new execution replaces the previous summary. Cached
execution makes no synthetic generation measurements and does not force a rerun.

The backend resolves task-local prompt/node identity and captures the matching
queued prompt's client once. Ownership unavailable means no delivery, never a
broadcast. API/headless generation remains functional. The browser associates
queue submissions with captured node instances, rejects unknown versions,
stale executions and out-of-order snapshots, and cleans up removed nodes.
Identical numeric IDs alone are not sufficient routing identity.

The metadata-only `llmclient-execution` event uses version 1 snapshots:
prompt/node/execution IDs, monotonic execution-start identity, sequence, stage, elapsed milliseconds, request and
iteration counters, optional tool/repair metadata, cumulative counts and count
provenance, and optional current speed/provenance. Prompts, generated text,
credentials, provider payloads and raw errors are never included.
The request-purpose field retains compaction, finalization or repair context
while the current streaming phase changes.

Periodic metric snapshots default to once per second, configurable through Debug
Config. Avoidable display aggregation runs behind the refresh gate; essential
incremental characters, estimator state and provider usage are retained on every
stream update. Distinct stage transitions and terminal states update immediately.
Forced updates refresh the snapshot and reset periodic scheduling. Delivery retains one
coalesced latest snapshot plus at most one in-flight send; a slow frontend loses
intermediate snapshots instead of creating an unbounded feature queue.
Presentation errors must not interrupt inference.

Compatibility retries retain the original logical request purpose for every
transport attempt, including compaction, repair and finalization. Optional request
diagnostics identify retry attempts without exposing rejected bodies. Compaction
tokens, including retried compaction, do not trigger the ordinary first-generation
token lifecycle log; that log remains once per execution. Per-request timing and
final statistics retain their existing, distinct accounting scope.

## Persistence

Measurements are runtime-only and do not mark the workflow dirty or resize its
saved node. Reloading returns the measurement display to idle.

### Monitoring preferences

The native **Live stats** control sits after the regular configuration widgets,
immediately **above** the optional runtime statistics. Expansion, cache updates
and execution-stage changes occur below the control, keeping its hit target
stationary. The host still owns Boolean rendering, keyboard interaction and
workflow editing.
It defaults ON, including old workflows; its Boolean API input is `live_stats`
and has no socket. It is a per-node monitoring preference, not sampling,
memory or cache configuration. Generate no longer has a Logs widget.

| Live stats | Debug Config console logs | Behavior |
| --- | --- | --- |
| ON | ON | Live canvas measurements and routine inference logs |
| ON | Absent/OFF | Live canvas measurements, no routine inference logs |
| OFF | ON | Console lifecycle/progress; the entire canvas status area stays hidden |
| OFF | Absent/OFF | Minimal monitoring work; the entire canvas status area stays hidden, final `stats` retained |

With Live stats OFF the optional execution-status area is hidden completely at
every phase — before, during and after execution. Progress, context and cache
statistics, speed, elapsed time and completion, cancellation or failure messages
are not rendered, and the panel reserves zero height so the node shrinks to the
Live stats switch. The native switch remains visible.

Current preferences serialize by name.
Save/reload, duplication and copy/paste preserve them; older positional layouts
are restored without shifting old inference fields. Normal graph edits
participate in the host's undo/redo lifecycle.

The backend captures preferences for each queued execution. Changes apply to
the next queued execution, not to a running backend request. Turning Live stats
OFF can immediately stop local intermediate rendering; it does not claim that
an already-running backend has changed its captured preference.

With Live stats OFF, intermediate snapshots, WebSocket updates, streaming token
estimation and monitoring speed/context calculations are skipped. A lightweight
targeted terminal event still identifies completion, cancellation or failure
with live monitoring disabled for lifecycle correctness; the canvas does not
render it, no stale values or invented zero throughput are shown, and turning
the switch back ON never restores a previous execution's measurements.
With Debug Config absent or its console logs OFF, routine inheritance/cache diagnostics, lifecycle summaries and
periodic DEBUG messages are skipped, including their logging-only formatting and
tool timing. Genuine execution errors remain visible. No global logger level,
background logging thread or management channel is introduced.

These settings preserve provider usage, final `stats`, context enforcement,
structured-output validation, Agent permissions, signed session inheritance,
persistent memory and automatic KV-cache continuity. Toggling them neither
changes the provider request prefix nor clears a provider cache.

### Runtime statistics layout

The runtime section uses the native node background and theme text colors:

- A restrained stage indicator and heading sit opposite elapsed time. Long
  headings are shortened to fit; request, iteration and repair details remain
  separate from numerical measurements.
- **Context usage** groups the current logical context count, effective capacity,
  percentage and a five-pixel utilization bar. The current count has stronger
   emphasis than the capacity. Missing capacity means no denominator, a muted
   `—` percentage and a neutral unfilled track. Missing occupancy also shows `—`,
   retaining any known capacity. Input-only and last-known context retain explicit labels.
- **Cached / Cache hit / New** form a three-column request-scoped group,
  aligned left/center/right. The valid hit percentage has restrained green
  emphasis. There is no cache heading or cache bar. Unknown count, percentage and
  hit rate render as muted `—`, never as zero or a fabricated percentage,
  including when counts are partial. A known capacity remains visible when
  occupancy is missing. Real zero is shown as a measured value. This is not
  physical KV-cache occupancy.
- **Generated / PP speed / Decode speed** form a separate three-column group.
  PP and decode never exchange meanings. `tok/s` remains beside its numerical
  value. Narrow nodes reflow whole groups rather than breaking ordinary numbers
  or putting a speed unit on a separate line.
  Missing generated count and speed also render as muted `—`. Character fallback
  uses the **Generated chars** label, never tokens.
- Estimated values carry **≈** individually; exact reported values are unmarked.
  There is no provenance label, request-number label or estimate footer.
  There are no metric-availability messages or bottom separator. Missing values
  occupy the stable layout slots, so arrival or retention does not resize the
  panel.

Thousands separators remain consistent. Full counts and capacity reflow at narrow
widths instead of being truncated or compacted into false estimates. Installed
Chrome reserves 183 px at widths 360–600 and 343 px at 240–300.
Narrow widths need whole-group stacking; no cache-heading/bar space is retained.
The ordinary envelope includes counts through
9,999,999, speeds through
9,999.9 tok/s and context capacity through 262,144 tokens. Actual text
measurements determine local narrow-width reflow; unusually large values can
require more height rather than being hidden or clipped.
Drawing, clipping and
runtime height reservation use the same layout calculation. Extra height is
runtime-only and always below the switch; it is not saved to workflows.

The panel requires the host's `renderingSize` geometry API; older frontends
without it receive no durable-size fallback. Native configuration controls and
saved/manual node sizes are not resized to accommodate the panel.

Installed-frontend qualification observed configuration-height reflow during
native duplication/reload, also with Live stats OFF. An identical browser trial
against the exact pre-redesign commit reproduced 650 → 578 → 506 px in both
versions, establishing that this reflow predates the redesign. Exact manual-height
restoration across those operations is **PARTIAL**, not certified by this UI
refactor. Runtime event updates and panel expansion/collapse preserve durable
dimensions; no statistics reservation is serialized. See the
[redesign verification report](development/live-stats-ui-redesign-report.md).

Cache counts describe the **most recent valid request-associated measurement**,
retained until replaced or invalidated. Request attribution remains internal event metadata.
They are not aggregate execution input or current context occupancy.
Final `stats` may aggregate input across requests and therefore use a different
denominator. Prompt-cache hit rate is never an MoE expert-cache hit rate.

Context occupancy and request input have different scopes: cached plus new input
need not equal the displayed conversation context. Starting a request retains
the preceding valid group until newer measurements arrive. Valid compatible
counts determine the percentage; partial hits never round to 100% while new input
is nonzero (near-total hits can show `>99.9%`). Malformed/contradictory measurements
remain unknown, not a confirmed miss.

Internal continuation status/reason lines are absent from the ordinary panel
and final `stats`, even with Debug Config connected. Signed continuation metadata
is retained. Detailed compatibility explanations belong to optional cache
diagnostics. Cached tokens alone do not establish eligible inherited-prefix reuse:
that needs compatible session evidence and its own conservative denominator.

### Final stats

Final `stats` remain available independently of Live stats. Input, Output,
Reasoning, Cache Read and Total retain their established aggregate execution
accounting across completed requests, including compaction; Steps counts
non-compaction requests. Context is the latest completed non-compaction request's
input (or its existing native/estimated fallback), not cumulative input or
input plus generated output. Cache Rate follows aggregate
compatible cache accounting; it need not match the panel's latest-request rate.
Generation/prompt speed, TTFT and duration retain their existing timing semantics.
The removed `Cache continuity: ...` line was internal diagnostics, not cache usage.

Current prepared media append short blocks after the unchanged execution
statistics: **Images**, grouped **Resolution**, **Payload**; and separately
**Video Frames**, **Sampling**, grouped **Resolution**, **Payload**. The video
summary names the method (including V2 methods), reports observed effective
frames/second, and where available reports removed duplicate selections and
overflow adjustments. Visual-token estimates and video-token budgets are not
displayed. The submitted frame count appears once; source/analyzed/selected
counts appear only when they add a distinct count. Identical source/effective
rates and single-resolution frame totals are not repeated. Calibration displays
`calibrated`, `saved`, `provider count`, or `unverified`; probe counts appear only
when probes actually ran. Enabling calibration authorizes probes but does not
bypass the provider-usage qualification required to interpret their results.
These are preparation summaries, not provider usage or proof of
acceptance; content-aware methods are frame-selection heuristics, not semantic
scene recognition. Requested targets are not guarantees of transmitted frames.
Identical transformations are counted once; unchanged sizes omit an arrow.
Payload is existing base64-encoded attachment bytes in decimal MB, not source file
size, HTTP wire bytes or VRAM. Small nonzero payloads retain additional precision
instead of rounding to zero.

These are current attachments prepared once for this execution, not cumulative
resends or inherited session media. Preparation metadata also records requested,
selected, submitted, analyzed and source counts; scene candidates; duplicate
removals; preparation duration; segment duration; estimated tokens; available
tokens; and adjustments when provided by the sampler. These are not additional
provider counts. No video is decoded again for statistics and no full
configuration dump is appended. Text-only output, field names/order, separators,
optional fields and final accounting are unchanged.

Existing workflows migrate named or supported positional widget saves, retaining
Live stats and existing inference/session fields and links. Historical
`cache_policy` values remain ignored. Legacy `console_logs` API fields are accepted
only as obsolete data and cannot enable logging. Migration does not create Debug
Config nodes: connect one explicitly to restore routine logging previously enabled
by Generate's Logs switch. Reload, duplication and normal graph undo/redo preserve
the Live stats preference.

The ≤2% monitoring-overhead qualification remains **INCONCLUSIVE**. See the
[testing guide](development/testing.md) for measured overhead, qualification
scope and provider limitations.
