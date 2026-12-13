# Live execution status

LLM Generate automatically shows a compact runtime status footer in supported
ComfyUI frontends. It supplements the normal active-node/workflow lifecycle.
Advanced diagnostics use the optional LLM Debug Config node, not cache-management
switches. The footer does **not** send
response or reasoning text to the browser. LLM Text Preview remains unchanged
and final-result-only.

The integrated status uses the native node background. It is absent
while idle; execution adds a stable runtime drawing area through `renderingSize`,
without changing saved geometry. Unavailable metrics are omitted.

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
logs complement, rather than replace or redesign, the existing live footer.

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

Actual work can report preparation, image processing, document preparation,
context counting, context compaction, provider waiting, reasoning generation,
response generation, native tool-call generation, authorized tool execution,
document retrieval, finalization, JSON validation and bounded JSON repair.
Agent execution also reports the iteration/limit and actual generation request
number. Only registered tool names are exposed, never arguments or results.
Fast operations can finish before their intermediate status is rendered.

“Waiting / reading prompt” starts at each generation request, before generated
content. Queueing, model loading, network latency and prefill cannot generally
be distinguished. HTTP headers, keepalives and role-only chunks do not prove
prefill or generation. “Reading prompt” is reserved for reliable provider-confirmed
live prefill; compatibility with an OpenAI API alone does not establish it.
Preparation and context counting remain separate stages. Actual reasoning,
response or tool-function content starts generation immediately.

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
  are reported; existing context estimates carry `~`. Missing counts are omitted.
  Total input tokens are not “processed tokens”: prefix caching can reduce
  actual prefill work substantially. No uncached-token count is inferred.
- **Prompt-processing throughput** is not generation throughput. No speed is
  calculated from input tokens divided by elapsed time, provider wait or time
  to first token. Final-only prompt timings are not live telemetry. The supported
  stream omits it unless documented prompt-progress telemetry supplies a live
  rate; existing final provider timings remain in statistics where supported.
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
- **Current speed** is available only with sufficient incremental reported or estimated token
  samples during generation. It excludes waiting before content and application
  phases such as tool execution, retrieval and validation. It is not cumulative
  tokens divided by workflow duration. Missing or very short measurements show
   no speed; terminal states do not pretend that decoding is continuing.
  Locally measured speed is exposed-token **arrival throughput**, not an exact
  measurement of provider-internal decoding. Network buffering and short
  within-stream pauses cannot reliably be distinguished from decoding. A gap
   over one second resets the incremental arrival sample. The browser allows the
   configured refresh interval plus a one-second delivery margin before expiring
   a measurement (legacy events retain their one-second expiry). Non-generating
   phases, request boundaries, disconnection and terminal states clear live speed.
   Idle time between requests is always excluded.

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
token measurement without a denominator, percentage or bar. Unavailable context
is omitted rather than displayed as zero. If generated occupancy is unavailable,
the count is labeled input tokens; an unmeasured new request retains only an
explicit last-known context.

The thin bar is context utilization, **not generation progress**. Its numerical
percentage is usage/capacity; estimated values retain `~`. Presentation colors
change at 75% (amber) and above 90% (warning), without affecting execution or
compaction. Only bar width is clamped on overflow; the actual count and percentage
remain visible. Narrow nodes may compact numbers, identifying rounded values.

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
including downward reconciliation. Mixed reported/estimated contributions retain
`~`; unavailable contributions cannot become an exact total. Live estimated
speed also carries `~`, uses generation-only arrival samples, and is hidden
during application work. Completed throughput uses existing generation-only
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
reported. See the [qualification report](development/execution-status-report.md)
for measured errors and provider-specific limits; no universal accuracy guarantee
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

The native **Live stats** control sits below the final status divider.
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
Live stats switch and its divider. The switch and its divider remain visible.

Preferences serialize by name alongside the existing workflow migration data.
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

### Compact context and request cache metrics

Context tokens, cached input and newly evaluated input share a compact metrics
section. A cache-hit row shows the percentage and identifies the request for
multi-request executions. Missing measurements show a dash or **Pending**, never
fabricated zeroes. There is no prompt-cache utilization bar or standalone cache
diagnostics section. The logical context utilization bar remains when capacity
is known, alongside approximate `~` markers, generated counts and speed.
Pending-to-measured changes do not expand a separate section. Narrow nodes use
concise labels and compact counts without forcing a wider node.

Cache counts describe the **current request while active**, or the **most recent
request** after it ends. A request number identifies multi-request executions.
They are not aggregate execution input or current context occupancy.
Final `stats` may aggregate input across requests and therefore use a different
denominator. Prompt-cache hit rate is never an MoE expert-cache hit rate.

Context occupancy and request input have different scopes: cached plus new input
need not equal the displayed conversation context. Starting a request clears
prior confirmed cache measurements until current usage arrives. Valid compatible
counts determine the percentage; partial hits never round to 100% while new input
is nonzero (near-total hits can show `>99.9%`). Malformed/contradictory measurements
remain unknown, not a confirmed miss.

Internal continuation status/reason lines are absent from the ordinary footer
and final `stats`, even with Debug Config connected. Signed continuation metadata
is retained. Detailed compatibility explanations belong to optional cache
diagnostics. Cached tokens alone do not establish eligible inherited-prefix reuse:
that needs compatible session evidence and its own conservative denominator.

### Final stats and migration

Final `stats` remain available independently of Live stats. Input, Output,
Reasoning, Cache Read and Total retain their established aggregate execution
accounting across completed requests, including compaction; Steps counts
non-compaction requests. Context is the latest completed non-compaction request's
input (or its existing native/estimated fallback), not cumulative input or
input plus generated output. Cache Rate follows aggregate
compatible cache accounting; it need not match the footer's latest-request rate.
Generation/prompt speed, TTFT and duration retain their existing timing semantics.
The removed `Cache continuity: ...` line was internal diagnostics, not cache usage.

Existing workflows migrate named or supported positional widget saves, retaining
Live stats and existing inference/session fields and links. Historical
`cache_policy` values remain ignored. Legacy `console_logs` API fields are accepted
only as obsolete data and cannot enable logging. Migration does not create Debug
Config nodes: connect one explicitly to restore routine logging previously enabled
by Generate's Logs switch. Reload, duplication and normal graph undo/redo preserve
the Live stats preference.

See the [testing guide](development/testing.md) and
[monitoring performance report](development/execution-monitoring-performance-report.md)
for measured overhead, qualification scope and provider limitations.
