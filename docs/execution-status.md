# Live execution status

LLM Generate automatically shows a compact runtime status footer in supported
ComfyUI frontends. It supplements the normal active-node/workflow lifecycle.
There are no new nodes, settings or enable switches. It does **not** send
response or reasoning text to the browser. LLM Text Preview remains unchanged
and final-result-only.

The integrated status uses the native node background. It is absent
while idle; execution adds a stable runtime drawing area through `renderingSize`,
without changing saved geometry. Unavailable metrics are omitted.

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
  over one second resets the sample; the browser clears a stale speed after one
  second without updates. Idle time between requests is always excluded.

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

Metric snapshots are throttled to about four per second. Meaningful stage
transitions and terminal states may be immediate. Delivery retains one
coalesced latest snapshot plus at most one in-flight send; a slow frontend loses
intermediate snapshots instead of creating an unbounded feature queue.
Presentation errors must not interrupt inference.

## Persistence

The display is runtime-only: no persistent widget values, properties, workflow
extras, browser storage or global serializer modifications. It does not mark
the workflow dirty or resize the saved node on status updates. Reloading a
workflow returns it to idle. See the [testing guide](development/testing.md) for
qualification commands, measurements and remaining provider/environment limits.
