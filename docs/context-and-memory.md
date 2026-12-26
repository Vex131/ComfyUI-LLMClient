# Context and conversation memory

Monitoring is independent of continuity: Generate's **Live stats** and optional
**LLM Debug Config** do not change memory eligibility, signed session inheritance,
effective instructions or automatic provider KV-cache tracking. With Live stats
OFF and no Debug Config,
normal context enforcement and final `stats` remain active. Prompt-cache counts
describe the current/latest provider request; internal continuation diagnostics
describe the tracked inherited boundary and are available only through optional
cache diagnostics. Neither is the memory ON/OFF state. See
`execution-status.md`.

This guide describes context accounting, compaction and persisted conversations
for Generate in direct or configured-agent mode. The provider determines actual request usage and capacity;
local estimates are planning aids, not a universal tokenizer or certified
preflight.

## Measured usage and request planning

Provider-reported prompt usage is the baseline for a completed inference. The
existing usage anchor stores a measured prompt count with a digest over the
actual outbound message prefix and tool schemas, scoped to provider URL, model
and reasoning effort. The digest includes the representation sent to the
provider: system instructions, workflow context, images, complete file
references, tool schemas and checkpoint/request projection. Hashing streams the
representation rather than making another serialized request copy.

For a later request with a matching measured prefix, the planner reuses the
measured prompt count and estimates only newly appended suffix content. A
compatible unchanged prompt is measured; a measured prefix plus estimated
suffix is mixed/approximate. A changed model, instructions, tools, image/file,
workflow context, protocol projection or checkpoint invalidates reuse. It falls
back to a full local estimate; it does not guess attachment deltas. Each
completed measured Agent inference can refresh the anchor for its outbound
request before the next loop iteration.

Prompt usage, completion, reasoning, billing, retained history, next-request
input and provider capacity are distinct quantities. A previous completion count
is not automatically carried into the next prompt: only assistant content and
tool results actually retained in the next outbound representation count, once.
Unretained reasoning is not counted. Cache-read/cache-write and reasoning
categories may be subsets of inclusive provider totals and must not be added
twice.

`providers/client.py::normalize_usage` retains raw provider fields and recognizes
supported aliases. Provider-specific behavior matters:

* OpenAI-style prompt/completion totals are inclusive of cache and reasoning
  subsets. Cache and reasoning breakdowns are not extra usage.
* For providers reporting uncached `input_tokens`, the normalized inclusive
  prompt is formed only when both cache-read and cache-write values are available.
  If a required breakdown is missing, the prompt remains unknown; absent values
  are not fabricated as zero.
* Output and reasoning breakdowns are normalized separately. If provider
  breakdowns are missing, streamed text/reasoning can be estimated for display,
  marked approximate. Such display estimates do not become measured prompt usage.

The fallback text estimate is intentionally inexpensive: roughly four visible
characters per token plus representation/message/tool overhead. Image base64
transport is not counted as ordinary text. Shared visual planning uses the actual
transmitted dimensions for both ordinary images and sampled video frames. No
remote URL is fetched to estimate it.

Accounting precedence is a verified equivalent complete-request native count,
verified deterministic metadata when available, a compatible conservative
calibrated estimate, then generic estimation. A counter's name or an identified
provider alone does not establish visual expansion. Useful text-only counting
remains separate from complete multimodal accounting.

`calibrate_frame_tokens` on Video Config defaults OFF. OFF never issues
calibration inference requests, but retains verified native counting and compatible
saved estimates. ON authorizes a fixed small probe budget while preparing an actual
new VIDEO, before final context reduction. It is not a sampling mode, does not
increase a requested frame count, and does not calibrate IMAGE-only or inherited
media.

Production calibration uses at most six short requests: a matched text-only
control, repeated single-frame observations, and a two-frame scaling check.
The fixed prompt is “Reply OK.” with a minimal output allowance. Probes use actual representative
frames, not the user's conversation, instructions or tools. Matched text-only
controls, repeat observations and image-count scaling are combined with supported
provider usage semantics. Plausible deltas alone do not qualify visual occupancy.
The documented official OpenAI Chat usage contract is supported; compatible
proxies, Strata, llama.cpp and vLLM empirical usage remain **UNVERIFIED** unless
stronger supported semantics establish them. This is distinct from an adapter's
verified complete native counting capability.

Automatic verification of complete native multimodal counting is currently
**UNVERIFIED**: the llama.cpp scalar counter can count image placeholders, and
the OpenAI Responses counter is not proven equivalent to this Chat request
format. The complete-count safety gate remains intact; no production discovery
currently certifies that capability. Text-only native counts remain useful.

The empirical allowance conservatively includes uncertain wrappers and nonvisual
overhead, with a 20% margin plus applicable request-planning headroom. Raw usage
and cache breakdowns are checked before normalization. Calibration requests never
enter session history or final-request statistics. Authentication/configuration
errors and cancellation propagate; unreliable usage stops probing and uses
conservative estimation.

Cached input remains included in occupied context, never subtracted.
Calibrated values remain estimates, not a visual tokenizer. Unfamiliar dimensions,
incompatible identity, unsupported preprocessing overrides, insufficient evidence,
stale or inconsistent observations return to conservative planning. No universal
per-image or per-frame cost is inferred.

Numeric calibration evidence is stored in a bounded transactional runtime cache
at `providers.json.visual.sqlite3` alongside `providers.json`, not in tracked
run evidence. The cache retains at most 128 entries. It contains no prompts,
media, credentials or sessions. Endpoint, model/revision, exact transmitted frame
dimensions, preprocessing and accounting contract isolate entries. Compatible
results survive ordinary discovery refresh and application restart; corruption
falls back safely. Fully known model and processor revisions expire after 30
days; either unknown component limits reuse to three days. An unreported
same-name model/vision-processor replacement cannot be detected perfectly.
Uncalibrated resized dimensions use verified counting or generic fallback, not
resolution extrapolation. Calibration never re-encodes inherited media or alters
a previously submitted representation. File-backed video can require a bounded
sample inspection to establish its actual frame dimensions before saved reuse;
tensor-backed video can establish compatible dimensions without this extra decode.
Different image/video settings for future
attachments do not invalidate an otherwise reusable inherited prefix.

The normal statistics display contains `Context`, `Steps`, `Input`, `Output`,
`Reasoning`, `Cache Read`, `Cache Rate`, `Total`, a blank line,
`TPS`, `PP`, `TTFT` and `Run Time`. Generate also reports cache-continuation
status separately from the token-accounting lines.
Generate direct and agent paths omit the `Cache Write` line only from this display; cache-write
values remain in normalized provider usage and machine-readable statistics,
with cumulative token accounting and cache-rate calculations unchanged.
`Context` chooses the latest actual completed provider prompt usage first, then
an applicable equivalent native count for current-request planning, then
measurement-first local fallback. `~` marks estimated values. Native counts do
not become completed usage or usage anchors; unverified or approximate counts
remain advisory. Provenance is internal and is not shown in this display.
`Input` uses actual normalized input first, then a validated equivalent native
count, then a compatible measured baseline plus incremental estimation, then
the full-request estimate. Known compatible cache components are subtracted
from inclusive measured/native input, never from an incompatible estimate.
Missing cache breakdowns stay `N/A` without hiding available input counts.
Agent inference steps (and compaction inference) are summed; mixed estimated
input or total usage is marked `~`. Cache rate uses cache reads divided by
compatible inclusive input and does not require a cache-write breakdown.
It is not context utilization. No billing amount or capacity is derived from
a token estimate.

Native counting is attempted on the final transformed outgoing request.
Validated equivalent counts inform current-request planning and final capacity
validation; unverified or approximate counts remain advisory. Neither native counts nor local estimates
create completed usage or an anchor. When unavailable, timed out or unsupported,
measurement-first fallback is used. Provider metadata discovery is independent
of count success.

## Limits and overflow behavior

`max_context` is the user's management target. A positive value does not configure
the provider and does not make the local count authoritative. `max_context=-1`
uses applicable reliable serving capacity when available, otherwise unknown.
Discovery runs before proactive compaction, even when native counting cannot
represent the current image/tool request. A positive explicit target takes
precedence but cannot exceed a known physical serving limit. The effective
runtime capacity is shared by planning, compaction, final accounting and
statistics without changing saved configuration. Advertised architectural
maxima and unreliable cached metadata are not promoted to serving limits.
Unknown capacity has no invented utilization percentage.

Structured-output controls and their effective JSON/schema guidance are part of
the outbound representation. A schema-free request or formal schema may be
unrepresentable by a provider's native token-count adapter; in that case native
counting is unavailable for that request and planning uses the documented local
fallback. A changed format, schema, or enforcement path can invalidate a
compatible usage anchor. It can also invalidate a compaction checkpoint whose
request representation depended on the previous format, while leaving the old
transcript messages intact. Temporary finalization/repair instructions and
rejected answers are request-only; they are not saved to transcript, checkpoint,
or memory.

At the final transport boundary, an equivalent authoritative native count plus
any explicitly configured output reservation is checked against the applicable
target and physical capacity. Unknown output reservation is not invented. The
Context Management buffer is proactive headroom, not a hard rejection limit.
Eligible completed older history may be compacted before retrying a count-proven
overflow; the current prompt, complete files/images, system instructions and
active-turn tool exchanges stay intact, without repeating completed tool effects.
Compatibility transformations are recounted and validated before transmission.

V2 video has an additional pre-decode planning gate: it requires reliable active
serving capacity or an explicit Context Management `max_context` target, whether
or not compaction is enabled. It counts a native baseline when available, otherwise
estimates the complete baseline request (including projected history, references,
readable files, tools and schema), subtracts an explicit output reserve, and
uses a 15% uncertainty allowance or the larger configured management margin for
conservative fallback. A trustworthy equivalent complete prepared multimodal
count takes precedence over generic visual estimation, without that generic
uncertainty reserve becoming an independent hard rejection. Text-only counting
cannot establish authoritative visual usage. Unsupported complete-request shapes
use token-budget enforcement only with compatible `calibrate_frame_tokens`
results (including saved profiles). Generic estimates and passive visual
observations remain advisory: they cannot reject video or reduce its frame count
or resolution, even when the estimated baseline leaves no allowance.
Eligible history can be compacted before decoding
when management is enabled. Preparation runs in an async worker; bounded
policy-permitted re-preparation may be needed after count overflow or fallback.
Final transformed requests are revalidated before dispatch. Completed Agent tool
effects are never repeated to fit media. Compatible provider-measured prior
prefixes can inform the baseline while changed suffix content remains estimated;
cached input is not subtracted from occupied context. This measured-prefix
baseline is distinct from visual calibration and does not extrapolate per-image
measurements to a new model.

Equivalent complete-request video fitting brackets overflow, then performs at
most four refinement counts after finding a fitting representation. It retains
an already counted fitting candidate if refinement cannot improve it. When the
provider-default output limit is unknown, this path retains a 15% context
headroom allowance (or a larger configured management margin), explicitly
distinct from a known output reservation. Later exactly counted Agent tool-result
or repair requests retain the same unknown-output headroom before dispatch.

Outside video planning backed by compatible `calibrate_frame_tokens` results, an approximate
count—whether fully estimated or measured-prefix-plus-estimated suffix—must never
prevent generation. This applies when Context Management is
disconnected, disabled or enabled; to mandatory attachments, transformed Agent
requests, workflow context, summary planning and post-compaction requests. There
is currently no certified exact full-request preflight API for all supported
providers and multimodal/tool payloads. A measured anchor is a retrospective
provider measurement of a prior compatible request, not an exact count of a
changed request. A positive target therefore cannot be strictly enforced before
generation based on estimates alone.

The provider's genuine context rejection remains authoritative, including after
an estimated plan; no estimate itself rejects generation. `providers/client.py`
recognizes only narrow structured codes or specific context-overflow wording for
relevant HTTP status codes; a generic HTTP 400/413 or unrelated error is not
reclassified. Safe numeric provider metrics may be shown without echoing private
request content. Other errors keep their distinct classifications.

An explicit positive `max_output_tokens` is retained as configured. `-1` means
provider default and contributes no invented numeric output reserve. Unknown
output reservation is not zero-token headroom. The configured output ceiling is
not silently reduced to fit. An estimated available-input number is a local
planning ceiling, not a guarantee that provider output fits.

## Compaction and saved sessions

### Connecting Generate sessions

Connect one Generate node's **session** output (slot 2, STRING) to another's
optional **session** input. This transfers canonical retained conversation state,
not prompt text. The receiving node adds its own prompt and successful answer.
An empty downstream system prompt inherits the active custom instructions; an
identical prompt leaves them unchanged, and a different prompt replaces them.
Connected prompt inputs take precedence over local editors. The receiving node's
model, output format, tools and permissions remain authoritative; Agent mode is
never enabled by an upstream connection. Historical completed tools are not executed again. Agent history
is preserved canonically, with request-only projection for direct providers.

**Session connections explicitly transfer continuity; memory controls persistence.**
Without a connection, memory OFF starts a fresh temporary conversation on every
run, while memory ON uses the local selector (or reuses that node's retained
temporary turn for promotion). Temporary state is keyed by the hidden stable
`session_owner` and local selection.

| First memory | Second memory | Result |
| --- | --- | --- |
| OFF | OFF | Each run starts fresh. The second run does not inherit the first temporary turn, and replaces it as the retained temporary snapshot on success. No history is written to disk. |
| ON | OFF | The OFF run starts fresh without loading the saved history; only the first turn is saved. |
| OFF | ON | The ON run reuses and promotes the retained temporary turn, saving it and the current turn. |
| ON | ON | Both runs use the selected persistent identity and both turns are saved. |

Temporary instruction changes follow the active temporary conversation even with
memory OFF. They do not write persistent storage. A later memory-ON run that
successfully saves a turn using the retained temporary instructions stores the
current instruction representation with that saved turn. Only the latest
successful memory-OFF snapshot is eligible: another memory-OFF run starts fresh
and replaces it. Persistent identity, instruction provenance and provider cache
state are separate.

A standalone memory-ON run using an existing selected persistent session retains
the prior behavior: an empty local system prompt does not implicitly activate
stored instructions or legacy run metadata. Legacy saved conversations without
instruction metadata remain usable.

The first memory-enabled node establishes persistence using its local selector,
unless an established identity arrives through the socket. Inherited persistent
identity overrides local selection, including across owners; it is authenticated
by the backend rather than inferred from graph display. Local selection is kept
for disconnecting. A temporary input with memory enabled can choose a promotion
target. Existing saved history is retained first, followed by inherited temporary
turns and the current turn; turn identifiers, not text, prevent duplicate imports.
A memory-OFF run never loads saved history from its local selector.

In **ON → OFF → ON** without a session socket, the OFF run starts fresh, so its
provider request includes no saved history. The final ON run reuses the retained
OFF temporary turn, appends it to the selected saved history, and saves the
combined turns after the final successful turn. While memory is OFF, the saved
file is unchanged. If another OFF run occurs before returning to ON, only the
latest OFF turn remains; earlier OFF turns are gone. The local session selector
is hidden while memory is OFF. Connected session inputs override local temporary
state and explicitly transfer continuity even with memory OFF; disconnecting
with memory OFF starts a fresh temporary conversation instead of reloading the
local saved selection.

Temporary state survives a node/workflow reload on the same running server when
its hidden owner and selection are preserved, but not a server restart. There
are no disk recovery drafts. Selecting a different session does not import the
previous selection's temporary history. The temporary store is bounded to 256
node owners and 128 MiB of encoded snapshots; resource checks also apply. A full
store rejects the new temporary result without evicting prior history. Enable
memory to promote the retained temporary turn and release that node's temporary
snapshot. Headless clients must supply a stable 32-hex `session_owner` for
implicit promotion, or explicitly pass the previous `session` output.

Inherited persistent selectors show the timestamp name and are read-only even
with memory off. Before execution, graph-derived names are marked pending rather
than confirmed. Memory remains independently configurable. Disconnect restores
the receiving node's independent local selector. Temporary sessions show a compact
indication; enabling memory permits promotion through the existing selector.
Reroutes can expose the upstream hint through multiple levels. An opaque STRING
source stays **pending**: a memory-enabled receiver keeps an editable **fallback**
promotion target, not a claimed inherited identity. Its independent selection is
never replaced by graph hints. API execution with no local selection creates a
fresh target when persistence is first needed; malformed nonempty selections
still fail validation. Authenticated persistent runtime identity takes precedence.

An empty-target promotion preserves inherited context checkpoints, measured
anchors and compatibility signatures before normal receiving-request validation.
An incompatible model, instructions, mode, structured-output or context policy
still invalidates metadata. A nonempty target retains its canonical history and
conservatively invalidates metadata for the combined history.

### Snapshots, conflicts and output format

Each consumer receives an independent snapshot. Temporary branches are isolated.
Persistent consumers validate the inherited saved revision under the existing
session lock **before inference**. The first successful branch can commit; another
branch based on the old revision fails clearly. There is no automatic fork or
history merge. Re-run the upstream chain against current saved history; deleted
sessions cannot be recreated from old snapshots. Earlier successful commits
survive a later node's failure.

The session STRING is now a **version 1 object envelope**, with canonical `entry`
and separate authenticated `provenance` and `signature` fields, rather than the
old JSON request-message array. `entry.messages` contains retained history;
`entry.runs` contains retained run metadata. Context checkpoints, measured anchors,
creation metadata and compatibility signatures travel when applicable.
The envelope is an opaque capability: do not edit it, concatenate it into a
prompt, or serialize it into workflow widgets. Legacy arrays are rejected with
instructions to re-run an upstream Generate node. Consumers that previously read
the array must read `entry.messages`; those messages intentionally exclude active
system instructions and request-only references. For the final answer alone,
continue using `output`. Socket type, names, order and existing connections remain
unchanged. The current storage format is retained; this cleanup does not delete existing session files.

Authentication uses a process-local signing key, not a session registry or
credential-store key. A server restart invalidates exported runtime envelopes:
re-run the upstream Generate node. Persistent saved sessions remain usable through
the normal selector after restart. Possession of a valid envelope grants
continuation of that exact persistent identity. Saved Generate sessions can
also be explicitly selected through the global session menu.

Generate deliberately re-executes even with a fixed seed. The supported host
fingerprinting lifecycle does not provide full graph/linked values, so it cannot
reliably identify disconnected roots that feed session consumers. Reusing a root's
cached snapshot risks stale revisions or repeated promotion. This conservative
policy applies only to Generate, not other nodes or provider prompt/KV caching.
Each queued memory-ON run reuses this node's retained temporary snapshot if one
exists, or loads the selected saved session. A queued memory-OFF run without a
connected session starts a fresh conversation and replaces the temporary snapshot
on success. Node-output caches do not replay persistence.

Context planning includes inherited history actually sent, including temporary
history inherited from a connected session or promoted by a memory-ON run.
Statistics describe only the current node's inference,
not upstream generation totals. Compatibility checks still govern checkpoints
and anchors. Metadata derived from omitted temporary turns is not saved as if it
described the shorter on-disk conversation. Compaction changes the request view,
not canonical history. Workflow context, repairs and rejected outputs remain
request-only. Direct file text is retained in successful conversation snapshots;
with memory off it stays temporary and is saved only on later promotion.

### Repeated connected attachments

With **memory ON** and a stable hidden node owner, Generate tracks
attachments owned by that node in the selected persistent
conversation. Identical submitted images and optional metadata are not appended
again. Each image in a batch is checked separately, independently of its current
batch position or display label; reordering a batch or selecting one image from
it does not retransmit identical media. The selected direct-file collection is
checked as one complete extracted reference, including source/coverage text.
Built-in tensor, file, buffered and composed videos are compared by source
content and active Video Config settings; matching sources reuse their saved
sampled frames without decoding again. Changed inputs are attached normally.

Saved attachments receive stable reference labels. A repeated current input
uses a short reference to its earlier attachment, so reverting to an older image
does not ambiguously select a more recent image with the same display label.
This removes duplicate **history entries**, not the historical data required in
outgoing requests. The provider may still receive the original image, frames,
metadata or file text as part of each request's retained conversation.

Reuse is scoped to the same node owner and persistent conversation, not another node
that happens to supply equal media. It also works when that node receives an
up-to-date persistent session input. Memory-OFF turns do not add reuse records.
Unknown ownership or unverifiable records fall back to attaching the data.
API workflows can supply `session_owner` to enable this optimization; workflow
paths, names and metadata IDs are not ownership keys.
The persisted index stores digests and positions in retained history, not another
copy of attachment contents. Normal session/resource limits still apply. Older
sessions without records remain readable and acquire records on successful new turns.
Failed requests never commit new attachment records.

A receiving Generate node with **no connected image/video** still receives
inherited images, frames and image metadata through session history; reconnecting
the original media is unnecessary. Persisted direct-file text is available the
same way. This works with receiving memory ON or OFF. Normal history compaction
can replace older media with summaries, so exact recall is not guaranteed after
compaction. If the media/files are still connected, reuse checks the final
request projection and reattaches exact canonical parts when their earlier copy
has been removed. No metadata or source files are reread for inherited-only media.
RAG search remains retrieval-based; its completed tool results are ordinary
history, not an automatically attached full collection.

### Active provider-cache continuity

**Conversation continuity does not automatically guarantee physical inference-state
continuity.** Canonical history, persistent files, compaction checkpoints, measured
usage anchors and resident provider KV state serve different purposes.

The existing signed session carries a bounded live request-boundary descriptor
when a safe candidate is available. It contains opaque compatibility digests, not
KV tensors, credentials, a duplicate transcript or a provider connection. Live
descriptors are not written to durable memory. Promotion or a persistent session
name does not itself change the inference prefix.

Continuity is automatic and best-effort, including when memory is off. No cache miss or incompatibility alone fails
generation. Compatibility and measured results are separate: eviction, unsupported
providers and external workloads can prevent reuse, and no physical reuse is guaranteed.

Request comparison covers the actual outbound message representation and
prefix-affecting configuration, including tools, reasoning and structured output.
Structural matching is **not** proof of token identity or physical cache residency.
Temperature, seed and output length alone do not establish a different KV prefix.
Only understood provider-reported cache counts confirm measured reuse. Missing
metrics remain unknown; expert-cache hits are never substituted for prompt-cache
hits. Context utilization still includes cached history, and downstream statistics
never import upstream execution totals.

With a connected session, an empty system prompt inherits the active instruction;
a nonempty prompt replaces it. Without a connected session an empty prompt remains
empty. Use stable tool representation and JSON guidance where appropriate. The
image-review recipe defines all stages in its first system instruction and requests
a stage in each new user message. If a receiving node supplies different system
instructions, those instructions remain authoritative even if reuse is lost. The extension
does not silently downgrade system instructions to user text or retain obsolete
upstream authority. No provider-independent later-system/developer transition is
assumed.

Direct/Agent transitions retain canonical conversation and current tool
authorization; each node's current mode and configuration remain independent.
Added/removed schemas, projected tool history, reasoning conversion,
repair requests, finalization and compaction can make the provider representation
incompatible. Rejected answers and request-only instructions are not retained
merely to chase cache hits. A new compacted request establishes a new boundary;
compaction is not suppressed to retain cache.

Temporary branches remain independent snapshots. Automatic prefix caches do not
grant exclusive residency; another request may evict or advance an engine's
resident state. No mutable provider slot/handle is shared or reserved by this
implementation. Persistent branches retain revision-conflict checks.

A session link can bypass Unload and image/resource nodes; normal data links must
still establish the intended execution order. The current adapters do not safely
park/restore physical KV state across unloading. Unload invalidates observed live
state, while preserving canonical data and requested resource reclamation.
External provider restarts or same-name weight/template changes may not be
observable before dispatch; best-effort status is not a guarantee against them.
No cache-miss retry, server restart, global cache clear or slot-save operation is
automatically introduced. See the correction report for provider-version evidence
and the exact live qualification status.

Optional Debug Config lifecycle logging uses INFO, known incompatibilities use WARNING, and DEBUG
progress is rate-limited to at most once per ten seconds. Logs do not include
user prompts, credentials or raw session content. Explicit effective prompt
tracing may expose confidential system instructions to local logs; it defaults
OFF. Debug configuration is never inherited through session sockets.

### Session operations and commit semantics

Without a connected session, enable **memory** to persist/continue a conversation. The session
menu can create a new empty session, select an existing saved session to continue,
filter the list and delete a saved session after confirmation. A newly created
session initially appears as **New Session** and receives a timestamp label after
the first successful saved run. Selection changes the session ID
used by the next execution; it does not merge histories. “New Session” is not a
fork/branch operation and does not copy the selected transcript. To preserve an
alternative, keep the source session and start a fresh one; there is no
automatic transcript branch.

Saved Generate sessions are global within the current ComfyUI user storage.
Every Generate node can browse/select them, see their JSON-plus-media size, or
explicitly delete one after confirmation. Existing IDs and storage locations
remain unchanged: `generate/<owner>/<session>.json`. The owner prefix is a
storage namespace, not a restriction on Generate session visibility. Legacy
chat/agent session operations remain owner-scoped.

The selected saved ID survives reloads and duplicate workflows. Workflow rename,
move or deletion never deletes its sessions. Nodes normally start with different
selections; selecting the same saved ID intentionally shares history. A separate
hidden `session_owner` isolates temporary state and attachment reuse. Duplicate
node owners are reassigned without changing the selected saved conversation.
Automatic retention, disk quotas, pinning and workflow-driven cleanup are not
implemented; cleanup is explicit. Compaction does not reclaim saved history.

Session file operations use an async file lock. After
the conversation context exits normally, the updated entry is serialized to a
temporary file, flushed, fsynced, and atomically replaced. An exception or
cancellation before normal exit does not perform that commit. A successful turn
appends the user/assistant exchange and run metadata; Agent transcripts preserve
the assistant tool calls and corresponding results.

When compaction is active, the checkpoint is saved as a request-view boundary
and summary while the original transcript remains available. It is not a
destructive rewrite. Changing incompatible checkpoint representation can
invalidate the checkpoint while preserving raw messages. Session persistence,
checkpoint compatibility, current tool authorization and usage measurement are
separate contracts; see the distinction below.

Long conversations are not shortened by default. To enable compaction, connect
**LLM Context Management** to Generate and enable it. A positive
`max_context` enables proactive threshold planning; the configured buffer can be
a percentage such as `15%` or a whole-token count above 100. `keep_recent_tokens`
sets an approximate recent-history target. These are planning controls, not
provider-enforced limits.

Proactive compaction considers eligible older, complete turns. The active user
turn and its Agent tool-call/result exchange are indivisible. Current prompt,
complete readable attachments, image, instructions, workflow context and
authorized schemas remain protected in the final generation. Summaries receive
eligible prior history, not transient current attachments or the active turn.
If there is no eligible useful history, ordinary generation proceeds rather than
failing on an estimate. Compaction is lossy and can cause the provider to rebuild
prompt cache.

Output-format guidance, schema content, images and image configuration are part
of the outgoing request representation. Changing them can invalidate compatible
usage anchors or checkpoint representations; estimates remain advisory for
multimodal requests.

For session-backed sampled media, canonical history retains exact image content
while request projections may deduplicate repeated inline references. The
session-media envelope is runtime-signed; a runtime output string is not portable
across ComfyUI restarts. Saved canonical content remains available through the
session selector.

When a generation is genuinely rejected for context overflow, enabled management
may attempt one meaningful older-history reduction and retry generation once.
An identical request is not retried, and there is no recursive/indefinite retry.
The retry occurs at the generation boundary: completed tool calls and results
remain in the active request, and side effects are not repeated. With unknown
capacity, proactive threshold planning is unavailable, but one meaningful
reduction can still follow an actual provider rejection. If no history can be
reduced or the retry fails, execution stops with the provider error. A failed
summary or cancellation does not commit a partial session turn.

The transcript remains intact on disk; a checkpoint defines a shortened request
view. Session files are unencrypted under `ComfyUI/user/llmclient/sessions`.
They may retain prompts, images, reasoning, tool exchanges and retrieved
passages. Session identifiers may appear in workflows; session contents do not.
Disabling memory does not delete sessions. Direct attachment text and automatic
workflow context are request-only and are not added to transcript/checkpoint
content, but responses may disclose information derived from them.

Providers may shift or truncate context internally without reporting it. A
successful response or measured token count does not prove that an unknown
backend retained every input token. Backend-specific settings such as llama.cpp
`n_keep` are not universal guarantees and are not sent indiscriminately to other
providers.

### Workflow context, inspection and compatibility

Workflow inspection and automatic workflow context are independent, opt-in
features. `inspect_workflow_tool` on Agent Config permits the Agent to request
an inspection; `include_workflow_context` on Context Management attaches one
compact snapshot to Generate. Both are off by default. The automatic snapshot is a deterministic suffix on
the effective system message (or the system message when none was supplied).
It is not a synthetic user turn and is not stored in transcript, widget text or
compaction checkpoint. Dynamic context is not persisted or summarized.

Inspection history is append-only. Old inspection exchanges can remain in later
requests even after disabling new inspection; start a new session if those
historical results must be excluded. Native tool exchanges projected for JSON or
automatic fallback are transformed in the outbound request only; stored call
and result records remain unchanged. The active application policy is restored
into the request if compaction removed its event, then local policy metadata is
stripped before provider submission.

Checkpoint representation compatibility is not execution authorization:
registration strategy, invocation protocol, base system instructions and
advertised schemas affect the checkpoint signature. Dynamic availability
changes can change the schema set; for example, `search_documents` appears only
when retrieval is available. Current permissions are recalculated for each
execution. Permission-only changes can preserve a checkpoint if its represented
schemas and guidance remain compatible, but cannot authorize from an old
summary or event. Usage anchors are separately checked against model/tools and
the full outbound-prefix digest; a reusable checkpoint does not establish
compatible token accounting. A legacy combined policy signature can be
invalidated once conservatively while raw transcript content is retained.

On the current ComfyUI executor, graph data is unavailable during input
fingerprinting. Generate conservatively disables node-output reuse for session
correctness, with or without workflow features and even with fixed seeds; other
nodes remain cacheable. A changed system prefix may still affect provider-side
prompt/KV cache. The targeted Windows Python 3.13.7
gh-160429 transport-cleanup backport is an independent host compatibility
measure, not a context-token guarantee.

Connected direct files are complete required references, re-read each execution,
and never shortened or removed to fit. They are not saved as raw attachment
messages. For file modes, limits and upload behavior, see
[Agent tools](agent-tools.md#tools-and-controls) and
[Security: filesystem, uploads and archives](security.md#filesystem-uploads-and-archives).

## Pinned upstream design reference

The design comparison is OpenCode revision
[`2b296cabc843fb76e7d65c53e10ce29833630aa1`](https://github.com/anomalyco/opencode/tree/2b296cabc843fb76e7d65c53e10ce29833630aa1),
not a dependency or a claim of parity. Inspected paths include
`packages/core/src/session/compaction.ts`,
`packages/core/src/session/usage.ts`,
`packages/core/src/util/token.ts`,
`packages/ai/src/protocols/openai-chat.ts`,
`packages/ai/src/protocols/anthropic-messages.ts`,
`packages/ai/src/provider-error.ts`, and its session/sidebar context display.
The useful principles are measured-prefix accounting, non-overlapping usage
categories, and separating planning estimates from actual overflow.

This project does not import OpenCode's session infrastructure, background
summaries, prompt-cache lifetime machinery, default reserve/retained-tail values,
assumed unknown context window, automatic output-limit reduction, or broad
bare-HTTP-error overflow heuristic. It retains its own checkpoints, explicit
output setting, attachment protection, compatibility handling and authorization
boundary.

## Implementation and regression anchors

Implementation owners: `core/context.py` (estimation, usage digest and
compaction), `core/stats.py` (completed usage and display provenance),
`providers/client.py` (normalization and provider errors), `core/agent/engine.py`
(Agent generation boundary), and `nodes/generate.py` orchestration. Offline tests:
`tests/test_context.py`, `tests/test_context_corrections.py`,
`tests/test_agent.py`, `tests/test_agent_policy.py`, and
`tests/test_memory.py`. For the changed-Python installed-host acceptance cases
and the explicit environmental boundaries, see
[Testing: current Generate verification](development/testing.md#current-generate-verification-evidence-and-boundaries).
