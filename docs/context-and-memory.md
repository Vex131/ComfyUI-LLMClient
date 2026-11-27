# Context and conversation memory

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

The fallback estimate is intentionally inexpensive: roughly four visible
characters per token plus representation/message/tool overhead. Image base64
transport is not counted as ordinary text. A bounded header-only local probe can
estimate visual dimensions; generic allowance is 256 base tokens plus 256 per
512-pixel tile after limiting the longest edge to 2048 pixels. Unknown dimensions
and remote image URLs use 1024 tokens; no remote URL is fetched. Actual visual
encoders differ, so this is not an exact multimodal count.

The normal statistics display contains `Context`, `Steps`, `Input`, `Output`,
`Reasoning`, `Cache Read`, `Cache Rate`, `Total`, a blank line,
`TPS`, `PP`, `TTFT` and `Run Time`. It has no provenance/detail lines.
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

An approximate count—whether fully estimated or measured-prefix-plus-estimated
suffix—must never prevent generation. This applies when Context Management is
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

### Session operations and commit semantics

Enable **memory** on Generate to persist/continue a conversation. The session
menu can create a new empty session, select an existing saved session to continue,
filter the list and delete a saved session after confirmation. A newly created
session initially appears as **New Session** and receives a timestamp label after
the first successful saved run. Selection changes the session ID
used by the next execution; it does not merge histories. “New Session” is not a
fork/branch operation and does not copy the selected transcript. To preserve an
alternative, keep the source session and start a fresh one; there is no
automatic transcript branch.

Session IDs combine an owner ID and session ID. Duplicate Generate nodes sharing
an owner are assigned a new owner to avoid ambiguous ownership. Listing and
deletion are scoped to the node owner and session kind; a node cannot delete
another owner's session. Session file operations use an async file lock. After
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
fingerprinting. Opting in to automatic workflow context through Context
Management or inspection through Agent Config disables cached output reuse for those
executions. This is not a global fixed-seed cache disable. Without workflow
options, normal cache behavior remains; a changed system prefix may still affect
provider-side prompt/KV cache. The targeted Windows Python 3.13.7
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
