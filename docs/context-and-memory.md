# Context and conversation memory

This guide describes context accounting, compaction and persisted conversations
for Chat and Agent. The provider determines actual request usage and capacity;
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

Statistics distinguish completed usage from planning. `Context` prefers the
latest completed provider prompt usage; an estimate is marked `~` and identifies
its source. `Last request plan` describes the latest outbound attempt, even when
it did not complete, and is explicitly retrospective planning—not certified
preflight. Missing categories remain `N/A`; no billing amount or capacity is
derived from a token estimate.

The current provenance vocabulary is precise:

| Provenance/display | Meaning |
| --- | --- |
| `provider-measured` / `measured completed prompt` | A completed request supplied usable inclusive prompt usage. |
| `provider-measured prefix + estimated suffix` | A compatible prior measured prefix is reused; newly appended request content is estimated. The result is approximate overall. |
| `estimated` / `estimated completed request (no provider prompt usage)` | No compatible measured prompt count was available; local heuristic only. |
| `unknown (no completed request)` | There is no completed prompt measurement or completed request estimate to report. |

These terms describe context input planning and must not be confused with the
separate `Input`, `Output`, `Reasoning`, `Cache Read`, `Cache Write` and `Total`
statistics. Token category sums remain unknown (`N/A`) if a required component
is missing; text-based display estimates carry `~`. The plan is the last
outbound request's estimate, not necessarily the latest completed measurement.

## Limits and overflow behavior

`max_context` is the user's management target. A positive value does not configure
the provider and does not make the local count authoritative. `max_context=-1`
means unknown unless applicable reliable capacity metadata is already available;
unreliable cached context metadata is not promoted to a limit. Unknown capacity
has no invented utilization percentage.

An approximate count—whether fully estimated or measured-prefix-plus-estimated
suffix—must never prevent generation. This applies when Context Management is
disconnected, disabled or enabled; to mandatory attachments, transformed Agent
requests, workflow context, summary planning and post-compaction requests. There
is currently no certified exact full-request preflight API for all supported
providers and multimodal/tool payloads. A measured anchor is a retrospective
provider measurement of a prior compatible request, not an exact count of a
changed request. A positive target therefore cannot be strictly enforced before
generation based on estimates alone.

The provider's genuine context rejection remains authoritative. `providers/client.py`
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

Enable **memory** on Chat or Agent to persist/continue a conversation. The session
menu can create a new empty session, select an existing saved session to continue,
filter the list and delete a saved session after confirmation. A newly created
session initially appears as **New Session** and receives a timestamp label after
the first successful saved run. Selection changes the session ID
used by the next execution; it does not merge histories. “New Session” is not a
fork/branch operation and does not copy the selected transcript. To preserve an
alternative, keep the source session and start a fresh one; there is no
automatic transcript branch.

Session IDs combine an owner ID and session ID. Duplicate Chat/Agent nodes sharing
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
**LLM Context Management** to Chat or Agent and enable it. A positive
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
features. `inspect_workflow_tool` permits the Agent to request an inspection;
`include_workflow_context` attaches one compact snapshot to Chat or Agent Config.
Both are off by default. The automatic snapshot is a deterministic suffix on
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
fingerprinting. Opting in to automatic workflow context on Chat, or either
workflow option on Agent Config, disables cached output reuse for those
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
(Agent generation boundary), and Chat/Agent node orchestration. Offline tests:
`tests/test_context.py`, `tests/test_context_corrections.py`,
`tests/test_agent.py`, `tests/test_agent_policy.py`, and
`tests/test_memory.py`. For the changed-Python installed-host acceptance cases
and the explicit environmental boundaries, see
[Testing: outstanding installed-host acceptance](development/testing.md#outstanding-installed-host-acceptance).
