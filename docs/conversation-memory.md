# Conversation memory and statistics

Enable `memory` on Chat or Agent to save and continue conversations. Use the
session menu to switch, create, or delete sessions. A new session is labeled
**New Session** until it is saved after a run, when its generated name appears.
Disabling memory does not delete sessions.

Sessions are stored **unencrypted** in `ComfyUI/user/llmclient/sessions` and
may include prompts, images, tool results, and reasoning. Previous messages are
sent to the selected provider. Session contents are not saved in workflows,
but session identifiers are.

For providers that return reasoning, Chat and Agent preserve it with each
assistant message and replay it on later requests. If a provider explicitly
rejects `reasoning_content`, requests are retried without that field; cache
reuse may be reduced. Older sessions cannot reconstruct missing per-message
reasoning, so start a new session for the complete history.

Long conversations are not automatically shortened by default. To enable
compaction, connect **LLM Context Management** to Chat or Agent, enable it,
and connect **LLM Model Config** with positive `max_context` and
`max_output_tokens` values. `buffer` accepts a percentage such as `15%` or
`15`, or a token count above 100 such as `4096`. `keep_recent_tokens` controls
the approximate amount of recent history to retain alongside the summary.

Compaction is lossy. The original session remains on disk; the request view
changes when compaction occurs, so the provider may need to rebuild its prompt
cache. When the provider reports input usage, it is reused as a baseline for
an unchanged request prefix; otherwise the byte-based estimate is
conservative. Estimates are not a guarantee of provider acceptance,
especially for images and tool schemas. If the current
input is too large, or a summary cannot fit, the node reports an error. With a
fixed seed, ComfyUI may reuse a cached result; use `-1` to force a new run.

### Workflow context and inspection

Chat and Agent can attach workflow-aware data to a request without adding it to
saved conversation memory. `inspect_workflow_tool` enables the Agent's
on-demand tool; `include_workflow_context` separately enables automatic
context on Chat or Agent Config. Both are disabled by default. A compact,
deterministic instruction/context suffix is appended to the single effective
system message (or used as the system message if none exists). No synthetic
user message is created. It is not written to session history, transcript,
node widgets, or compaction checkpoints; the configured widget text remains
unchanged.

Conversation decision history remains append-only: complete native or JSON
tool-call/result pairs are preserved together. Static instructions identify
old inspection exchanges as historical, while fresh inspection establishes
current facts. Existing compaction continues to respect safe pair boundaries.
Disabling `inspect_workflow_tool` stops new calls, but does not remove previously
stored inspection results: complete historical exchanges can still be sent on
later turns. Use a fresh conversation to exclude those stored results.
When JSON protocol or automatic native fallback is used, historical native
call/result messages are projected as request-only text; stored native
messages and tool names remain unchanged. Active application tool policy is
reinserted into the request projection if compaction removed its event, and
local policy metadata is stripped before provider submission. Projection and
policy checkpointing are documented in the [implementation report](implementation-report.md).
Registration representation compatibility is tracked separately from current
authorization. Static/discovery permission changes, RAG availability changes,
and local-network permission changes preserve an otherwise compatible checkpoint.
An unchanged grant state adds no duplicate permission event. Old summaries and
old permission events never authorize execution; the current registry does.

Changing the registration strategy, configured invocation protocol, base system
instructions, or advertised schemas invalidates the registration checkpoint
fingerprint. These change the instructions/catalog under which the summary was
formed. Dynamic permission changes can also change schemas or base guidance and
therefore invalidate that fingerprint. Sessions containing only the older combined
`agent_policy_signature` are conservatively invalidated once because it does not
separately identify representation compatibility. Raw transcripts are preserved.
Usage-anchor compatibility is independent: authorization changes discard the
prior anchor, and reuse still requires a matching model/tools/message-prefix
digest. A retained checkpoint does not establish identical token accounting.
See the [focused corrections report](registration-corrections.md).
Old workflow-awareness checkpoints are invalidated once using a version marker;
new compatible version-2 checkpoints can be reused because their compaction
boundaries refer to the same append-only history. Dynamic context is never persisted
or summarized. Provider usage anchors are separate: they reuse measured input
token counts only for a compatible outbound prefix. Anchor reuse remains disabled
for workflow-aware or workflow-history sessions, even when a compaction checkpoint
is reusable. Context budget is reserved
before attachment; stats measure the actual outbound request.

**Caching:** on the current ComfyUI executor, graph data is unavailable during
input fingerprinting. Enabling workflow context on Chat, or either workflow
option on Agent Config, therefore disables cached output reuse for those
opted-in executions, even if the graph is unchanged. Disabled settings retain
normal fixed-seed cache behavior. This is not a global cache disable and does
not remove provider prompt/KV cache costs from a changed system prefix. See the
[workflow context guide](workflow-context.md#cache-behavior) for details.

On Windows with Python 3.13.7, the extension applies the targeted CPython
gh-160429 transport-cleanup backport to the ComfyUI process. It leaves other
Python versions and already-modified asyncio transports unchanged.

Chat and Agent provide a `stats` text output. Token totals include compaction
requests, while steps count normal model requests. Input excludes cache reads
and output excludes reasoning when the provider supplies those breakdowns.
When token breakdowns are unavailable, output and reasoning text token counts
are estimated from UTF-8 bytes (approximately four bytes per token) and marked
`~`; these estimates are approximate and omit tool-call tokens, including in
tool-only turns. Values without
enough data and provider prompt-processing speed appear as `N/A`; an estimated
context size is also marked `~`. TPS uses streamed response timing and
can include network overhead.
