# Generate examples

All examples use `LLMGenerate`. Select your own provider URL and model before
executing. API examples contain a `prompt` object for `/prompt`; node-editor
examples contain `nodes` and `links`. They do not include credentials.

| Recipe | Example |
| --- | --- |
| Basic text, Provider → Generate → Text Preview | [API](generate-basic-api.json) |
| JSON without tools | [API](generate-json-api.json) |
| Schema-validated scene prompts and typed extraction | [API](generate-schema-api.json) |
| Ordered multiple-image analysis and structured output | [API](multiple-images-structured-api.json) |
| Agent execution with workflow inspection | [API](workflow-context-api.json) |
| RAG-enabled agent execution | [Node editor](llm-agent-rag-starter.json) |
| Chained Generate nodes | [API](generate-chain-api.json) |
| Shared connected system prompt | [API](generate-shared-system-api.json) |
| All configuration nodes | [API](generate-all-configs-api.json) |
| One Debug Config shared by independent Generate nodes | [API](generate-shared-debug-api.json) |
| Direct files without Agent Config | [Node editor](llm-chat-files-starter.json) |
| Direct files with Agent Config | [Node editor](llm-agent-files-starter.json) |
| Pattern extraction into downstream prompts | [Node editor](prompt-connections.json) |
| Native temporary session continuity (OFF → OFF) | [API](session-temporary-api.json) |
| Inherited persistent identity (ON → ON) | [API](session-persistent-api.json) |
| Initial temporary promotion (OFF → ON) | [API](session-promotion-api.json) |
| Direct → Agent → Direct canonical history | [API](session-direct-agent-api.json) |
| Dragon prompt → typed extraction → image → review → correction | [API](session-image-review-api.json) |

Session recipes use output slot **2** as the next node's `session` input, not as
its prompt. The old `generate-chain-api.json` remains an output-to-prompt recipe,
not conversation inheritance. Each node retains independent configuration.
Replace provider/model placeholders before queueing. For persistent API recipes,
replace the sample `owner:session` values with fresh UUID hex pairs per independent
workflow; downstream inherited identity overrides its local `sessions` value.

The image-review recipe uses one stable system instruction and identical JSON
guidance across WRITE, REVIEW and CORRECT stages. The shared system explicitly
defines those operations; user messages select the next operation. This preserves
a structurally compatible historical prefix without claiming that user-stage
requests have system-instruction authority. Downstream empty system prompts
inherit the first instruction. Continuity is automatic and best-effort; only
provider metrics confirm actual reuse. Changing
system roles, tools, schema, reasoning projection or compacted context can
invalidate it. Do not use this recipe unchanged if each stage requires a genuinely
different system-level policy.

The image-review recipe also requires an installed compatible diffusion
checkpoint and vision-capable LLM. It runs one image generation and one review,
then produces corrected prompts without an automatic loop. Positive/negative
STRING slots from typed extraction are **0 and 4**, preserving the established
interleaved typed output layout. The installed-host acceptance fixture replaces
diffusion with prompt-dependent deterministic image pixels for offline execution;
those pixels are not evidence of visual quality or real diffusion acceptance.

See [Context and memory](../docs/context-and-memory.md#connecting-generate-sessions)
for the memory matrix, ON → OFF → ON exclusions, stale-branch errors, restart
limitations and the session object-format migration. Model unloading does not
discard transferred conversation data; the current lifecycle adapters do not
promise to preserve or restore provider KV cache. Conversation continuity does
not automatically guarantee physical inference-state continuity. Live-qualified
providers/configurations are listed in the
[testing guide](../docs/development/testing.md#live-qualified-session-continuity),
not inferred from OpenAI-compatible API support.

Some existing example filenames retain `chat` or `agent` to avoid breaking
documentation links; their execution nodes are now Generate, not retired nodes.
The shared-system API example uses the installed stock `StringConcatenate` node
as a STRING source. In the editor, Generate's prompt widgets can be used directly,
or connected to any compatible STRING output without an override input.

The image example requires two uploaded images and a vision-capable model. RAG
requires a local embedding model; it does not automatically download one.
Workflow-inspection examples with diffusion nodes are partial workflows: choose
your own models and connections. Inspecting a graph does not load its weights.

The shared-debug example connects one optional **LLM Debug Config** to two
independent Generate nodes. It enables routine INFO logs only; advanced diagnostics
remain OFF. Removing either debug connection disables that node's routine logging.
Sharing the config does not connect session histories or change provider requests.
Old workflows that used Generate's Logs switch must connect Debug Config to
restore routine logging. Effective prompt tracing is opt-in and can disclose
confidential system instruction content in local logs.
