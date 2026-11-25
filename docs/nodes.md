# Node reference

### LLM Provider

- `base_url` — OpenAI-compatible API root; `/v1` appended if missing.
- `model` — combo filled by **Test Connection**. The probe auto-detects the
  server profile (Strata / llama.cpp / vLLM / generic) and caches models, context
  size, and vision flags in `providers.json`; also filled on first execution.
  The cache is stored automatically in `llmclient/providers.json` under
  ComfyUI's user directory. An existing cache in the plugin directory is
  automatically copied on first use and left in place. Optionally, set
  `COMFYUI_LLMCLIENT_CACHE_PATH` before starting ComfyUI to use another
  directory instead; that directory has its own cache.
  The button label reports the result, e.g. `OK (3 models · llamacpp ·
  8192 ctx)`.
- Output: `model` handle for LLM Chat / LLM Agent / LLM Unload.

### LLM Chat

The reply is available as an output when generation finishes; it is not displayed live.

- `prompt`, optional `system_prompt`, optional `image`.
- `vision` — `auto` checks known capabilities, `enabled` forces image input,
  and `disable` rejects connected images.
- `model_config` — optional sampling overrides (see LLM Model Config).
- `reasoning_effort` — empty defaults to `medium`; provider-specific levels
  only (`low`, `medium`, `high`, `xhigh`, ...), invalid values are rejected
  by the server.
- `seed` — `-1` = random.
- `memory` and `sessions` — optionally save and continue a conversation; see
  [Conversation memory](conversation-memory.md).
- `context_management` — optional long-conversation compaction settings.
- `include_workflow_context` — advanced Boolean, off by default. When enabled,
  appends bounded, sanitized current execution context to the outbound system
  message. This is separate from the Agent inspection tool.
- Outputs: `output`, `reasoning` (thinking trace when the model emits one),
  and `stats` (request and token statistics).

### LLM Agent Config

Purpose and tools for the LLM Agent.

- `system_prompt` — the agent's job and rules. Empty = built-in generic
  agent instructions. Not tied to image gen: write any task (prompt
  authoring, summarization, research, code...).
- `output_format` — `text`, or `json` (final answer forced to a single JSON
  object; pair with LLM Pattern Extract). `json_hint` lists the required
  keys, e.g. `positive, negative, seed, steps, cfg, sampler, scheduler`.
- `assets_tool`, `web_tool`, and `allow_local_web` — control access to local
  model and web tools. `inspect_workflow_tool` enables the independent,
  read-only graph-inspection tool and defaults off; it is recommended for
  workflow-dependent tasks because the Agent can request only relevant details.
- `include_workflow_context` — advanced Boolean, off by default; adds compact
  execution context to the request without an agent tool loop.
- `tool_registration`, `tool_mode`, and `max_iterations` — advanced
  registration and tool-calling settings. Registration defaults to `dynamic`;
  see [tool registration](tool-registration.md) for the three modes.

See [agent tools](tools.md) for available tools, configuration, and security.
See the [workflow context guide](workflow-context.md) for inspection schemas,
scope, examples, and limitations.

### LLM Agent

Agentic loop: model → tool calls → results → ... until a final answer.
The final answer is available when the run finishes; text is not displayed live.

- `model`, optional `agent_config` (unconnected = generic agent, all tools
  on), `prompt`, optional `model_config`, `image`, `reasoning_effort`, `seed`.
- `vision` — like LLM Chat, `auto` rejects images for models detected as
  text-only; `enabled` forces it, and `disable` rejects images. Only the first image in a batch is sent.
- `memory` and `sessions` — optionally save and continue a conversation.
- `context_management` — optional long-conversation compaction settings.
- Workflow inspection/context are configured on **LLM Agent Config**; Chat
  does not run an agent loop or expose an inspection tool. Chat has only the
  advanced `include_workflow_context` control.
- Outputs: `output` (final answer), `reasoning`, and `session` — the full
  transcript (JSON) of every assistant turn, tool call and tool result.
  Wire `output`/`session` to any text viewer. When an image is connected,
  the session includes its encoded image data. `stats` reports request and
  token statistics.

Example: ask *"write a positive/negative prompt pair for a night cityscape,
use local LoRAs that fit and include their trigger words"* with
`output_format=json` + `json_hint=positive, negative` → feed the output to
LLM Pattern Extract → CLIP Text Encode.

### LLM Pattern Extract

Fans one LLM output string out into labeled sockets — replaces chained
regex nodes.

- `text` — text to parse when the optional `text_input` socket is unconnected.
- `text_input` — connect a string, such as LLM Chat / LLM Agent `output`;
  when connected, it takes precedence over the text box, even if empty.
- `mode` — `json` (key path per line; empty = label, dots for nesting like
  `sampler.name`) or `regex` (named group `(?P<value>...)` or group 1;
  prefix `(?s)` for multiline).
- `patterns` — one `label = pattern` per line; visible sockets follow the
  labels (max 12). `#` lines are comments. Connected legacy sockets remain
  visible to avoid disconnecting existing workflows.
- `on_missing` — `continue` returns empty strings for missing matches or
  invalid JSON; `block` skips downstream nodes if any configured value is
  missing or blank. Other independent workflow branches can still run.
  Invalid regex patterns remain configuration errors.
- JSON may be fenced in a `json` code block or surrounded by prose.

### LLM Model Config

Optional sampling and request overrides. `-1` = provider default for `temperature`,
`top_p`, `top_k`, and `max_output_tokens`. The advanced `max_tokens` input
supports older workflows when `max_output_tokens` is unset. `max_context`
specifies the context-window size for context management; it does not change
the provider's configuration. `reasoning_effort` lives directly on LLM
Chat / LLM Agent instead. `timeout_seconds` defaults to 300 and limits each
complete model request, including streaming; increase it for slow models.
For the agent this applies separately to each model turn, not the entire run.
An unconnected config also uses 300 seconds.

### LLM Context Management

Connect this optional node to Chat or Agent and enable it to compact long
conversations. `strategy` currently supports `compaction`; `buffer` reserves
context as a percentage or token count, and `keep_recent_tokens` controls
the approximate recent history retained with the summary. Compaction requires
positive `max_context` and `max_output_tokens` in LLM Model Config. See
[Conversation memory](conversation-memory.md) for limitations,
reasoning replay, cache behavior, and statistics.
