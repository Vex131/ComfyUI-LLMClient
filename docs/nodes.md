# Node reference

The registry in `nodes/registry.py` exposes exactly twelve public node IDs. IDs and display names are workflow contracts. `Generate` is the sole generation node; it returns `output`, `reasoning`, `session`, and `stats` as STRING outputs.

## Provider and generation

### LLM Provider

ID: `LLMProvider`. Inputs: `base_url` (default `http://127.0.0.1:8080/v1`; `/v1` is appended if missing) and `model` (initially prompts to test connection). Output: `model` (`LLM_PROVIDER`). Test Connection refreshes models and supported-server metadata. Manage API Keys stores credentials outside workflows.

### LLM Model Config

ID: `LLMModelConfig`; output `model_config` (`LLM_MODEL_CONFIG`). Defaults: `temperature=-1`, `top_p=-1`, `top_k=-1`, `max_output_tokens=-1`, `timeout_seconds=300`. Temperature/top-p/top-k and output-token values of -1 leave provider defaults in effect. There are no public `max_context` or `max_tokens` inputs. 

### LLM Generate

ID: `LLMGenerate`. Required input: `model` (`LLM_PROVIDER`). Optional inputs: `model_config`, `agent_config`, `context_management`, `image`, `files`, `system_prompt_input`, `prompt_input`, and `session`. The prompt inputs are dedicated STRING sockets labeled `system_prompt` and `prompt`. Each connected value overrides its local multiline editor (including an empty string); disconnected editors retain their drafts. Both editors default to empty; `json_schema` is also empty, optional, and connectable. Outputs, in order: `output`, `reasoning`, `session`, `stats` (all STRING).

The socket-only `session` input inherits canonical conversation state and identity
from another Generate node. It is distinct from the local `sessions` selector.
Every successful Generate returns its updated canonical session, with memory on
or off. Memory controls persistence, not inherited history. The session STRING is
now a versioned object (`entry.messages`, not the former request-message array).
See [session combinations, conflicts and migration](context-and-memory.md#connecting-generate-sessions).
Generate output caching is conservatively disabled, including fixed seeds, to
keep inherited snapshots and persistent revisions correct.
Provider-cache continuity is automatic and best-effort, including with memory
off. Legacy `cache_policy` values are ignored. A connected session with an empty
system prompt inherits its prior system instruction; a nonempty one replaces it.
Cache incompatibility never by itself fails generation. Pending inheritance
through opaque STRING sources leaves a clearly labeled editable fallback target
when memory is enabled; runtime persistent identity overrides it.

Generate can run direct mode or, when Agent Config is connected, the existing agent engine. Direct mode makes generation requests without an agent loop, tools, or agent guidance. Agent Config enables the configured tool loop. In either mode, connected files are complete references unless RAG is configured through Agent Config. Images in a batch are sent together in order; see [Multiple images](multiple-images.md).

The session controls provide create/select/list/filter/delete operations. New sessions receive generated timestamp labels; rename is not supported. Memory defaults off, sessions are selected through the session control. Seed defaults to -1 (random/omitted) and supports -1 through 2147483647; `control_after_generate` retains its normal behavior.

Generate owns `reasoning_effort` (default `default`, which omits the request override) and `image_labels` (true, shown when an image is connected, before memory). Raw API callers must supply `image_labels` explicitly. Advertised reasoning modes and custom values use one control.

The automatic [live execution footer](execution-status.md) shows stages, total
elapsed time, request/iteration information and generated usage. Provider-reported
tokens are distinguished from partial measurement and character fallback; speed
is shown only when measurable during generation. This adds no public inputs or
configuration widgets. Status is runtime-only, does not stream generated text,
and does not force cached nodes to execute.

JSON controls: `output_format` is `text` (default) or `json`; text ignores JSON settings. A nonempty schema is mandatory validation input in JSON mode; empty schema means strict JSON parsing without schema validation. `json_enforcement` is `auto` (default), `native`, or `local`; retries default to 1 (range 0–3). See [Structured output](structured-output.md).

## Configuration nodes

### LLM Context Management

ID: `LLMContextManagement`; output `context_management` (`LLM_CONTEXT_MANAGEMENT`). Defaults: `max_context=-1`, `auto_compaction=false`, buffer `15%`, `keep_recent_tokens=2048`, `include_workflow_context=false`. Capacity discovery/planning remains active with compaction off. Buffer is proactive planning headroom, not a hard limit; `keep_recent_tokens` is used only for compaction planning. See [Context and memory](context-and-memory.md).

### LLM Agent Config

ID: `LLMAgentConfig`; output `agent_config` (`LLM_AGENT_CONFIG`). It contains only tool registration (`dynamic`, default; `static`; `discovery`), protocol (`auto`, default; `native`; `json`), and controls for `assets_tool=true`, `inspect_workflow_tool=false`, `web_tool=true`, `allow_local_web=false`, and `max_iterations=18`, plus optional `rag_config`. It does not own general generation settings, prompts, output format, or workflow-context settings. Registration controls advertised representation; authorization is checked separately at invocation. Empty enabled-tool configurations remain in their selected strategy.

### LLM RAG Config

ID: `LLMRagConfig`; output `rag_config` (`LLM_RAG_CONFIG`). Inputs: local `embedding_model`, `top_k` (5, range 1–20), `device` (`GPU` default or `CPU`). Connect to Agent Config. Presets are under `ComfyUI/models/llm_embeddings`.

## Files and other utility nodes

### Load Files

ID: `LLMLoadDocuments`; input `file_path` (optional, empty); output `files` (`LLM_DOCUMENTS`). Upload controls put supported selections under `ComfyUI/input/llm_documents/<id>/` and set `input:llm_documents/<id>`. See [Files and RAG](files-and-rag.md).

### LLM Text Preview

ID: `LLMTextPreview`. Required `text` STRING input; output `text` STRING is an exact passthrough. The read-only preview is bounded and does not serialize execution output into widget/workflow state. See [Text Preview](text-preview.md).

### LLM Pattern Extract

ID: `LLMPatternExtract`. Inputs: multiline `text` (empty), optional connected `text_input` (takes precedence, including empty), `mode` (`json` default or `regex`), multiline `patterns` (default positive/negative prompt declarations), and optional `on_missing` (`continue` default or `block`). Outputs are `field_1` through `field_12`, all STRING; visible labels follow declarations. At most twelve patterns. JSON paths support nesting; regex extracts named `value` or group 1. `continue` returns empty strings for missing values; `block` blocks downstream execution.

### LLM Typed Pattern Extract

ID: `LLMTypedPatternExtract`. Inputs: multiline `text` (empty), optional connected `text_input` (takes precedence), `mode=json`, and multiline `patterns`. Outputs are twelve fixed slots, indices 0–11: three each of STRING, INT, FLOAT, BOOLEAN, retaining the established type/index ordering. Declarations use `label : TYPE = path`; each type fills its slots in declaration order. Unconfigured slots block their consumers. See [Typed extraction](typed-extraction.md).

### LLM Unload

ID: `LLMUnload`. Inputs: required `model` (`LLM_PROVIDER`), `mode` (`release_all` default; `offload_vram_to_ram` (vLLM only)), optional `text` STRING. Outputs, in order: `status` STRING and `text` STRING passthrough. Provider support depends on server; operations have an internal 120-second deadline. llama.cpp must run in router mode; Strata and llama.cpp reload on inference. vLLM requires the sleep/development API and LLMClient restores a known sleep level before generation. Do not manage vLLM sleep concurrently from other clients; if ComfyUI restarts while vLLM sleeps, or recovery fails, recover or restart the provider before inference. Existing wake-up workflows must remove that node; unsupported offload selections must be explicitly changed to release_all.

### Free ComfyUI Models

ID: `LLMFreeComfyModels` (display name **Free ComfyUI Models**). Inputs: required `anything` (matched passthrough type) and `mode` (`free_vram` default or `free_vram_and_ram`). Outputs, in order: `anything` (same matched type, unchanged), `status` STRING. It frees ComfyUI-managed models/unused device cache (or also invokes Python garbage collection); it does not control external LLM servers or guarantee referenced weights leave memory.

## Compatibility

The former public Chat and Agent node workflows are manual replacements: there is no automatic graph transform and no retired public Chat/Agent node. Old Chat/Agent session files remain archived on disk but are not auto-imported, merged, or selectable in Generate. Back up/archive them before any manual transition; do not assume old workflows still execute unchanged. Configuration migration markers are Model 6, Agent 6, Context 2, Generate 2. Model v5 scalar reasoning effort and image labels are copied to old Generate nodes connected directly to that config. Removed image limits, resizing, and vision overrides are preserved as legacy metadata but no longer applied by Model Config; use upstream resize nodes where needed. Moved linked controls require manual reconnection, and old API prompts must use the new inputs. Ambiguous raw values and links are preserved for manual reconfiguration; positional values are never silently reinterpreted. Unrelated file and typed-extraction migrations remain preserved.
