# Node reference

This is the authoritative reference for the thirteen classes registered by
`nodes/registry.py`. Inputs below use their public socket/widget names; optional
means the socket may be left unconnected. “Model” sockets carry custom provider
or config objects, not strings. Responses become available when execution
finishes, not as live canvas text.

## Provider and generation

### LLM Provider

Node ID: `LLMProvider`.

Inputs: `base_url` (string, default `http://127.0.0.1:8080/v1`; `/v1`
is appended if missing), `model` (combo from cache; initially
`(run Test Connection)`). Output: `model` (`LLM_PROVIDER`). **Test
Connection** refreshes the model list and detects supported-server profile
metadata. **Manage API Keys** stores credentials outside workflows.

### LLM Model Config

Node ID: `LLMModelConfig`.

Inputs: `temperature` (-1, -1..4, step .01), `top_p` (-1, -1..1, step
.01), `top_k` (-1, -1..1000), optional `max_output_tokens` (-1, -1..1,000,000),
optional advanced `max_context` (-1, -1..10,000,000), optional advanced legacy
`max_tokens` (-1, same range), and `timeout_seconds` (displayed as
`timeout`; 300, 1..86,400).
`-1` leaves provider defaults in effect; `max_tokens` is used only when
`max_output_tokens` is unset. `max_context` is a local capacity/management
target, not a provider setting. Output: `model_config` (`LLM_MODEL_CONFIG`).

### LLM Chat

Node ID: `LLMChat`.

Inputs: required `model`, `prompt` (multiline, empty default); optional
`model_config`, `system_prompt` (empty), `context_management`, `image`,
`files`, `memory` (false), `sessions` (empty), and advanced
`include_workflow_context` (false). Advanced `vision` is `auto` (default),
`enabled`, or `disable`; `reasoning_effort` defaults to `medium` (blank also
means medium); `seed` defaults to -1 (random/omitted). Auto rejects images
when cached provider metadata explicitly marks that model text-only; enabled
forces image input, while disable rejects them. Batch images are sent together
in order for joint analysis; see [Multiple images](multiple-images.md). Outputs:
`output`, `reasoning` (when provider returns it), `stats`.
Advanced `output_format` defaults to `text` and also supports `json`. Optional
`json_schema` is multiline schema text; when nonempty it is parsed and validated
for JSON output, while empty means strict JSON parsing without schema validation.
`json_enforcement` is `auto` (default), `native`, or `local`; `json_retries`
defaults to 1 (range 0..3). These controls apply to both Chat and Agent.
Files are complete direct references; Chat does not perform RAG or tools.
Sockets: `model`=`LLM_PROVIDER`, `model_config`=`LLM_MODEL_CONFIG`,
`context_management`=`LLM_CONTEXT_MANAGEMENT`, `image`=IMAGE,
`files`=`LLM_DOCUMENTS`; outputs are STRING.

### LLM Agent Config

Node ID: `LLMAgentConfig`.

Inputs: `system_prompt` (empty means built-in generic agent), `output_format`
(`text` default or `json`), optional multiline `json_schema`
(empty), `json_enforcement` (`auto` default, `native`, or `local`),
`json_retries` (1, range 0..3), `assets_tool` (true), optional `inspect_workflow_tool` (false),
`web_tool` (true), optional `allow_local_web` (displayed as
`allow local network access`; false), optional advanced
`tool_registration` (`dynamic` default, `static`, `discovery`), advanced
`tool_mode` (`auto` default, `native`, `json`), advanced `max_iterations`
(18, range 1..64), optional `rag_config`, and advanced optional
`include_workflow_context` (false). Output: `agent_config`
(`LLM_AGENT_CONFIG`). Tool registration affects advertised schemas; it never
grants authorization. See [Agent tools](agent-tools.md).
Optional `rag_config` has type `LLM_RAG_CONFIG`.

### LLM Agent

Node ID: `LLMAgent`.

Inputs: required `model`, `prompt`; optional `model_config`, `agent_config`,
`context_management`, `image`, `files`, `memory` (false), `sessions` (empty).
Advanced `vision`
(`auto`), `reasoning_effort` (`medium`), and `seed` (-1) behave as in Chat.
With files and no RAG config, full readable references are sent; a valid RAG
config enables retrieval. Invalid connected RAG settings fail explicitly.
Outputs: `output` (final answer), `reasoning`, `session` (JSON transcript of
assistant turns, tool calls/results; encoded image content can be included),
and `stats`.
Sockets: `model`=`LLM_PROVIDER`, `model_config`=`LLM_MODEL_CONFIG`,
`agent_config`=`LLM_AGENT_CONFIG`, `context_management`=`LLM_CONTEXT_MANAGEMENT`,
`image`=IMAGE, `files`=`LLM_DOCUMENTS`; outputs are STRING.

## Files and retrieval

### Load Files

Node ID: `LLMLoadDocuments`.

Inputs: optional `file_path` (empty; server-local file/directory or uploaded
input descriptor). Output:
`files` (`LLM_DOCUMENTS`). Upload controls place files under ComfyUI input;
the Python node interface resolves supported path aliases. See
[Files and RAG](files-and-rag.md).
The UI buttons are **Choose file to upload** and **Choose folder to upload**;
either places selected supported entries in a generated
`ComfyUI/input/llm_documents/<id>/` subfolder and sets `file_path` to
`input:llm_documents/<id>`.

### LLM RAG Config

Node ID: `LLMRagConfig`.

Inputs: `embedding_model` (dynamic combo; local path or installed/preset
model), `top_k` (5, 1..20), `device` (`GPU` default or `CPU`). Output:
`rag_config` (`LLM_RAG_CONFIG`). Connect to Agent Config, not directly to
Agent. Presets live under `ComfyUI/models/llm_embeddings`.
The dynamic combo initially offers **Local path / local model** with
`embedding_model_path` (string, empty default); installed and preset options
reflect local model availability.

## Memory and parsing

### LLM Text Preview

Node ID: `LLMTextPreview` (display name **LLM Text Preview**, category
**LLM Client**).

Required input: `text` (`STRING`, force-connected). Output: `text`
(`STRING`), an exact passthrough of the original input. This is a terminal
output node (`is_output_node = true`) with a read-only text preview; it does not
call a provider or model. Preview counts and size limits, clear/copy behavior,
and workflow serialization details are in the [Text Preview guide](text-preview.md).

### LLM Context Management

Node ID: `LLMContextManagement`.

Inputs: `enabled` (false), `strategy` (`compaction`), `buffer` (`15%`;
positive bare values below 100 mean percent; bare 100 is invalid; values above
100 must be whole-number tokens. A `%` suffix means percent and must be below
100), `keep_recent_tokens`
(2048, 0..1,000,000). Output: `context_management`. Connect to Chat or Agent.
It optionally compacts eligible old history; it does not truncate current
attachments. Output type: `LLM_CONTEXT_MANAGEMENT`. Context planning details are in
[Context and memory](context-and-memory.md).

### LLM Pattern Extract

Node ID: `LLMPatternExtract`.

Inputs: `text` (empty), optional connected `text_input` (takes precedence,
even if empty), `mode` (`json` default or `regex`), `patterns` (default
`positive_prompt =` and `negative_prompt =`), optional `on_missing`
(`continue` default or `block`). One `label = pattern` per line; `#` lines
are comments; maximum 12 patterns/sockets. JSON patterns are key paths (empty
uses label; dots traverse nested objects). Regex extracts named group `value`
or group 1; prefix `(?s)` for multiline. Underlying outputs are `field_1`
through `field_12`; visible labels follow configured pattern labels.
`continue` fills missing values with empty strings; `block` blocks
downstream execution if a configured value is missing/blank. Invalid regex
configuration remains an error.

### LLM Typed Pattern Extract

Node ID: `LLMTypedPatternExtract`. Inputs: `text` (empty), optional connected
`text_input` (takes precedence), and `patterns`. It accepts one to twelve
`label : TYPE = path` declarations, at most three per type; unused types may
be omitted. Outputs are three fixed groups of `STRING`, `INT`, `FLOAT`, and
`BOOLEAN`, with original indices 0–3 unchanged. Unconfigured slots block their
consumers instead of returning placeholders. All use genuine backend socket types;
the legacy extractor remains twelve STRING outputs. See
[Typed Pattern Extract](typed-extraction.md).

## Model lifecycle

### LLM Unload

Node ID: `LLMUnload`.

Inputs: required `model`, `mode` (`offload_vram_to_ram` default;
`release_all`; `wake_up`), optional passthrough `text`. Outputs: `status`,
`text`. Connect completed Chat output to `text` and use this node's text
downstream to order operations. Each provider command has a 30-second timeout;
support varies by server. vLLM supports sleep level 1 (weights to RAM), level 2
(discard), and wake with `--enable-sleep-mode` and `VLLM_SERVER_DEV_MODE=1`.
llama.cpp supports `/models/load` and `/models/unload` in router mode
(`--models-dir`). Strata supports `release_all` and `wake_up` when its version
provides `/unload` and `/load`; wake loads ahead of a request and the next
request loads automatically. Strata does not support `offload_vram_to_ram`.
Unsupported operations fail clearly.

### Free ComfyUI Models

Node ID: `LLMFreeComfyModels`.

Inputs: required type-matched `anything`, `mode` (`free_vram` default or
`free_vram_and_ram`). Outputs: unchanged type-matched `anything`, `status`.
This acts on ComfyUI-managed models, not external LLM servers. `free_vram`
unloads managed models and clears unused device cache; `free_vram_and_ram`
also runs Python garbage collection for unreferenced objects. It does not
clear workflow caches or guarantee referenced weights leave RAM; ComfyUI may
reload models later. Use the passthrough output to order cleanup.

## Compatibility aliases

Visible current inputs are Chat/Agent `files` and Load Files `file_path`.
Legacy Agent `documents`, loader `document_path`, and workflow-context aliases
are API/workflow migration compatibility paths, not additional visible current
widgets. Conflicting canonical and legacy file values fail validation.
