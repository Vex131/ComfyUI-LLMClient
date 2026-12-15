# ComfyUI-LLMClient

Use a local or hosted OpenAI-compatible LLM from ComfyUI workflows. The extension registers thirteen public nodes, with **Generate** as its single generation node. It supports direct generation, optional agent tools, images, files, retrieval, saved conversations, and optional execution-local Debug Config. It does not run the language model.

## Install

### ComfyUI Manager

Find **ComfyUI-LLMClient** in Manager or install from
`https://github.com/Vex131/ComfyUI-LLMClient`.

### Manual (local/development)

Clone into ComfyUI's `custom_nodes` directory and install dependencies with the
Python interpreter used by that ComfyUI installation:

```bash
git clone https://github.com/Vex131/ComfyUI-LLMClient.git
python -m pip install -r ComfyUI-LLMClient/requirements.txt
```

Run from `custom_nodes`. For Windows Portable, use
`..\..\python_embeded\python.exe`. Restart ComfyUI. The extension requires a host
with the V3 node API (`comfy_api.latest`).

## Quick start

1. Add **LLM Provider** and **LLM Generate**; connect Provider `model` to
   Generate `model`.
2. Enter an OpenAI-compatible API root (for example
   `http://127.0.0.1:8080/v1`), click **Test Connection**, and choose a model.
   Add a credential with **Manage API Keys** only if required.
3. Enter a prompt, connect Generate `output` to a text viewer or another text
   input, then run. Output appears after generation; it is not streamed.

Use the empty-by-default, multiline `prompt` and `system_prompt` inputs. Attach
Model Config, Context Management, Agent Config, images, or files only as needed.

## Direct generation and agent tools

With no Agent Config connected, Generate makes direct generation requests: no
agent loop, tools, or agent guidance. Connect **LLM Agent Config** to enable the
existing agent engine and its selected tools. Tool defaults and authorization
are covered in the [Agent tools guide](docs/agent-tools.md).

Generate also has a compact, runtime-only [live status display](docs/execution-status.md):
stage, elapsed time, request/agent iteration, reported generated tokens (or a
clearly identified character fallback), and measurable current generation speed.
It does not stream answer or reasoning text; Text Preview remains final-only.
Context and request-cache metrics share one section. **Live stats** is the only
monitoring switch on Generate. Routine logs default OFF; connect optional
**LLM Debug Config** for lifecycle logs, request/cache diagnostics, profiling or
explicit system-instruction tracing. Tracing can disclose confidential instructions
to local logs and defaults OFF. Debug settings do not travel through sessions.

## Files, images, and retrieval

Connect **Load Files** to Generate for complete readable file references. Agent
Config with an optional RAG Config enables retrieval; direct mode does not
perform RAG. Retrieved passages, like direct file text, are sent to the
generation provider. See [Files and RAG](docs/files-and-rag.md) and
[Multiple images](docs/multiple-images.md).

Connect **Load Video** or **Create Video** to Generate's VIDEO input for
sampled-frame visual understanding. The default uniform sampler covers the
selected segment within the shared frame allowance; it does not send the
original video or audio. See the [sampled-frame video guide](docs/video-support.md)
for settings, limits, sessions and troubleshooting.

## Structured output and configuration

Generate defaults to `output_format=text`; JSON mode supports a connectable
optional schema, `json_enforcement=auto|native|local` (default `auto`), and
`json_retries=1` (range 0–3). Nonempty schemas are required validation input;
empty schema uses strict JSON parsing only. See [Structured output](docs/structured-output.md).

Model Config defaults: temperature/top_p/top_k/max_output_tokens `-1`,
timeout 300 seconds. Generate owns reasoning effort (`default` omits the provider override)
and image labels (enabled for multi-image batches). Vision is automatic; resize large images
upstream using ComfyUI image nodes. Context Management defaults to unknown
capacity (`max_context=-1`), compaction off, 15% planning buffer, and 2048
recent tokens. Capacity discovery remains active when compaction is off; the
buffer is not a hard limit. See [Context and memory](docs/context-and-memory.md).

## Compatibility

Legacy Chat/Agent workflows require manual replacement with Generate; no
automatic graph conversion or retired public Chat/Agent nodes are provided.
Old session files remain archived but are not automatically imported or
available through Generate. Back them up before manual transition. See the
[node reference](docs/nodes.md#compatibility).

## Guides and examples

- [Node reference](docs/nodes.md)
- [Agent tools](docs/agent-tools.md)
- [Files and RAG](docs/files-and-rag.md)
- [Context and memory](docs/context-and-memory.md)
- [Structured output](docs/structured-output.md)
- [Multiple images](docs/multiple-images.md)
- [Security](docs/security.md)
- [Architecture](docs/development/architecture.md)
- [Testing and development](docs/development/testing.md)
- [Prompt connections](examples/prompt-connections.md)

API workflow recipes: [basic](examples/generate-basic-api.json),
[JSON](examples/generate-json-api.json),
[schema](examples/generate-schema-api.json),
[chain](examples/generate-chain-api.json),
[shared system prompt](examples/generate-shared-system-api.json),
[all configs](examples/generate-all-configs-api.json),
[shared debug config](examples/generate-shared-debug-api.json),
[multiple images](examples/multiple-images-structured-api.json), and
[workflow awareness](examples/workflow-context-api.json). Additional recipes
cover image input, documents, RAG, and document-search setup. See
[examples/README.md](examples/README.md) for the list.

## Privacy and license

Credentials are managed outside workflow widgets. Sessions are unencrypted under
`ComfyUI/user/llmclient/sessions`. Prompts, images, documents, and retrieved
passages may be sent to the configured provider. Tool results and workflow facts
are untrusted inputs. See [Security](docs/security.md). License: [MIT](LICENSE).
