# ComfyUI-LLMClient

Use a local or hosted OpenAI-compatible LLM from ComfyUI workflows. The
extension provides chat, image input, file attachment, document retrieval,
agent tools, conversation sessions, and model-management nodes. It does not
run the language model; connect a compatible server such as llama.cpp, vLLM,
NInfer, Strata, or OpenAI.

## Install

### ComfyUI Manager

Find **ComfyUI-LLMClient** in Manager or install from
`https://github.com/Vex131/ComfyUI-LLMClient`.

### Manual (local/development)

Clone into ComfyUI's `custom_nodes` directory, then install dependencies with
the Python interpreter used by that ComfyUI installation:

```bash
git clone https://github.com/Vex131/ComfyUI-LLMClient.git
python -m pip install -r ComfyUI-LLMClient/requirements.txt
```

Run the commands from `custom_nodes`. For Windows Portable, replace `python`
with `..\..\python_embeded\python.exe`. Restart ComfyUI after installing.
The extension requires a ComfyUI host with the V3 node API (`comfy_api.latest`).

## Quick start

1. Add **LLM Provider** and **LLM Chat**; connect Provider `model` to Chat
   `model`.
2. Enter the OpenAI-compatible API root (for example
   `http://127.0.0.1:8080/v1`), click **Test Connection**, and choose a model.
   Add a credential with **Manage API Keys** only if the server requires it.
3. Enter a prompt, connect Chat `output` to a text viewer or another text
   input, and run the workflow. The completed response is output after
   generation; it is not streamed to the ComfyUI canvas.

For a minimal workflow, use [Chat starter](examples/llm-chat-starter.json).
Connect an image only for a vision-capable model. Generation parameters are
optional through **LLM Model Config**.

## Chat or Agent?

Chat normally sends one generation request; enabled context management can add
compaction or recovery requests. Agent can invoke configured
tools (local model metadata, web, workflow inspection, or document search)
before returning a final answer. For example, connect **LLM Agent Config** to
Agent, enable `assets_tool`, and ask: “Find local LoRAs related to watercolor
and summarize the available trigger metadata.” Agent tool defaults and
authorization are covered in the [Agent tools guide](docs/agent-tools.md).

## Files and document search

Connect **Load Files** to Chat or Agent for direct, complete extracted text.
For retrieval, connect **LLM RAG Config** to Agent Config, select a local
embedding model and CPU/GPU device, and connect files to Agent. Direct mode
does not need embeddings; RAG sends retrieved passages, not the entire
collection, to the generation provider. Review the [files and RAG guide](docs/files-and-rag.md)
before sending private content to a hosted provider.

Examples: [Chat with files](examples/llm-chat-files-starter.json),
[Agent direct files](examples/llm-agent-files-starter.json), and
[Agent RAG](examples/llm-agent-rag-starter.json).

## Structured output

Chat and Agent support `output_format` (`text` by default or `json`), optional
multiline `json_schema` (empty), `json_enforcement` (`auto` by default,
`native`, or `local`), and `json_retries` (default 1, range 0–3). In JSON mode,
a supplied schema is always validated; without one, output is strictly parsed
as JSON. See the
[structured-output guide](docs/structured-output.md), [typed extraction
guide](docs/typed-extraction.md), and [multiple-image example](examples/multiple-images-structured-api.json).

## Nodes and guides

The [complete node reference](docs/nodes.md) documents registered node
schemas, including pattern extraction, conversation/context controls, provider
unload, and ComfyUI model cleanup. Other guides:

- [Agent tools](docs/agent-tools.md)
- [Structured output](docs/structured-output.md)
- [Typed pattern extraction](docs/typed-extraction.md)
- [Text Preview node](docs/text-preview.md)
- [Multiple images](docs/multiple-images.md)
- [Files and RAG](docs/files-and-rag.md)
- [Context and memory](docs/context-and-memory.md)
- [Security](docs/security.md)
- [Architecture](docs/development/architecture.md)
- [Testing and development](docs/development/testing.md)
- Model unloading and ComfyUI memory cleanup are covered in the
  [node reference](docs/nodes.md#model-lifecycle).

For prompt fan-out, see [prompt connections](examples/prompt-connections.md).
For a headless workflow-inspection API payload, see
[workflow-context-api.json](examples/workflow-context-api.json).

## Privacy and license

Credentials are managed outside workflow widgets; session history is stored
unencrypted under `ComfyUI/user/llmclient/sessions`. Direct files and retrieved
passages are sent to the configured generation provider. Web pages, documents,
workflow facts, and tool results are untrusted inputs. See [Security](docs/security.md)
and [Files and RAG](docs/files-and-rag.md). License: [MIT](LICENSE).
