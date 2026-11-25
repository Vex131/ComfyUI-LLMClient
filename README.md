# ComfyUI-LLMClient

Use a local or hosted LLM in ComfyUI through an OpenAI-compatible API.
Chat, analyze images, search documents, or use an agent with web and local
model tools. Connect the text output to other nodes in your workflow.

Compatible servers include llama.cpp, vLLM, NInfer, Strata, and OpenAI.
You need a running server or hosted provider; this extension does not run
the chat model itself.

## Install

### ComfyUI Manager

Find **ComfyUI-LLMClient** in Manager, or install from this Git URL:

```text
https://github.com/Vex131/ComfyUI-LLMClient
```

### Manual installation

Clone into your ComfyUI `custom_nodes` directory:

```bash
git clone https://github.com/Vex131/ComfyUI-LLMClient.git
```

Install dependencies with the Python environment used by ComfyUI:

```bash
python -m pip install -r ComfyUI-LLMClient/requirements.txt
```

Run this from `custom_nodes`. On Windows Portable, replace `python` with
`..\..\python_embeded\python.exe`. Restart ComfyUI after installation.

## Quick start

1. Add **LLM Provider** and **LLM Chat**, and connect Provider `model` to
   Chat `model`.
2. Enter your server URL on Provider (for example `http://127.0.0.1:8080/v1`),
   select **Test Connection**, and choose a model. If needed, add a key using
   **Manage API Keys**.
3. Enter a prompt and connect Chat `output` to a text viewer or another text
   input. Run the workflow.
4. Optionally connect an image when using a vision-capable model, or connect
   **LLM Model Config** to adjust generation settings.

The response is available when generation finishes; it is not displayed live.

## Search documents

1. Add **Load Documents** and select or upload your own document or folder.
2. Select an embedding model in **LLM RAG Config** and download it if needed.
   Choose GPU (the default) or CPU for embeddings.
3. Connect RAG Config to **LLM Agent Config**, and connect the documents,
   Agent Config, and Provider to **LLM Agent**.
4. Ask the Agent a question about the documents and connect its `output` to a
   text viewer or another node.

The embedding model is released after each indexing or search operation.
Remote providers receive matching passages and source paths; use trusted
documents and review results. See [document search](docs/document-search.md)
for supported files, limits, and device details.

## Conversation memory

Enable `memory` on Chat or Agent to continue a conversation, and use the
session menu to create, switch, or delete sessions. Turning memory off does not
delete saved sessions.

Sessions are stored **unencrypted** in `ComfyUI/user/llmclient/sessions` and
previous messages are sent to the selected provider. For long conversations,
optional context management can compact history. See
[conversation memory](docs/conversation-memory.md) for storage, compaction,
reasoning, and statistics details.

## Workflow-aware assistance

The Agent can optionally inspect a bounded, sanitized view of the current
execution graph, or Chat/Agent can attach temporary workflow context to a
request. Both are disabled by default; inspection is recommended for
workflow-dependent Agent tasks, while automatic context is an explicit opt-in.
This helps an LLM tailor image/video
prompts or explain connected model and generation settings; it does not run
or change the image-generation workflow. See the
[workflow context guide](docs/workflow-context.md) for setup, tool examples,
privacy boundaries, limits, and known gaps.

## Model memory

On a shared GPU, use **LLM Unload** before image or video generation and
**Free ComfyUI Models** before returning to the LLM. Availability depends on
the server; these nodes cannot guarantee release of memory held outside their
respective model managers. See [model management](docs/model-management.md)
for connections and server support.

## Nodes

| Node | Purpose |
| --- | --- |
| **LLM Provider** | Connect to a server and select a model. |
| **LLM Chat** | Send text and an optional image. |
| **LLM Agent** | Let the model use tools to complete a task. |
| **LLM Agent Config** | Choose agent instructions and tools. |
| **Load Documents** | Select documents for agent search. |
| **LLM RAG Config** | Choose the embedding model, device, and search settings. |
| **LLM Model Config** | Set sampling parameters and request timeout. |
| **LLM Context Management** | Optionally compact long conversations. |
| **LLM Pattern Extract** | Extract labeled fields from JSON or text. |
| **LLM Unload** | Release or load models on supported servers. |
| **Free ComfyUI Models** | Release ComfyUI-managed models and pass data through. |

See the [node reference](docs/nodes.md), [agent tools](docs/tools.md),
[model management](docs/model-management.md), and
[security documentation](docs/security.md) for details.
For tool-registration modes and extension guidance, see
[tool registration](docs/tool-registration.md),
[architecture](docs/architecture.md), and
[developer guides](docs/development/adding-tools.md).

## Examples

- [Chat starter](examples/llm-chat-starter.json)
- [Agent and document search starter](examples/llm-agent-rag-starter.json)
- [Split an LLM response into prompt inputs](examples/prompt-connections.md)
- [Workflow-aware Agent API request](examples/workflow-context-api.json) (headless API payload; see the [guide](docs/workflow-context.md))

Download the workflow JSON files and open them in ComfyUI. The
workflow-context API example is a headless `/prompt` payload, not a GUI
workflow; see its [guide](docs/workflow-context.md#example).

![ComfyUI nodes splitting LLM output into separate inputs](assets/images/prompt-connections.png)

## Privacy and security

API keys are stored outside workflows. Review the
[credential notes](docs/security.md#credentials), especially before exposing
ComfyUI on a network or importing old workflows that contained API keys.
Web pages and document contents are untrusted: review agent outputs and disable
tools you do not need.

## License

[MIT](LICENSE)
