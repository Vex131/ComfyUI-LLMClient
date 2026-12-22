# ComfyUI-LLMClient

**Language models, integrated into your ComfyUI workflows.**

Connect local or hosted OpenAI-compatible language-model APIs to ComfyUI and
compose prompts, media, retrieval, tools, and downstream processing as workflows.

![ComfyUI-LLMClient workflow connections](assets/branding/banner.svg)

ComfyUI-LLMClient is an API integration, not an inference engine. It sends
requests to the provider you configure; that provider runs the model.

## Features

- **Generate text:** use Generate directly, or connect Agent Config to enable
  its authorized tool loop and optional local document retrieval (RAG).
- **Work with media:** submit ordered image batches and supported documents;
  inspect video through bounded sampled frames.
- **Structure results:** validate JSON output against an optional schema and use
  bounded repair requests for invalid results.
- **Build multi-step workflows:** connect sessions, extract typed values, and
  pass generated text to other ComfyUI nodes.
- **Manage context:** optionally compact eligible older conversation history;
  provider cache continuity is automatic and best-effort, not universal KV reuse.
- **Monitor execution:** view runtime status and final output. Generated answer
  text is final-only, not streamed.

## Installation

### ComfyUI Manager

Search for **ComfyUI-LLMClient** in ComfyUI Manager or enter:

```text
https://github.com/Vex131/ComfyUI-LLMClient
```

Manager repository availability depends on its version and configured security
policy; do not weaken that policy to install an extension. Manager installs the
node's Python dependencies automatically during installation, so no separate
pip step is needed on that path. After installation, restart ComfyUI. A
node-list refresh is not a substitute for restarting.
This repository's next Manager publication is upcoming, not yet published; a
manual install is available below.

### Manual install

From your ComfyUI folder — open a terminal there, for example File Explorer →
right-click → **Open in Terminal** — clone into `custom_nodes`:

```powershell
cd custom_nodes
git clone https://github.com/Vex131/ComfyUI-LLMClient.git
```

Then install the node's Python dependencies with the interpreter that starts
ComfyUI — a plain `git clone` does not get them automatically the way a
Manager install does. From that same `custom_nodes` directory, run the one
line matching your layout; the common ones need no path editing:

Windows Portable (its embedded folder is spelled `python_embeded`):

```powershell
..\..\python_embeded\python.exe -m pip install -r .\ComfyUI-LLMClient\requirements.txt
```

A virtual environment inside the ComfyUI folder (`.venv`):

```powershell
..\.venv\Scripts\python.exe -m pip install -r .\ComfyUI-LLMClient\requirements.txt
```

Any other setup: activate the environment that runs ComfyUI (on macOS/Linux
that is usually `source ../venv/bin/activate` or
`source ../.venv/bin/activate`) and run:

```sh
python -m pip install -r ComfyUI-LLMClient/requirements.txt
```

If your layout differs, the rule stays the same: install into the interpreter
that actually starts ComfyUI; an unrelated system Python has no effect. Restart
ComfyUI after installing. The extension requires the ComfyUI V3 node API
(`comfy_api.latest`).

### Updating

Manager-installed nodes update through Manager's Update flow. For a manual
install, pull from your ComfyUI folder, then refresh dependencies with the
same interpreter line from the install section:

```powershell
git -C custom_nodes/ComfyUI-LLMClient pull
```

Upgrading from the 0.1.0 registry release also requires converting saved
workflows; see the [migration guide](docs/migrations/migration-guide.md).

## Quick start

1. Add **LLM Provider** and **LLM Generate**; connect Provider's `model` output
   to Generate's `model` input.
2. Enter the provider API root (for example, `http://127.0.0.1:8080/v1`), click
   **Test Connection**, then select a model. Add a credential through **Manage
   API Keys** only if the provider requires one.
3. Enter a prompt, connect Generate's `output` to **LLM Text Preview** (or
   another STRING input), and queue the workflow.

The connection is made by the ComfyUI server, not the browser. A loopback URL
such as `localhost` therefore refers to the machine running ComfyUI; use an
address reachable from that machine for a separate provider host.

Try [01-basic.json](example_workflows/01-basic.json) in ComfyUI's workflow
browser. Workflow files contain no provider credentials. Output appears when
generation finishes; answer and reasoning text are not streamed.

![Provider connected to Generate and Text Preview, showing a completed cafe-name response in the actual ComfyUI editor](assets/images/quick-start.webp)

Actual ComfyUI execution against a configured OpenAI-compatible provider;
the response is real model output. Quality and speed depend on your provider
and model.

### Provider compatibility

The client recognizes generic OpenAI-compatible APIs and provider-specific
profiles for Strata, llama.cpp, and vLLM. These profiles accommodate differences
such as endpoint/model discovery, vision, tool calling, JSON formatting, usage,
and resource controls. Recognition is not a certification that every server
version, endpoint, model, or optional capability works identically. Test the
specific server/model combination you use; unsupported optional capabilities
may be unavailable or use a compatible fallback. Model listing, image input,
tool calls, and JSON formatting are each provider/model-dependent; successful
connection testing does not guarantee every one of those features. Generic
OpenAI compatibility does not imply native video transport, exact token counts,
or physical KV-cache reuse. See the [provider
qualification notes](docs/development/architecture.md#provider-capability-and-qualification-status)
and [testing guide](docs/development/testing.md).

## Public nodes

The extension provides fifteen user-facing nodes:

| Node | What it does |
| --- | --- |
| **LLM Provider** | Configure an API root, test the connection, select a model, and manage credentials separately. |
| **LLM Generate** | Send direct or agent-enabled requests; accept prompt, image, file, video, configuration, and session inputs. |
| **LLM Model Config** | Set model request parameters and connect optional video preparation settings. |
| **LLM Image Config** | Control explicit image input packaging: pixel-area limits, batch labels, and PNG metadata; connect through Model Config. |
| **LLM Context Management** | Plan context capacity and optionally compact eligible older history. |
| **LLM Agent Config** | Choose tool registration/protocol and enable authorized tools; connect optional retrieval settings. |
| **Load Files** | Select supported server-local files or uploaded documents for Generate. |
| **LLM RAG Config** | Configure local embedding-based retrieval for an Agent workflow. |
| **LLM Pattern Extract** | Extract declared JSON paths or regex values into STRING outputs. |
| **LLM Typed Pattern Extract** | Extract declared values into fixed STRING, INT, FLOAT, and BOOLEAN outputs. |
| **LLM Unload** | Request supported provider resource release/offload operations. |
| **Free ComfyUI Models** | Release ComfyUI-managed models and return the input unchanged. |
| **LLM Text Preview** | Display bounded final text without serializing execution output into the workflow. |
| **LLM Debug Config** | Opt into execution-local logs and bounded diagnostics; prompt tracing can disclose instructions. |
| **LLM Video Config** | Configure sampled-frame preparation; connect through Model Config, not Generate. |

See the [node reference](docs/nodes.md) for sockets, defaults, current settings,
and limitations.

## Choosing workflow behavior

- **Direct or agent-enabled generation:** with no Agent Config, Generate sends
  direct requests without a tool loop. Connecting Agent Config enables the
  selected tools and their current execution-time permissions. A prompt alone
  cannot grant a tool permission. See [Agent tools](docs/agent-tools.md).
- **Files or retrieval:** connected files are sent as complete readable
  references unless a valid RAG config is connected through Agent Config.
  Embeddings run locally; retrieved passages are still sent to the configured
  generation provider. See [Files and RAG](docs/files-and-rag.md).
- **JSON output:** select JSON mode to parse and validate one JSON value. A
  nonempty schema is required for schema validation; an empty schema uses strict
  JSON parsing only. Repair requests default to one, with a supported range of
  zero to three. Validation and native-format details are in
  [Structured output](docs/structured-output.md).
- **Images and video:** image batches are sent in order for joint analysis.
  Video inputs are sampled into selected visual frames; the original video and
  audio are not sent. See [Multiple images](docs/multiple-images.md) and
  [Sampled-frame video](docs/video-support.md).
- **Sessions and context:** memory controls persistence, not whether connected
  nodes inherit conversation history. Capacity estimates are planning aids, not
  universal tokenizer results; compaction is optional. See
  [Context and memory](docs/context-and-memory.md).

## Workflow templates

**See agent mode doing real work:** [search installed models and inspect
their metadata before recommending assets](examples/README.md#product-walkthroughs).
The walkthrough also demonstrates free-form image requests, structured prompt
extraction, inherited sessions, ordered image batches, and bounded visual review.

![Completed agent workflow with local-model search, metadata inspection, and an evidence-based answer](assets/images/agent-tools.webp)

These ten templates appear in the workflow browser. The sampled-video template
uses V2 adaptive sampling by default; additional importable video examples cover
common sampling and overflow-policy choices in [`examples/video/`](examples/video/README.md).

| Template | Example |
| --- | --- |
| Basic generation | [01-basic.json](example_workflows/01-basic.json) |
| Prompt generator | [02-prompt-generator.json](example_workflows/02-prompt-generator.json) |
| Image captioning | [03-image-caption.json](example_workflows/03-image-caption.json) |
| Structured prompts | [04-structured-prompts.json](example_workflows/04-structured-prompts.json) |
| Multi-stage session | [05-session-chain.json](example_workflows/05-session-chain.json) |
| Image review and refinement | [06-render-review-refine.json](example_workflows/06-render-review-refine.json) |
| Free-form image requests with bounded visual-review loop | [Workflow and setup](examples/README.md#product-walkthroughs) |
| Document analysis | [07-direct-files.json](example_workflows/07-direct-files.json) |
| Agent tools and workflow inspection | [08-agent-inspection.json](example_workflows/08-agent-inspection.json) |
| Document RAG | [09-agent-rag.json](example_workflows/09-agent-rag.json) |
| Sampled-frame video analysis | [10-sampled-video.json](example_workflows/10-sampled-video.json) |

Examples may require a compatible provider/model, uploaded files, local embedding
models, or other installed ComfyUI models. Review each workflow before running;
credentials are configured separately.

## Guides

- [Documentation index](docs/README.md)
- [Node reference](docs/nodes.md)
- [Migration guide](docs/migrations/migration-guide.md)
- [Agent tools](docs/agent-tools.md)
- [Context and memory](docs/context-and-memory.md)
- [Execution status and diagnostics](docs/execution-status.md)
- [Files and retrieval](docs/files-and-rag.md)
- [Multiple images](docs/multiple-images.md)
- [Security and privacy](docs/security.md)
- [Structured output](docs/structured-output.md)
- [Sampled-frame video](docs/video-support.md)
- [Development and testing](docs/development/architecture.md)
- [Contributing](CONTRIBUTING.md)

## Compatibility and known boundaries

- Earlier public Chat/Agent workflows need replacement with Generate; the
  node performs no automatic graph conversion on load. Use the
  [migration guide](docs/migrations/migration-guide.md) and its converter script
  for the 0.1.0 path. Old Chat/Agent session files are not automatically
  imported into Generate. Back up anything needed before migrating.
- Video understanding uses sampled image frames, not native video transport or
  audio. Native provider video remains deferred/blocked at investigation.
- Debug prompt tracing is opt-in and can disclose confidential system
  instructions in local logs. Saved conversation sessions are unencrypted under
  `ComfyUI/user/llmclient/sessions`.
- Provider requests may include prompts, selected media, files, and retrieved
  passages. See [Security and privacy](docs/security.md) before using sensitive
  content.

License: [MIT](LICENSE) · [Changelog](CHANGELOG.md)
