# ComfyUI-LLMClient

**Language models, integrated into your ComfyUI workflows.**

Connect local or hosted OpenAI-compatible language-model APIs to ComfyUI and
compose prompts, media, retrieval, tools, and downstream processing as workflows.

![ComfyUI-LLMClient workflow connections](assets/branding/banner.svg)

Model inference runs on your configured provider.

## Features

- **Generate text:** use Generate directly, or connect Agent Config for
  tool calling and local document retrieval (RAG).
- **Work with media:** submit ordered image batches and supported documents;
  inspect video through bounded sampled frames. Mixed folders can be sent
  directly or routed by modality into retrieval. Native audio preparation is
  available for retrieval; generation adapters do not transport audio.
- **Structure results:** validate JSON output against an optional schema and use
  bounded repair requests for invalid results.
- **Build multi-step workflows:** connect sessions, extract typed values, and
  pass generated text to other ComfyUI nodes.
- **Manage context:** configure context capacity, optionally compact older
  conversation history, and maintain provider cache continuity where supported.
- **Monitor execution:** view runtime status and final output.
- **Retrieve reusable evidence:** opt into persistent SQLite collections,
  resumable indexing, lexical/semantic rank fusion and local reranking. Native
  mixed retrieval can select text plus authorized media evidence; Agent visual
  attachment remains opt-in and **PARTIAL**, with live model/provider
  qualification pending. Qwen3 rerankers support operator-selected precision
  and optional instructions; live model qualification remains separate.
  Hybrid retrieval and optional reranking need no generative verifier.
  The deprecated monolithic RAG node retains optional native text evidence
  verification; V2 does not expose a generative verifier. The separate
  verification API remains independently configured. Neither provides a
  guarantee of factual truth. Shared retrieval defaults and limits can be
  configured by the operator without requiring a launcher environment variable.
- **Serve retrieval inference:** an opt-in embedding, reranking,
  collection and partial media API runs independently of generation workflows.
  Choose optional tokens or explicit trusted anonymous/proxy access; no duplicate
  credential is needed in trusted anonymous mode. See the
  [API reference](docs/retrieval-api.md) and [Files and RAG](docs/files-and-rag.md).
  Model profiles require local installation; live qualification is separate.

## Installation

### ComfyUI Manager

Search for **ComfyUI-LLMClient** in ComfyUI Manager or enter:

```text
https://github.com/Vex131/ComfyUI-LLMClient
```

Manager installs dependencies automatically. Restart ComfyUI after installation.
If the repository is unavailable under your Manager configuration, use the manual
installation below.

### Manual install

From your ComfyUI folder:

```powershell
cd custom_nodes
git clone https://github.com/Vex131/ComfyUI-LLMClient.git
```

Install dependencies using ComfyUI's Python environment. From `custom_nodes`,
choose the command for your layout:

**Windows Portable**

```powershell
..\..\python_embeded\python.exe -m pip install -r .\ComfyUI-LLMClient\requirements.txt
```

**Windows virtual environment** (`ComfyUI/.venv`)

```powershell
..\.venv\Scripts\python.exe -m pip install -r .\ComfyUI-LLMClient\requirements.txt
```

**Other environments:** activate ComfyUI's environment, then run:

```sh
python -m pip install -r ComfyUI-LLMClient/requirements.txt
```

Restart ComfyUI after installation. Requires the ComfyUI V3 node API
(`comfy_api.latest`).

### Updating

Update through Manager, or pull a manual installation from your ComfyUI folder:

```powershell
git -C custom_nodes/ComfyUI-LLMClient pull
```

For manual installations, rerun the dependency command above and restart ComfyUI.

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

Provider addresses are resolved from the ComfyUI server; `localhost` refers to
that machine.

Load [01-basic.json](example_workflows/01-basic.json) from ComfyUI's workflow
browser for a ready-made example. Answer and reasoning text appear when
generation finishes; they are not streamed.

![Provider connected to Generate and Text Preview, showing a completed cafe-name response in the actual ComfyUI editor](assets/images/quick-start.webp)

### Provider compatibility

Supports OpenAI-compatible APIs, with provider-specific profiles for Strata,
llama.cpp, and vLLM. Model discovery, vision, tool calling, structured output,
usage reporting, and resource controls depend on the server and model.
Connection testing checks connectivity, not every optional capability.

See the [provider qualification notes](docs/development/architecture.md#provider-capability-and-qualification-status)
for tested combinations and capability limits.

## Public nodes

The extension provides twenty-one user-facing nodes:

| Node | What it does |
| --- | --- |
| **LLM Provider** | Configure an API root, test the connection, select a model, and manage credentials separately. |
| **LLM Generate** | Send direct or agent-enabled requests; accept prompt, image, file, video, configuration, and session inputs. |
| **LLM Model Config** | Set model request parameters and connect optional video preparation settings. |
| **LLM Image Config** | Control explicit image input packaging: pixel-area limits, batch labels, and PNG metadata; connect through Model Config. |
| **LLM Context Management** | Plan context capacity and optionally compact eligible older history. |
| **LLM Agent Config** | Choose tool registration/protocol and enable authorized tools; connect optional retrieval settings. |
| **Load Files** | Select server-local files/directories or upload mixed folders for Generate. |
| **LLM RAG Config** | Configure retrieval through the current V3 coordinator; connect one or more typed modality configs. |
| **LLM Document RAG Config** | Set document embedding, device, chunking, and optional execution-profile settings. |
| **LLM Visual RAG Config** | Select an installed image/text profile for images and opt-in sampled video frames. |
| **LLM Audio RAG Config** | Select the installed audio/text retrieval profile. |
| **LLM Audio Config** | Bound native audio preparation and choose channel handling; it does not add generation audio transport. |
| **LLM Media Sources** | **Deprecated** compatibility node retained for existing graphs; not for new workflows. |
| **LLM Pattern Extract** | Extract declared JSON paths or regex values into STRING outputs. |
| **LLM Typed Pattern Extract** | Extract declared values into fixed STRING, INT, FLOAT, and BOOLEAN outputs. |
| **LLM Unload** | Request supported provider resource release/offload operations. |
| **Free ComfyUI Models** | Release ComfyUI-managed models and return the input unchanged. |
| **LLM Text Preview** | Display bounded final text without serializing execution output into the workflow. |
| **LLM Debug Config** | Opt into execution-local logs and bounded diagnostics; prompt tracing can disclose instructions. |
| **LLM Video Config** | Configure sampled-frame preparation; connect through Model Config, not Generate. |

See the [node reference](docs/nodes.md) for sockets, defaults, current settings,
and limitations.

## Workflow configuration

- **Agent tools:** connect Agent Config to enable a tool loop with explicitly
  configured permissions. See [Agent tools](docs/agent-tools.md).
- **Files and retrieval:** connect typed modality configs to the current
   `LLMRagConfigV3` (displayed as LLM RAG Config), then through Agent Config.
   Without document/image RAG, those files remain direct; folder video/audio
   are inventory-only. Retrieval failures do not fall back to direct mode.
   Retrieved passages are sent to the generation provider. See [Files and RAG](docs/files-and-rag.md).
- **Media retrieval:** connect the desired Document/Image/Video/Audio RAG Config
   nodes to V2. New workflows do not use LLM Media Sources. Image retrieval and
   direct image handling use the configured native image encoder; video retrieval
   uses sampled frames, not temporal understanding. Audio needs Audio RAG because
   generation audio transport is unsupported.
  See [multimodal retrieval](docs/multimodal-retrieval.md).
- **JSON output:** parse JSON, validate against an optional schema, and configure
  repair attempts. See [Structured output](docs/structured-output.md).
- **Images and video:** submit ordered image batches or sampled video frames.
  See [Multiple images](docs/multiple-images.md) and
  [Sampled-frame video](docs/video-support.md).
- **Sessions and context:** chain conversation history, configure persistence,
  and optionally compact older messages. See
  [Context and memory](docs/context-and-memory.md).

## Workflow templates

The [product walkthroughs](examples/README.md#product-walkthroughs) demonstrate
model search and metadata inspection, free-form image requests, structured prompt
extraction, session chains, ordered image batches, and visual review.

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

Template requirements vary: provider capabilities, input files, local embedding
models, and installed ComfyUI models. Credentials are configured separately and
are not included in workflow files.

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

## Limitations and privacy

- Legacy Chat/Agent workflows and session files are not automatically converted
  to Generate. The [migration guide](docs/migrations/migration-guide.md) includes
  a workflow converter for the 0.1.0 release.
- Video understanding uses sampled image frames, not native video transport or
  audio. Native provider video remains deferred/blocked at investigation.
- Context capacity estimates are planning aids, not exact tokenizer results.
  Provider cache continuity is best-effort, not universal KV reuse.
- Debug prompt tracing is opt-in and can disclose confidential system
  instructions in local logs. Saved conversation sessions are unencrypted under
  `ComfyUI/user/llmclient/sessions`.
- Prompts, selected media, files, and retrieved passages are sent to the configured
  provider. See [Security and privacy](docs/security.md) for data handling details.

License: [MIT](LICENSE) · [Changelog](CHANGELOG.md)
