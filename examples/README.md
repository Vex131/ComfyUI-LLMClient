# Workflows and API recipes

Start with the curated [editor templates](../example_workflows/) for ordinary
ComfyUI use. Open **Workflow → Browse Templates**, find the extension category,
or download a JSON file and drag it onto the canvas. Opening a template does not
queue it. Select your provider endpoint and model, configure credentials
separately if needed, then queue explicitly.

All examples use `LLMGenerate`. API recipes below are for developers: they contain
a `prompt` object for ComfyUI's `/prompt` endpoint, not a canvas layout. Do not
import an API recipe as an editor workflow. Submit the JSON body to your own
ComfyUI host after configuring its inputs; never send provider credentials inside
the workflow. Editor examples contain `nodes` and `links`.

## Editor templates

The numbered collection in [example_workflows](../example_workflows/) is the
recommended starting point for generation, prompt writing, vision, JSON,
conversation continuity, image review, files, tools, retrieval, and video.
Each graph includes setup notes. Text-only examples need a separately running
OpenAI-compatible model API. Vision examples additionally need a vision-capable
model. Image rendering requires your own compatible checkpoint; the review graph
produces corrected prompts, not an automatic second render. Document retrieval
requires a locally installed embedding model and Agent Config. Video requires
stock ComfyUI video nodes and uploaded media; it sends sampled images, not native
video or audio. Nothing downloads models automatically.

## API recipes and advanced examples

API recipes now live in `examples/api/`; additional editor recipes live in
`examples/advanced/` and `examples/video/`. Root-level JSON files were moved to
keep API payloads out of ComfyUI's template browser; update old downloaded links
by adding `api/` or `advanced/` as appropriate. Existing recipes are retained,
not duplicated. Prefer the numbered templates for a first workflow.

### Product walkthroughs

These captures show actual ComfyUI executions in a separate CPU-only test host.
Responses come from a deterministic local fixture provider, **not real LLM
inference**. They illustrate connections and completed output, not visual quality,
diffusion performance, provider compatibility, or physical KV-cache reuse.

**Image review and refinement:** the public
[render/review/refine template](../example_workflows/06-render-review-refine.json)
contains standard diffusion nodes and needs your checkpoint. In this capture
only, an original synthetic image replaces that branch. The reviewer receives
the image and the inherited conversation; the last stage returns corrected
prompts, not an automatic second render.

![Actual fixture-backed ComfyUI graph with prompt extraction, a clearly labeled synthetic image, session links, visual review, and corrected JSON output](../assets/images/session-image-review.webp)

**Sampled-frame video:** the
[video template](../example_workflows/10-sampled-video.json) uses stock Load
Video and video settings connected through Model Config. This capture uses a
three-second synthetic clip. Selected frames and timestamps reach the fixture
provider; neither native video nor audio is sent.

![Actual completed sampled-frame video workflow with Load Video, Video Config, Model Config, Generate, and final Text Preview](../assets/images/video-analysis.webp)

### Recipe index

| Recipe | Example |
| --- | --- |
| Basic text, Provider → Generate → Text Preview | [API](api/generate-basic-api.json) |
| JSON without tools | [API](api/generate-json-api.json) |
| Schema-validated scene prompts and typed extraction | [API](api/generate-schema-api.json) |
| Ordered multiple-image analysis and structured output | [API](api/multiple-images-structured-api.json) |
| Agent execution with workflow inspection | [API](api/workflow-context-api.json) |
| RAG-enabled agent execution | [Node editor](advanced/llm-agent-rag-starter.json) |
| Chained Generate nodes | [API](api/generate-chain-api.json) |
| Shared connected system prompt | [API](api/generate-shared-system-api.json) |
| All configuration nodes | [API](api/generate-all-configs-api.json) |
| One Debug Config shared by independent Generate nodes | [API](api/generate-shared-debug-api.json) |
| Direct files without Agent Config | [Node editor](advanced/llm-chat-files-starter.json) |
| Direct files with Agent Config | [Node editor](advanced/llm-agent-files-starter.json) |
| Pattern extraction into downstream prompts | [Node editor](advanced/prompt-connections.json) |
| Native temporary session continuity (OFF → OFF) | [API](api/session-temporary-api.json) |
| Inherited persistent identity (ON → ON) | [API](api/session-persistent-api.json) |
| Initial temporary promotion (OFF → ON) | [API](api/session-promotion-api.json) |
| Direct → Agent → Direct canonical history | [API](api/session-direct-agent-api.json) |
| Dragon prompt → typed extraction → image → review → correction | [API](api/session-image-review-api.json) |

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
