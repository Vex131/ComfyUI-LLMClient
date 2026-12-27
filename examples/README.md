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

The modular recipes below are **UNQUALIFIED live templates**: placeholders must
be replaced with permitted sources and explicitly installed model profiles.
They have offline graph/serialization checks, not live provider acceptance.

- `api/modular-document-rag.json`: optional document configuration and hybrid
  search with no verifier. For installed reranking, change `retrieval` on node 3
  to `{"retrieval":"hybrid_rerank","reranking_model":"APPROVED_RERANKER_PROFILE","reranking_device":"GPU","reranking_precision":"bf16"}`.
  This requires an approved CUDA BF16 runtime; do not assume every host has one.
- `api/mixed-media-rag.json`: one Load Files folder, separate optional modality
  settings, one shared V3 search engine. Visual/audio profile IDs are examples,
  not installed models. Local CPU and GPU embedding/retrieval checks passed for
  SigLIP Base and CLAP with synthetic media; the other visual presets are not
  live-run qualified, and those checks do not establish workflow/provider quality.
  Returned-image consumption also requires a vision-capable generation model.
- `api/video-audio-rag.json`: stock Load Video plus opt-in `include_audio`.
  Requires separately installed visual/audio embedding runtimes and source audio.
  Native byte-backed indexing is ephemeral. Audio evidence is similarity and
  timestamp metadata, not direct audio inference or an invented transcript.

No direct-audio inference example is published: current generation adapters have
no validated audio transport. Do not count Audio RAG as direct-audio support.

API recipes now live in `examples/api/`; additional editor recipes live in
`examples/advanced/` and `examples/video/`. Root-level JSON files were moved to
keep API payloads out of ComfyUI's template browser; update old downloaded links
by adding `api/` or `advanced/` as appropriate. Existing recipes are retained,
not duplicated. Prefer the numbered templates for a first workflow.

### Product walkthroughs

These captures show actual ComfyUI executions against a configured
OpenAI-compatible provider; the responses are real model output. They
illustrate connections and completed output, not visual quality, diffusion
performance, provider compatibility, or physical KV-cache reuse.

**Agent tools: audit installed assets using model metadata.** Open
[08-agent-inspection.json](../example_workflows/08-agent-inspection.json). Its
sample request asks the agent to search local MOSS assets, read candidate
model/encoder/VAE metadata, and distinguish a plausible candidate set from
verified compatibility. The system instruction is a reusable read-only
assistant policy; replace the user request freely.

Agent Config enables local-asset tools and workflow inspection, with web and
local-network fetching off. Unlike a direct text response, this capture uses
`search_local_models` and `get_model_details` to gather
evidence before answering. Asset metadata can be missing or misleading; the
answer must distinguish observations from compatibility assumptions. Nothing
is downloaded, changed, or rendered by these tools.
This is still a model-generated recommendation, not a compatibility
certification; verify loader choices and settings before rendering.
Workflow inspection is also available: ask whether an image-rendering chain
is present to exercise `inspect_workflow`. Its bounded projection is not
necessarily a census of every node visible on the canvas.

![Agent Config connected to Generate, with a free-form local asset audit request and actual model-search and metadata findings](../assets/images/agent-tools.webp)

**Reusable image generation and visual review:** download the
[image review loop](advanced/image-review-loop.json).
Enter any image request in **1 · Your image request → JSON**:
no stage keyword, prefix, or scenery theme is required. The system instruction
defines planning and review behavior, not the image subject. The planner writes
schema-validated JSON from your request. A while loop renders it with MOSS-Image,
appends the image to a chronological batch, and sends that batch to a second
Generate node continuing the planner's session. The reviewer inherits the
system instructions and returns structured JSON containing `decision`,
`positive`, `negative`, and `review`.

- `CONTINUE` carries the revised prompts, reviewer session, image batch, and
  completed-render counter into the next iteration.
- `FINISH` stops after the current review.
- The separate counter and condition `(a < 3) and b` enforce **at most three
  renders**, regardless of the model's instructions. Here `a` is the number of
  completed renders and `b` means the decision equals `CONTINUE`.
- Reaching the cap with `CONTINUE` is **not approval**. Read the final JSON and
  check the render-count output; missing decision fields block execution.

The sample user request describes a cutaway robot workshop with three distinct
robots, specified positions and tasks, exact sign lettering, and contrasting
lighting. These are editable example requirements, not system-level policy.
The reviewer checks the newest image against the original request inherited
through the session, including counts, placement, and text—not just whether
the picture looks attractive. A final `CONTINUE` at the cap remains an unmet
request, not a demonstration of success.
The captured execution produced two candidates; the model requested a revision
and then returned `FINISH`. **Visual compliance: PARTIAL**—the final sign is
readable, but its placement is not clearly above the door as requested. The
model missed that remaining issue. `FINISH` is the model's assessment, not
independent validation; inspect the images yourself.

The overview reads left to right through four numbered groups:
**Plan → Render & accumulate → Review & decide → Results**. The MOSS renderer
and the continue/finish gate are expandable native subgraphs; their internal
wiring stays inside those stages rather than crossing the entire overview.
Session and loop-state wires use separate lanes outside the main flow.

![Reusable MOSS image workflow with a free-form user request, JSON planning, loop-carried sessions and image batch, requirement-based visual review, and an independent three-render cap](../assets/images/session-image-review.webp)

<details>
<summary>Inside the MOSS renderer and continue/finish gate</summary>

Open **3 · MOSS render** to choose the diffusion model, text encoder, VAE,
resolution, and sampling settings. Loaders occupy the top row; prompt
extraction, conditioning, sampling, and decoding flow left to right below.

![Expanded MOSS renderer with grouped loaders above the left-to-right prompt, conditioning, sampling, and image-decoding chain](../assets/images/scenery-render-stage.webp)

Open **6 · Continue / finish** to inspect the keyword comparison, independent
three-render limit, counter increment, and state carried to the next iteration.

![Expanded loop gate with reviewer keyword extraction, CONTINUE comparison, render counter, hard-cap condition, and loop-state outputs](../assets/images/scenery-loop-control.webp)

</details>

The output close-up shows actual rendered attempts and the final review:

![Actual robot-workshop candidates in chronological order alongside the reviewer's final requirement check and decision](../assets/images/scenery-review-detail.webp)

**Requirements:** this advanced example uses **ComfyUI-Easy-Use** for the while
loop, batch accumulation, and integer counter, plus ComfyUI's MOSS nodes and
Math Expression node, and a frontend supporting native subgraphs. Select your
installed MOSS diffusion model, compatible text encoder (`moss_image`), and VAE
inside the renderer stage. The captured graph uses MOSS-Image Base
INT8, 1216 × 832, Euler, 50 steps, and CFG 3. Configure the Provider URL, vision
model, and credentials on your own host; the displayed localhost URL is an
example. Every new execution starts its counter at zero with an empty batch;
Memory is off and no runtime session identities are included in the download.

For a simpler **single-pass** diffusion → review → corrected-prompts chain,
use [06-render-review-refine.json](../example_workflows/06-render-review-refine.json);
that template does not loop or automatically render the corrections.

**Sampled-frame video:** the
[video template](../example_workflows/10-sampled-video.json) uses stock Load
Video and video settings connected through Model Config. This capture uses an
uploaded short sample clip; selected frames and timestamps reach a
vision-capable model. Because the provider in the capture does not report a
verified serving capacity, a Context Management node with an explicit max
context is connected. Neither native video nor audio is sent.

![Completed sampled-frame video workflow with Load Video, Video Config, Model Config, Context Management, Generate, and final Text Preview](../assets/images/video-analysis.webp)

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
| Connected temporary session continuity (OFF → OFF) | [API](api/session-temporary-api.json) |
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
