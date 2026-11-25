# Workflow context and inspection

Workflow-aware assistance lets an LLM use facts about the ComfyUI execution
graph when authoring prompts, interpreting a generation setup, or diagnosing
connected branches. It is read-only: it does not execute generation nodes,
change widgets, edit the workflow, or add a persistent context node. The
feature is opt-in.

## Choose a control

| Where | Control | What it does |
| --- | --- | --- |
| **LLM Agent Config** | `inspect_workflow_tool` | Enables the on-demand `inspect_workflow` Agent tool. Default off; recommended for workflow-dependent tasks. |
| **LLM Agent Config** | `include_workflow_context` | Advanced Boolean; appends compact current context to the request. Default false. |
| **LLM Chat** | `include_workflow_context` | Advanced Boolean with the same behavior. Default false; Chat has no agent/tool loop. |

Connect Agent Config to Agent to use its settings. An unconnected Agent Config
does not enable workflow features: generic defaults keep inspection off and
context disabled. No new model sockets or workflow node outputs are required.

The four settings combinations are independent: both disabled, inspection
only, automatic context only, or both enabled. API payloads should use
`inspect_workflow_tool` and `include_workflow_context`. For legacy payloads,
`workflow_tool` and `workflow_context` are accepted as aliases; an explicit
canonical `false` wins over a legacy `true`. Legacy `workflow_context: "auto"`
maps to context enabled, while `"manual"` and `"disabled"` do not. The former
manual `target_model` preference is not applied; migrated GUI workflows retain
it as `llmclient_legacy_target_model` and show a nonserialized notice to move
the preference into the system prompt.

GUI migration handles old positional layouts without a marker and prior
layout-1 layouts, restores known built-in widget positions, and preserves
named values where available. Current layout 2 restores by name. The Agent
Config places the required controls before advanced settings; Chat retains its
required-first widget order. If old values used manual mode, only the user
preference is retained, not injected into requests.

These are independent controls: the Agent tool allows targeted on-demand
inspection; automatic context is a single opt-in snapshot on Chat or Agent.
The compatibility `target_models` view includes configured and execution
target-model records with arrays/status/source metadata; active execution
records are prioritized. It also includes LoRA identities and concise bundled
prompting-profile hints, but not generation settings. It is appended to the effective outbound
system message, not saved in the system prompt, user turns, or conversation
instructions. Legacy `manual` mode no longer supplies a target; move any
target preference into your system prompt instead.

Tool-only mode keeps the initial request independent of the workflow contents.
The four combinations (tool/context both off, tool only, context only, both)
are independent. Automatic context is an explicit trade-off: a changed
effective system prefix can invalidate provider conversation prefixes; the
feature cannot eliminate that cost. ComfyUI node-output caching is separate
from provider token-prefix/KV caching.

## `inspect_workflow` requests

When enabled, the Agent may call `inspect_workflow` with a JSON object. All
fields are optional:

```json
{
  "section": "summary",
  "scope": "related",
  "include_profiles": true
}
```

| Field | Accepted values | Default / rules |
| --- | --- | --- |
| `section` | `summary`, `models`, `prompting`, `conditioning`, `generation`, `loras`, `topology`, `node` | `summary` |
| `scope` | `related`, `upstream`, `downstream`, `workflow` | `related` |
| `node_id` | string or `null` in the public tool schema | Optional, only for `section: "node"`, max 80 safe ASCII characters |
| `include_profiles` | boolean | `true` |

Unknown fields and invalid values produce `invalid_request`. Node detail requests
must remain within the selected scope; use `scope: "workflow"` only when a
whole-workflow view is actually needed. With `section: "node"`, the current
Agent node is the default target; `node_id` selects another included node.
The public tool schema accepts a string or null; the engine also accepts
integer IDs for programmatic compatibility and normalizes them to strings.

Sections select the kind of facts: `summary` combines a compact overview;
`models` and `loras` report asset identities/provenance; `prompting` and
`conditioning` report text/conditioning paths; `generation` reports sampler
branches and settings; `topology` reports structural nodes and links; `node`
returns details for one node. Scopes select graph reach: `related` focuses on
the connected prompt/generation branch around this Agent, `upstream` and
`downstream` walk links in that direction from the Agent, and `workflow`
includes the sanitized structural projection of the entire execution graph.
For a node absent from execution, node detail falls back to the sanitized
configured graph within the same requested scope. Executable nodes keep their
execution values and scope restrictions even if the frontend disagrees.
Using `workflow` can reveal facts about otherwise unrelated branches; enabling
the tool permits the model to request this wider scope without a separate user
confirmation. Tool instructions should therefore encourage `related` unless a
whole-workflow question needs `workflow`.

Useful requests:

```json
{"section":"summary","scope":"related"}
{"section":"generation","scope":"related"}
{"section":"models","scope":"related"}
{"section":"loras","scope":"related"}
{"section":"topology","scope":"upstream"}
{"section":"node","scope":"related","node_id":"4"}
```

Practical Agent requests can be phrased naturally, for example:

- “Inspect the model that consumes this output and write an image prompt for a
  lighthouse in a storm. Preserve the requested visible sign text exactly.”
- “Write a text-to-video prompt for this branch. First check whether the
  connected workflow is actually text-to-video or uses a start/end frame.”
- “Inspect the LoRAs on the target branch, their model/CLIP strengths and
  application order. Suggest a prompt using only trigger words I provide;
  don't invent triggers.”
- “Summarize the configured generation settings and model path. Do not
  recommend new sampler values.”
- “Show the upstream topology around this Agent and explain which text path
  reaches the sampler.”
- “Check whether the prompt encoder and generation model appear to belong to
  compatible families. Report uncertainty; do not assume a filename proves
  architecture.”

For targeted diagnosis, an Agent may request, for example,
`{"section":"generation","scope":"related"}` and then
`{"section":"topology","scope":"upstream"}`. For exact node facts it can call
`{"section":"node","scope":"related","node_id":"4"}`. The numeric ID is
normalized by the execution engine; use IDs returned by the tool rather than
assuming that an ID from another execution is current. `summary` is the
default and usually the best first request.

Data-bearing responses include `schema_version`, `status`, and an explicit
`truncated` flag. Error responses such as `unavailable` or `invalid_request`
may contain only `schema_version` and `status`, with no `truncated` field.
Status can be `resolved`, `partial`, `ambiguous`, `unresolved`, `unavailable`,
or `invalid_request`. Treat partial/truncated results as incomplete, and do not infer missing details. `summary` reports
target models, text encoders, generation and task hints, LoRAs, and up to four
relevant profiles; detailed sections can return more. `generation` describes
samplers, settings, known support components, dimensions, and model path.
`topology` reports bounded node classes and typed links—not arbitrary widget
values. `node` reports allowlisted settings/model identities and nearby links.

### Result provenance and counts

Model, LoRA, generation, and structural node records use `source: "execution"`
or `"configured"`, `branch_status`, and `will_execute`. Execution records have
`branch_status: "active"` and `will_execute: null`: **active means executable
graph membership/relationship, not confirmed runtime execution**. Configured
records report `bypassed`, `muted`, or `unknown`; `will_execute: false` is used
only when the absent node or consumer is explicitly inactive, otherwise null.
Execution values remain authoritative in conflicts. Paths/links carry source;
profile guidance remains advisory, with `branch_source` for configured additions.

Legacy summary `node_count` describes selected executable nodes;
`sampler_count` and `samplers` describe downstream executable prompt consumers
only, not the merged generation list. `executable_sampler_count` explicitly
aliases that legacy count. `configured_sampler_count` and `configured_samplers`
describe additional downstream configured consumers absent from that executable
relationship (not necessarily absent from the entire execution graph). The two
ID lists do not overlap; records can still describe alternate configured intent
for an executable sampler. Counts are computed before list limits. Legacy
`task` is an execution-derived hint; inspect individual generation records for
configured task/dimension evidence.

Merged model/LoRA records retain separate consumer relationships, including
different inactive branch modes for a shared loader. LoRA application-order
maps are restricted to each record's consumers. Automatic context uses compact
LoRA `{filename, branch_status, source}` records, not names alone; the same file
can appear once per distinct source/status. It does not claim that configured
LoRAs are applied, and still excludes volatile generation settings. Truncation
flags cover omitted merged records and bounded consumer lists.

## What is inspected

The server reads ComfyUI's execution-time hidden `prompt`, `unique_id`, and
`dynprompt` data via the node's `hidden` object. This is authoritative for
queued execution membership. A sanitized `extra_pnginfo.workflow` frontend
snapshot supplements it with configured graph information, including muted or
bypassed nodes and graph layout modes. It does not establish what will execute:
ComfyUI caching, lazy inputs, and execution semantics can make membership
partial. Flattened dynamic execution IDs are supported. Serialized subgraph
internals are not fully resolved and may be explicitly partial; do not infer
that missing or inactive nodes do not exist when inactive visibility is
unavailable.

The resolver uses positional adapters only for known built-in node classes.
Third-party/custom schemas use safe named fields where available; converted,
custom, or unknown schemas can remain unresolved. This is a conservative,
partial projection, not a complete graph interpreter. Inactive LoRAs and
settings can be reported as configured; unrelated bypassed loaders are omitted
from the default related view.

The graph analysis uses semantic connections rather than filenames alone:

- String/conditioning links are followed to known prompt encoders and samplers.
- MODEL and CLIP provenance are traced separately; a checkpoint can therefore
  be shown as an encoder source as well as a generation model.
- Latent/image links may help identify dimensions or task type but do not prove
  that a text prompt reaches a sampler. Earlier refinement branches are not
  automatically treated as prompt consumers.
- Known model-loader classes use an explicit registry. Conservative schema and
  combo checks can recognize some additional MODEL-producing loaders. Unknown
  transforms are marked inferred; ambiguous model merges are not resolved by
  arbitrarily selecting the first global model.
- Malformed or unrecognized third-party schemas fail closed as unavailable;
  exception text is not returned.

Profile recognition covers the packaged families listed below. A filename
match is only an inferred hint, not verified architecture. Recognized,
allowlisted asset metadata may supply an untrusted `family_hint`, still matched
against the curated profiles. The feature does not expose asset descriptions,
trigger words, training tags, sidecar bodies, or arbitrary metadata. Existing
asset-tool permissions are unchanged. Metadata hints reuse the existing local
asset index and inspect only JSON values under recognized keys such as
`modelspec.architecture`, `ss_base_model_version`, `base_model`, and
`architecture`; conflicting hints are discarded. The declaration remains an
unverified claim, not verified model identity.

## Bounded inspection and privacy

The implementation bounds each execution snapshot to 300 nodes and 800 edges,
graph traversal depth 20, 40 returned items per detailed result, and 32
inspection calls per execution. It reads metadata for at most 32 distinct
assets per execution-local inspection object; this budget is shared across its
repeated tool calls.
Node IDs are limited to 80 safe ASCII characters; class names to 100 and
filenames to 200. Absolute paths, traversal components, and unusual filename
characters are rejected; relative Windows separators are normalized.

The bundled manifest is limited to 64 profiles and 64 KiB. Individual tool
results are limited to 18,000 characters; automatic request context is
limited to 5,000 characters. Truncation is reported rather than implying a
complete graph. Automatic context uses a compact allowlist and can omit detail
when over budget.

When enabled, returned facts and context are sent to the configured LLM
provider. The safe frontend projection excludes prompts, credentials, raw
widget values, node titles, layout notes, extras, and provider data; execution
projection likewise returns only allowlisted facts rather than arbitrary
prompt/widget content. The default `related` scope also excludes unrelated
branches. Treat model filenames and metadata hints as untrusted information. Explicit `workflow`
scope can include sanitized structural and model facts from otherwise
unrelated branches. Enabling the tool permits the model to choose that broader
scope without a separate user confirmation. Do not enable the feature if the sanitized
graph facts should not be sent to that provider. See [Security](security.md).

Disabling `inspect_workflow_tool` prevents **new** inspection calls. It does
not erase inspection results already stored in conversation history; those
complete native/JSON exchanges can still be sent to the provider on later
turns. Disablement is not retrospective data removal. Use a fresh conversation
when previously stored inspection facts must not be included.

## Bundled prompting profiles

Profiles are packaged offline in
[`resources/workflow_profiles/manifest.json`](../resources/workflow_profiles/manifest.json).
Each profile record includes its source URL(s); these are also emitted with
profile guidance so maintainers and users can verify the source. The current
set is:

| Family | Source |
| --- | --- |
| Stable Diffusion 1.5 | [Model card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) |
| SDXL | [Base model card](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) |
| Pony Diffusion V6 XL | [Model card](https://civitai.com/models/257749/pony-diffusion-v6-xl) |
| Illustrious XL v0.1 | [Model card](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0) |
| NoobAI XL 1.0 | [Model card](https://huggingface.co/Laxhar/noobai-XL-1.0) |
| FLUX.1 | [Official text-to-image guide](https://github.com/black-forest-labs/flux/blob/main/docs/text-to-image.md) |
| FLUX.2 | [Official pro/max prompting guide](https://docs.bfl.ai/guides/prompting_guide_flux2) |
| MOSS-Image | [User guide](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md), [prompt enhancer guide](https://github.com/OpenMOSS/MOSS-Image/blob/main/skills/moss-image-prompt-enhancer/SKILL.md) |
| Qwen-Image | [Model card](https://huggingface.co/Qwen/Qwen-Image) |
| Z-Image | [Turbo model card](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), [base/Turbo discussion](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/discussions/8) |
| Wan2.1 | [Official repository](https://github.com/Wan-Video/Wan2.1) |
| Wan2.2 | [T2V-A14B model card](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B) |
| HunyuanVideo | [Model card](https://huggingface.co/tencent/HunyuanVideo) |
| LTX-Video | [Model card](https://huggingface.co/Lightricks/LTX-Video) |
| LTX-2 | [Official repository](https://github.com/Lightricks/LTX-2), [model card](https://huggingface.co/Lightricks/LTX-2) |
| MiniMax H3 | [Model card](https://huggingface.co/MiniMaxAI/MiniMax-H3), [video prompt guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md) |

Guidance is model- and sometimes version-specific. For example, the MOSS-Image
guides recommend natural-language captions for ordinary images, preserving
visible text exactly; the Base guide additionally documents a particular tag
order and negative-prompt behavior. These are not universal rules. Do not
sprinkle generic quality-tag spam, assume one weighting syntax, or transfer
Turbo/dev/base-specific behavior to another version. Unknown or ambiguous
families are left unresolved rather than guessed.

Profiles are bundled only: there is no user profile loader or network
auto-fetch. A valid manifest profile record has exactly these fields:
`id`, `name`, `revision`, `aliases`, `filename_markers`, `guidance`, and
`sources`. Keep the record within the manifest validators' size/count limits,
use HTTPS source URLs, and validate that each claim is scoped to that family
and version. Malformed or duplicate-ID records are ignored. The deterministic
`profiles_revision` digest includes valid profile contents (including each
revision).

When adding support for a loader, extend the workflow resolver conservatively:

1. Add known loader input semantics to `MODEL_NODES` and the matching output
   types to `KNOWN_OUTPUTS`. Existing known families include
   `CheckpointLoaderSimple`/`CheckpointLoader`, `UNETLoader`/
   `DiffusionModelLoader`, `UnetLoaderGGUF`/`UNETLoaderGGUF`, `CLIPLoader`,
   `DualCLIPLoader`/`TripleCLIPLoader`, `CLIPLoaderGGUF`/
   `DualCLIPLoaderGGUF`, `VAELoader`, `LoraLoader`, and
   `LoraLoaderModelOnly`. These registrations are specific node classes, not a
   claim to support every version or node in a plugin. Known model-path
   transforms also include `CFGGuider`, `BasicGuider`,
   `ModelSamplingDiscrete`, `ModelSamplingContinuousEDM`,
   `ModelSamplingSD3`, `ModelSamplingAuraFlow`, `ModelSamplingFlux`, and
   `CLIPSetLastLayer`; these are semantic path hints, not loader registrations.
2. Add only justified setting/dimension semantics to the positive allowlists
   (`SETTINGS_BY_NODE`, `DIMENSION_NODES`, and related keys); do not expose
   arbitrary widget values.
3. If a third-party loader is handled by schema fallback instead of an explicit
   registration, require a declared MODEL output, a registered filename combo,
   and a recognized model filename extension. Keep model and CLIP port
   provenance separate.
4. Preserve inferred confidence for unknown transforms and ambiguity for model
   merges. Add focused tests for real port wiring, unknown/malformed schemas,
   and the new loader before relying on the result.

This is not a general arbitrary-node graph traversal engine. Unknown
versions, quantizations, and variants may remain unresolved; a filename match
does not verify architecture.

## Cache behavior

On the currently tested ComfyUI host, `PromptExecutor` fingerprints nodes
without `dynprompt`; hidden prompt data is also absent at that point. Therefore
the extension cannot calculate an accurate graph-specific fingerprint for an
opted-in LLM execution. When workflow inspection or context is enabled, the
affected Agent Config or Chat returns a non-reusable fingerprint, so those
executions rerun even with an unchanged graph and fixed seed. This does not
globally disable ComfyUI caching. With workflow options disabled, normal
fixed-seed cache reuse remains in effect.

The installed executor drops undeclared legacy scalar inputs before calling
V3 nodes. Config and Chat recover only typed legacy awareness settings from
their own execution-local hidden prompt. During fingerprinting that prompt is
unavailable: API submissions omitting both canonical and legacy controls use
conservative non-reusable fingerprints. Explicit canonical `false` retains the
ordinary disabled-feature caching path.

Conversation history remains append-only; complete historical tool exchanges
are not filtered for prefix caching. Compatible version-2 **compaction
checkpoints** can be reused because their summary boundary indexes that same
history. Older awareness checkpoints indexed a filtered transcript and are
invalidated once. **Usage anchors** are a different optimization: previously
measured provider token usage is only reusable for a compatible outbound
prefix. The current conservative policy disables anchor reuse for workflow-aware
or workflow-history sessions even when a compaction checkpoint is reusable.
Transient automatic context is neither persisted nor compacted into history.

## Example

[`examples/workflow-context-api.json`](../examples/workflow-context-api.json)
is a headless `/prompt` API example, not a GUI-importable workflow. Replace
`REPLACE_WITH_YOUR_LLM_ID` and `REPLACE_WITH_YOUR_CHECKPOINT.safetensors` with
values valid for your server and installation. Select the actual provider model
through your usual connection/model workflow before submitting it. The example
uses an Agent with inspection enabled and a text preview sink; it intentionally
has no image-generation output node, so it does not load generation weights or
generate an image. It was schema-validated on the tested ComfyUI host after
selecting a model; the placeholder file itself was not executed.

## Troubleshooting

| Symptom | Likely explanation / next step |
| --- | --- |
| `unavailable` or no current node | The execution snapshot or current node ID is unavailable. Ensure the Agent/Chat node is executing in the intended workflow; don't substitute a browser preview as evidence. |
| A node ID is not found | IDs are execution-specific. Request `topology` or `summary` again and use an ID from that result. |
| An unconnected Agent does not inspect | Connect **LLM Agent Config** and enable `inspect_workflow_tool`; its default and generic Agent defaults are off. |
| Model identity or branch is unresolved | A selector may be dynamic, a schema may be unknown, the filename may fail safe validation, or the graph may be ambiguous/truncated. Check the actual connected loader and configuration; don't infer identity from a nearby node. |
| Output says truncated or partial | Narrow to `related`, ask for one section, or request a specific node. Missing entries are not evidence that a node/setting is absent. |
| Enabled workflow feature reruns every time | Expected on the current host: opted-in fingerprints are non-reusable because graph data is unavailable at fingerprint time. Disabled options preserve ordinary fixed-seed reuse. |
| Provider rejects a request for context size | The 5,000-character cap is not a tokenizer/token guarantee. Shorten the request or history, use existing context-management settings, or disable workflow context. |

## Verification evidence and limits

The current modular implementation's final root aggregate reported 344 Python
tests (343 passed, one guarded Credential Manager skip) and 34 Node tests.
Current workflow-host evidence is recorded in the
[implementation report](implementation-report.md); older counts and
correction-specific runs below describe earlier verification snapshots, not
the latest aggregate.

Fresh bounded verification used ComfyUI 0.45.6 (Python 3.13.7, NumPy 2.4.6,
frontend 1.58.5), CPU mode, an isolated loopback PromptServer fixture, and an
ephemeral mock OpenAI-compatible provider. After the targeted corrections,
Python discovery completed 311
tests, with one Windows Credential Manager opt-in skip; all five Node CJS
files passed (26 tests). The installed-executor host harness passed 28
scenarios over 36 captured provider requests, including individual inactive-node
inspection, active/bypassed/muted/mixed LoRAs, legacy scalar API
aliases, their cache invalidation, and canonical-false precedence. Captured-request
integration tests cover frontend snapshot privacy/mutation isolation and
serialized frontend/canvas/seed semantics.

Earlier Chrome DevTools browser interaction with the isolated fixture completed
nine successful `/prompt` queue submissions over 16 captured mock-provider
requests. It exercised `app.queuePrompt`, an actual rendered Run-button click,
headless HTTP submission, and browser load/save round-trips for pre-awareness
and layout-1 Agent/Chat fixtures, including preservation of prompts, settings,
and RAG links. Checks covered bypassed and restored execution branches,
configured-vs-active model reporting, unrelated bypass-loader exclusion,
muted mode, explicit canonical `false` against legacy aliases, and automatic
context across seed changes. A final headless legacy-scalar API submission
also verified the installed executor compatibility fix through live HTTP.
The rendered canonical tool label/order and
web/local-network widget visibility, sizing, and retained value were verified.
The queue fixture has no generation output sink: only the LLM and PreviewAny
consumer path ran; no diffusion/video generation weights were loaded.

The correction-specific live HTTP rerun completed 10 successful queues and
12 captured mock-provider requests. It checked sanitized bypassed/muted node
detail, active/inactive LoRA provenance, deterministic context across canvas
ordering and seed changes, the 5,000-character cap, stable tool-only prefixes,
and absence of synthetic workflow user turns. These were websocket-observed
HTTP queue executions, not new rendered-browser interactions. The isolated
host was stopped afterward.

This was Windows-only test-fixture verification. The mock provider does not
measure real provider tokenization, KV/prefix-cache behavior, or performance.
Serialized subgraph internals and unknown/custom schema mappings remain
conservative/partial as described above.

The commands for the bounded local checks are:

```powershell
& 'C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe' -m unittest discover -s tests -q
node --test tests/*.cjs
& 'C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe' tests/run_workflow_host.py --comfy-root 'C:\Users\ahmed\ComfyUI'
```

The Python executable must be the installed ComfyUI environment's Python; a
system Python may lack required host dependencies. The host harness captures
HTTP requests through a test fixture server; it does not start a new production
service or load model weights. To start the isolated HTTP fixture host for
manual UI/queue verification, use:

```powershell
& 'C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe' tests/run_workflow_http.py --comfy-root 'C:\Users\ahmed\ComfyUI' --port 8190
```

While that fixture is running, repeat the affected queue checks in another
terminal:

```powershell
& 'C:\Users\ahmed\ComfyUI\venv\Scripts\python.exe' tests/check_workflow_http.py
```

It binds only to loopback, uses an ephemeral mock provider, and must not be
used as a normal ComfyUI instance. It loads no generation weights. The browser
and queue evidence above is from this isolated fixture, not a production
provider or image-generation run.

## Related documentation

- [Agent tools](tools.md)
- [Node reference](nodes.md)
- [Conversation memory and cache behavior](conversation-memory.md)
- [Security](security.md)
