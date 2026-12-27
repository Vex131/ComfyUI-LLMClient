# Node reference

The registry in `nodes/registry.py` exposes twenty-one public node IDs. IDs and display names are workflow contracts. `Generate` is the sole generation node; it returns `output`, `reasoning`, `session`, and `stats` as STRING outputs.

Each public node has a Markdown page in ComfyUI's native **Node Help** panel.
Parameter and output hover tooltips provide shorter explanations. Help does not
add widget rows or change saved workflow values.

On both extraction nodes, the `text` and `patterns` editors expand from three
to ten visible lines, including wrapped lines, then scroll internally. Clearing
text shrinks them again, using the same sizing behavior as Generate's prompts.

## Provider and generation

### LLM Provider

ID: `LLMProvider`. Inputs: `base_url` (default `http://127.0.0.1:8080/v1`; `/v1` is appended if missing) and `model` (initially prompts to test connection). Output: `model` (`LLM_PROVIDER`). Test Connection refreshes models and supported-server metadata. Manage API Keys stores credentials outside workflows.

### LLM Model Config

ID: `LLMModelConfig`; output `model_config` (`LLM_MODEL_CONFIG`).
All seven sampling controls initially display **Default**, which sends no
value and leaves the provider's setting unchanged. Click Default to enter a
number; use the reset control to return to Default. Each field occupies one
row, with no separate default-toggle rows.

The visible order is `temperature`, `top_p`, `top_k`, `min_p`, a collapsed
**Penalties** section, `max_output_tokens`, and `timeout`. Expand Penalties to
edit `repetition_penalty`, `frequency_penalty`, and `presence_penalty`.
Collapsing the section preserves active overrides.
To connect an upstream numeric value, right-click the node and choose
**Sampling inputs → Use input: \<field\>**. An attached link overrides Default;
disconnect it before choosing **Use widget** to return to the compact control.

| Sampling field | Initial numeric edit value | UI range | Meaning when explicitly sent |
| --- | --- | --- | --- |
| `temperature` | 1 | 0–4 | Lower values favor predictable wording; higher values allow more variation. |
| `top_p` | 1 | 0–1 | Limit choices by cumulative probability; 1 disables this filter. |
| `top_k` | 0 | -1–1000, integer | Limit choices to this many likely tokens. The meaning of 0 and -1 depends on the provider. |
| `min_p` | 0.05 | 0–1 | Keep tokens at least this fraction as likely as the most likely token. Higher values narrow choices; 0 disables this filter. |
| `repetition_penalty` | 1 | 0.01–10 | Above 1 discourages repeated tokens; 1 disables the penalty; below 1 encourages repetition. |
| `frequency_penalty` | 0 | -2–2 | Positive values discourage tokens based on how often they appeared; 0 disables the penalty; negative values encourage repetition. |
| `presence_penalty` | 0 | -2–2 | Positive values discourage tokens that appeared at all, regardless of count; 0 disables the penalty; negative values encourage reuse. |

**Default is a separate state, not a numeric sentinel.** Explicit `-1` is
sendable for `top_k`, `frequency_penalty`, and `presence_penalty`; it does not
mean Default. Leaving a field at Default does not disable a provider's own
penalty or filter; explicitly sending its neutral value does.

`max_output_tokens` still defaults to `-1` (omit the output limit);
`timeout_seconds` defaults to 300. There are no public `max_context` or
`max_tokens` inputs.

Support and accepted ranges depend on the provider/model. Enable overrides
only on compatible endpoints; explicitly selected values are sent as named
above, without silently dropping unsupported parameters or retrying without
them.

For API workflows using the configuration node, each numeric input has an
independent Boolean `<field>_use_provider_default` input: true omits the
parameter, false sends the number. The compact controls manage these
Booleans without extra visible rows. For older API workflows that omit the
three original fields' Boolean inputs, negative numbers retain their historical
meaning of Default; nonnegative values remain explicit.

For API workflows supplying `model_config` dictionaries directly,
`sampling_defaults` is a list of sampling field names to omit. With this
list present (including an empty list), all other supplied numeric sampling
fields are explicit, including `top_k=-1`. Neither the list nor the Boolean
inputs are sent to the provider. Legacy dictionaries without this list retain
the original temperature/top-p/top-k `-1` sentinel behavior. Omitted numeric
keys always leave provider settings unchanged.

Older saved Model Config nodes migrate their original negative sampling values
to Default, preserve explicit values and limits, and retain any previously
saved penalty overrides.

Optional `image_config` (`LLM_IMAGE_CONFIG`) sits immediately above `video_config`
(`LLM_VIDEO_CONFIG`). They accept LLM Image Config and LLM Video Config respectively.
These extension submission settings are not provider sampling parameters and
do not add configuration sockets to Generate.

### LLM Image Config

ID: `LLMImageConfig`; display name **LLM Image Config**; category **LLM Client**;
output `image_config` (`LLM_IMAGE_CONFIG`). Controls only packaging of explicit
IMAGE inputs through Model Config. Its controls are `max_megapixels=0`
(preserve input dimensions; positive values cap each transmitted image's pixel area in millions of pixels), and
`image_labels=true` (include labels for multiple explicit images). Dimensions
are aspect-preserving and images are never upscaled; `0` and values below `-1`
are invalid. Images are always transmitted as lossless PNG, preserving alpha
from IMAGE tensors regardless of source format. There are no encoding, quality,
WebP, background-color, or provider image-detail controls. Use upstream image
nodes for editing; see [Multiple images](multiple-images.md).

### LLM Video Config

ID: `LLMVideoConfig`; category **LLM Client**; one output `video_config`
(`LLM_VIDEO_CONFIG`). Connect to Model Config, not Generate. Configuration can be
shared without sharing mutable execution state. This node does not accept or
decode video. Generate accepts the native VIDEO separately and submits selected
frames to image-capable models; no native video or audio transport is supported.

| Setting | Default | Range / meaning |
| --- | --- | --- |
| `mode` | `auto` | `auto` or `sampled_frames`; both use sampled images. Explicit legacy `native` fails. |
| `sampling` | `fixed_fps` | `all_frames`, `fixed_fps` (fixed temporal), or `uniform_count`. |
| `sampling_unit` | `fps` | `fps` or `interval_seconds`; fixed temporal sampling only. |
| `sample_fps` | 2.0 | Any positive finite requested FPS for `fixed_fps`; frames are selected, not interpolated. |
| `interval_seconds` | 5.0 | Positive spacing for fixed temporal sampling with interval units. |
| `target_frames` | 128 | Positive target count for `uniform_count`. |
| `remove_duplicates` | false | Optional near-duplicate removal for static footage; may lose subtle movement; ignored for `all_frames`. |
| `context_overflow` | `reduce_frames` | `error`, `reduce_frames`, `reduce_resolution`, or `balanced`. |
| `max_megapixels` | 0.5 | Maximum pixel area per transmitted frame, in millions of pixels; 0 means original dimensions; no upscaling. |
| `min_megapixels` | 0.05 | Positive minimum area limit used by resolution-reduction policies; it must not exceed a nonzero maximum. Naturally smaller frames are not upscaled. |
| `start_time` / `end_time` | 0 / -1 | Inclusive/exclusive logical segment; -1 means video end. |
| `frame_timestamps` | true | Include logical timestamp labels; internal timing remains available. |
| `calibrate_frame_tokens` | false | Authorize bounded sample-frame probes while preparing new VIDEO input; may consume inference time or credits. Compatible saved estimates can be reused even when off. |
| `include_audio` | false | Opt into available source audio. Current generation adapters cannot transport it; connect Audio RAG for retrieval. Audio absent from image-only components cannot be recovered. |

The controls displayed depend on the selected strategy; hidden, linked, and
inactive saved values are preserved. `all_frames` is bounded by independent
decode, attachment, context, payload, and serialization limits. V2 requires
reliable serving capacity or an explicit Context Management target. Context
planning is approximate and does not replace the final provider count gate.
The current node has fourteen settings, with no device, version, old frame allowance,
or upgrade control. Fixed Interval is consolidated through units; unqualified
intelligent methods and their sensitivities are removed. Obsolete nodes require
manual correction or recreation, not automatic migration. See the
[sampled-frame video guide](video-support.md) and
[`examples/video/`](../examples/video/README.md).

### Modality RAG configuration nodes

**LLM Document RAG Config** (`LLMDocumentRagConfig`) outputs
`document_rag` (`LLM_DOCUMENT_RAG_CONFIG`): local embedding model, `GPU`/`CPU`
device, chunk size (800; 64–16,000), overlap (150; 0–2,000 and less than size),
and optional trusted execution profile.
**LLM Visual RAG Config** (`LLMVisualRagConfig`) outputs `visual_rag`
(`LLM_VISUAL_RAG_CONFIG`) and selects one installed image/text model for images
and/or sampled video frames, not a temporal encoder. Four presets are available:
CLIP B/32, CLIP L/14, SigLIP Base, and SigLIP SO400M. Images are enabled by
default; video indexing is opt-in. The deprecated image and video RAG nodes
remain available for existing workflows.
**LLM Audio RAG Config** (`LLMAudioRagConfigV2`) outputs `audio_rag`
(`LLM_AUDIO_RAG_CONFIG`) and selects the installed audio/text model preset
(`laion/clap-htsat-unfused`); similarity is not transcription. The
original `LLMAudioRagConfig` remains available for saved workflows.

Connect these optional nodes to the matching inputs on the existing LLM RAG
Config. It remains the coordinator; old RAG Config model, device, chunking, and
media settings remain supported. The node-level help pages describe each
connection. Models must be installed before selection. Local CPU and GPU
embedding/retrieval checks passed for SigLIP Base and CLAP with synthetic media;
this is not a production-scale benchmark or provider-quality qualification.
The other visual presets have not had real-model local checks. Media retrieval
and provider handoff remain **PARTIAL** outside those bounded checks.

### LLM Audio Config

ID: `LLMAudioConfig`; output `audio_config` (`LLM_AUDIO_CONFIG`), connected
through LLM Model Config. `max_duration` defaults to 120 seconds (positive,
maximum 3600); `channels` defaults to `preserve` or can explicitly be `mono`.
This bounds native waveform preparation; it does not enable generation audio
transport. Audio input or video `include_audio=true` requires LLM Audio RAG
configuration for retrieval and otherwise fails clearly. Native host media
bytes are ephemeral-only; persistent retrieval requires permitted file sources.

### LLM Generate

ID: `LLMGenerate`. Required input: `model` (`LLM_PROVIDER`). Optional inputs: `model_config`, `agent_config`, `context_management`, `image`, `files`, `system_prompt_input`, `prompt_input`, `session`, `debug` (`LLM_DEBUG_CONFIG`), `video` (native `VIDEO`), and `audio` (native `AUDIO`). Audio preparation is not audio generation transport: current adapters reject audio unless the configured Agent RAG path includes Audio RAG. The prompt inputs are dedicated STRING sockets labeled `system_prompt` and `prompt`. Each connected value overrides its local multiline editor (including an empty string); disconnected editors retain their drafts. Both editors default to empty; `json_schema` is also empty, optional, and connectable. Outputs, in order: `output`, `reasoning`, `session`, `stats` (all STRING).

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

Connect Load Video or Create Video directly to `video`; IMAGE and VIDEO may be
connected together. Optional LLM Video Config connects only through Model Config.
Without it, video uses automatic sampled-frame defaults. Reference images and
sampled frames share applicable provider and resource limits, including
historical images. There is no universal attachment-count ceiling. Frames are selected visual observations, not
continuous motion or audio understanding. See [Sampled-frame video](video-support.md).

The session controls provide create/select/list/filter/delete operations. New sessions receive generated timestamp labels; rename is not supported. Memory defaults off, sessions are selected through the session control. Seed defaults to -1 (random/omitted) and supports -1 through 2147483647; `control_after_generate` retains its normal behavior.

Generate owns `reasoning_effort` (default `default`, which omits the request
override). Image labeling is owned by optional Image Config and defaults to
true when disconnected. It applies only to multiple explicit IMAGE inputs;
sampled video frames and inherited media retain their existing behavior.
Advertised reasoning modes and custom values use one control.

The automatic [live execution footer](execution-status.md) shows stages, total
elapsed time, request/iteration information and generated usage. Provider-reported
tokens are distinguished from partial measurement and character fallback; speed
is shown only when measurable during generation. Context, cached input and new
input share one compact section; only the context-capacity bar remains.
**Live stats** defaults ON and is the sole monitoring switch on Generate. With
Live stats OFF the optional status area is hidden entirely and reserves no
space. Status is runtime-only and does not stream generated text. Final stats remain
available with Live stats OFF. Routine console logs default OFF without Debug
Config; the removed Logs widget is not a hidden logging control.

JSON controls: `output_format` is `text` (default) or `json`; text ignores JSON settings. A nonempty schema is mandatory validation input in JSON mode; empty schema means strict JSON parsing without schema validation. `json_enforcement` is `auto` (default), `native`, or `local`; retries default to 1 (range 0–3). See [Structured output](structured-output.md).

## Configuration nodes

### LLM Debug Config

ID: `LLMDebugConfig`; display name **LLM Debug Config**; category **LLM Client**;
output `debug` (`LLM_DEBUG_CONFIG`). Connect to Generate's optional `debug` input.
One config can be shared by multiple Generate nodes without sharing conversations.

| Setting | Default | Purpose |
| --- | --- | --- |
| `console_logs` | true | Master control for optional console output and diagnostic collection |
| `log_level` | INFO | Execution-local INFO or DEBUG verbosity |
| `request_diagnostics` | false | Bounded request metadata, not request/response bodies |
| `cache_diagnostics` | false | Detailed compatibility and measured-cache explanations |
| `performance_profiling` | false | Bounded client timing aggregates and completion summary |
| `effective_prompt_trace` | false | Actual outbound system instructions in local logs; **may disclose confidential instructions** |
| `live_stats_interval` | 1.0 | Seconds between periodic live metrics; FLOAT, 0.1–10.0, step 0.1 |

Advanced categories require `console_logs=true`; disabling it avoids collection
performed solely for suppressed output. With `console_logs` OFF the node hides
the dependent rows (`log_level`, `request_diagnostics`, `cache_diagnostics`,
`performance_profiling`, `effective_prompt_trace`) and reserves no space for
them; their saved values persist and the rows return when the switch is enabled
again. `live_stats_interval` stays visible because it is independent of console
logs. Errors and critical security/data-integrity warnings remain independent.
Debug settings are not inherited through sessions, stored in memory, included in
provider payloads or used for cache compatibility.
See [diagnostics and privacy](execution-status.md#debug-configuration).

The interval is independent of `console_logs` and applies only with Generate's
existing Live stats switch ON. Without Debug Config, or with an older payload
omitting the interval, it defaults to one second. Important state transitions
remain immediate. Shorter intervals increase monitoring work; longer intervals
reduce numerical refresh frequency, not provider streaming frequency or inference
speed. The field is appended after existing widgets to preserve positional saves.

### LLM Context Management

ID: `LLMContextManagement`; output `context_management` (`LLM_CONTEXT_MANAGEMENT`). Defaults: `max_context=-1`, `auto_compaction=false`, buffer `15%`, `keep_recent_tokens=2048`, `include_workflow_context=false`. Capacity discovery/planning remains active with compaction off. V2 video specifically requires reliable serving capacity or an explicit target even when compaction is off; it plans baseline request, output reserve, and uncertainty/management margin before decoding. The margin is planning headroom, not a provider limit. See [Context and memory](context-and-memory.md).

### LLM Agent Config

ID: `LLMAgentConfig`; output `agent_config` (`LLM_AGENT_CONFIG`). It contains only tool registration (`dynamic`, default; `static`; `discovery`), protocol (`auto`, default; `native`; `json`), and controls for `assets_tool=true`, `inspect_workflow_tool=false`, `web_tool=true`, `allow_local_web=false`, and `max_iterations=18`, plus optional `rag_config`. It does not own general generation settings, prompts, output format, or workflow-context settings. Registration controls advertised representation; authorization is checked separately at invocation. Empty enabled-tool configurations remain in their selected strategy.

### LLM RAG Config (current and legacy)

The current node is `LLMRagConfigV3`, displayed as compact **LLM RAG Config**;
it outputs `rag_config` (`LLM_RAG_CONFIG`) for Agent Config. Connect one or
more of `document_rag`, `visual_rag`, and `audio_rag`; at least one
is required. `top_k`, retrieval strategy, and persistence are always available.
Candidate, context, and media budgets are collapsed advanced controls; reranking
and persistence-specific controls are conditional. Normal workflows use this
node with the typed modality nodes described above.

The original `LLMRagConfig` is registered as **DEPRECATED**. Its historical
schema and execution are unchanged, including explicit native verification,
legacy embedding controls, and `media_sources`. `LLMMediaSources` is also
deprecated; its ID, type, paths, and annotation fields remain for saved graphs.
There is no automatic rewrite, so old editor and API graphs retain their exact
legacy behavior. Do not use these legacy nodes in new examples.

The following describes historical `LLMRagConfig` fields only; these are not
the V3 widget surface. In particular, native verification, legacy embedding
fields, and `media_sources` are unavailable on V3:

| Input | Default | Meaning |
| --- | --- | --- |
| `retrieval` | `semantic` | `lexical`, `semantic`, `hybrid`, `hybrid_rerank`; only reranking shows `reranking_model`. |
| `persistence` | `ephemeral` | `automatic` explicitly retains a derived collection; `collection` shows `collection_name` for retained native content. |
| `chunk_size` / `chunk_overlap` | 800 / 150 | Extracted-character target/overlap, separately bounded by actual model tokens. |
| `candidate_count` | 40 | Candidates per retrieval stage before final selection. |
| `context_bytes` | 16,000 | UTF-8 passage-text budget. |
| `neighbor_count` | 0 | Nearby passages to consider per side without crossing section/page boundaries. |
| `context_tokens` | 4,096 | Passage budget in embedding-tokenizer tokens; lexical-only retrieval conservatively counts UTF-8 bytes. This does not measure the generation model's tokens. |
| `embedding_config.execution_profile` | Empty | Optional trusted operator execution profile for embedding; it cannot select a physical GPU route directly. |
| `reranking_precision` | `model-default` | Qwen reranker precision choice (`bf16`, `fp32`, `fp16` also available), subject to operator policy and hardware; explicit low-precision CUDA choices are not a live qualification. |
| `reranking_instruction` | Empty | Optional Qwen reranking instruction; unsupported backends reject a supplied instruction. A reranking score is relevance, not truth. |
| `reranking_device` | `inherit` | Inherit embedding device or select CPU, GPU, or provider default, subject to operator policy. |
| `reranking_execution_profile` | Empty | Optional trusted operator execution profile for reranking. |
| `verification` | `disabled` | Optional text-candidate verification: `profile` selects a trusted named verifier; `native` requires a separately selected provider/model plus a matching operator-isolated resource profile. It never silently uses Generate's provider. |
| `verification_instruction` | Empty | Optional instruction, up to 4,096 UTF-8 bytes. |
| `verification_candidates` | 16; 1–32 | Maximum retrieved text candidates assessed per verification call. |
| `evidence_selection` | `broad` | Accepted classes: supporting/contradictory/contextual; `support_or_contradict`; `support_only`; or `classify_only`. A successful result may select no candidates. |
| `media_sources` | Optional | Typed `LLM_MEDIA_SOURCES` input from LLM Media Sources. |
| `visual_model` / `audio_model` | CLIP / CLAP IDs | Local multimodal adapter profiles; live qualification is pending. |
| `media_limit` | 4 | Maximum distinct media evidence candidates/references; visual dispatch is separately opted into by `search_documents.include_media`. |
| `lexical_candidates` | 0 | Optional lexical-stage budget; `0` inherits `candidate_count`, or set 1–200 up to `candidate_count`. |
| `semantic_candidates` | 0 | Optional semantic-stage budget; `0` inherits `candidate_count`, or set 1–200 up to `candidate_count`. |
| `rerank_candidates` | 0 | Optional reranking-stage budget; `0` inherits `candidate_count`, or set 1–200 up to `candidate_count`. |

These stage-specific candidate controls are appended after the existing inputs
to preserve saved widget positions. They narrow an individual stage only; they
cannot exceed `candidate_count` or the operator's configured retrieval ceiling.

Custom `embedding_model_path` is visible only for the local model selection.
`reranking_model` is a registered installed profile ID, default
`bge-reranker-v2-m3`, not an arbitrary external path. Advanced numeric settings
retain their saved values when hidden by the host.

Example: **Load Files → Generate.files**, **RAG Config → Agent Config → Generate.agent_config**.
For V3 persistent hybrid retrieval, select `retrieval=hybrid` and
`persistence=collection`, then configure the conditional collection name and
storage fields. Document embedding/device/chunk settings belong to the
Document RAG Config node.
For reranking, select `hybrid_rerank` and an installed reranker. Reattaching files
updates the named collection; without attached files, collection mode searches
its retained contents. Explicit persistence writes extracted text and indexes;
disconnecting the node does not erase them. API collections are separately
owned and not selectable through a native collection name.

Media retrieval is **PARTIAL**: Agent `search_documents` can opt into
revision-checked still-image/sampled-video evidence dispatch when visual input
is supported by the generation provider. It is not live-qualified; audio
references are not attached. OCR, automatic captions, and temporal video
understanding are not implemented. See
[multimodal retrieval](multimodal-retrieval.md).

Only the deprecated original `LLMRagConfig` offers native verification.
Verification is text-only and evaluates retrieved candidates; it does not assess
media evidence. Failed or malformed verifier responses stop selection as
unqualified outcomes rather than rejecting candidates. Successful classifications
are model assessments, not a guarantee of factual truth or live model quality.
V3 has no generative verification control. Leave legacy verification disabled
for ordinary hybrid or hybrid-rerank search; neither
needs a generative verifier. Verification recovery and operator-supported JSON
enforcement are described in the [API contract](retrieval-api.md#structured-output-diagnostics-and-recovery);
they add no node controls or saved-workflow migration.

## Files and other utility nodes

### Load Files

ID: `LLMLoadDocuments`; input `file_path` (optional, empty); output `files` (`LLM_DOCUMENTS`). Upload controls put supported selections under `ComfyUI/input/llm_documents/<id>/` and set `input:llm_documents/<id>`. See [Files and RAG](files-and-rag.md).

### LLM Text Preview

ID: `LLMTextPreview`. Required `text` STRING input; output `text` STRING is an exact passthrough. The read-only preview is bounded and does not serialize execution output into widget/workflow state. See [Text Preview](text-preview.md).

### LLM Pattern Extract

ID: `LLMPatternExtract`. Inputs: multiline `text` (empty), optional connected `text_input` (takes precedence, including empty), `mode` (`json` default or `regex`), multiline `patterns` (default positive/negative prompt declarations), and optional `on_missing` (`continue` default or `block`). Add one line per output, such as `positive =` to read the matching JSON key without repeating it, or `positive = prompts.positive` for a nested key. Outputs grow with the declarations and are all STRING, even when the source value is a number. The first twelve direct API output indices are preserved; further outputs use internal typed adapters when queued. Regex extracts named `value`, group 1, or the full match. `continue` returns empty strings for missing values; `block` blocks all downstream branches. Hover over inputs or open native **Node Help** for examples. See [extraction compatibility and API routing](typed-extraction.md#legacy-compatibility).

### LLM Typed Pattern Extract

ID: `LLMTypedPatternExtract`. Inputs: multiline `text` (empty), optional connected `text_input` (takes precedence), `mode=json`, multiline `patterns` (default positive, negative, seed, steps, width, height, cfg, sampler, scheduler and denoise declarations), and optional `on_missing` (`block` default or `continue`). Declarations use `label : TYPE = path`; leave the path blank to use the label as the JSON key. Outputs grow with declarations without a fixed count or per-type cap. Output sockets appear in declaration order and wires follow their sockets when lines move; each type's sockets carry that type's declarations in line order, with existing direct API indices preserved and further fields routed through internal typed adapters. INT outputs preserve large seeds exactly within the shared parser's numeric bounds. `block` skips all branches if a field is missing; `continue` skips only missing fields' branches. Neither invents values; invalid JSON, null and wrong types still fail. Hover over inputs or open native **Node Help** for examples. See [Typed extraction](typed-extraction.md).

### LLM Unload

ID: `LLMUnload`. Inputs: required `model` (`LLM_PROVIDER`), `mode` (`release_all` default; `offload_vram_to_ram` (vLLM only)), optional `text` STRING. Outputs, in order: `status` STRING and `text` STRING passthrough. Provider support depends on server; operations have an internal 120-second deadline. llama.cpp must run in router mode; Strata and llama.cpp reload on inference. vLLM requires the sleep/development API and LLMClient restores a known sleep level before generation. Do not manage vLLM sleep concurrently from other clients; if ComfyUI restarts while vLLM sleeps, or recovery fails, recover or restart the provider before inference. Existing wake-up workflows must remove that node; unsupported offload selections must be explicitly changed to release_all.

### Free ComfyUI Models

ID: `LLMFreeComfyModels` (display name **Free ComfyUI Models**). Inputs: required `anything` (matched passthrough type) and `mode` (`free_vram` default or `free_vram_and_ram`). Outputs, in order: `anything` (same matched type, unchanged), `status` STRING. It frees ComfyUI-managed models/unused device cache (or also invokes Python garbage collection); it does not control external LLM servers or guarantee referenced weights leave memory.

## Current workflow contract

Only the current sixteen nodes and their current inputs are supported. The extension does not migrate old graphs, infer old widget positions, alias retired node inputs, or import historical Chat/Agent sessions. Recreate obsolete nodes and reconnect them using the current schema. Keep old workflow files and session backups separately; the extension does not delete them. Current workflows save their widget values by name and retain their current socket connections.
