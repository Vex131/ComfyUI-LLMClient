# Changelog

## Unreleased

- Added the current compact `LLMRagConfigV3`, displayed as **LLM RAG Config**,
  coordinating optional document, shared visual, and audio RAG modality nodes.
  At least one modality is required; retrieval/persistence options are
  conditional and shared budgets are advanced controls. The original
  `LLMRagConfig`, V2, separate image/video RAG nodes and `LLMMediaSources` are
  deprecated but retain their compatibility contracts, including legacy native
  verification. Saved editor
  and API graphs are not automatically rewritten. Audio generation transport
  remains unsupported by current adapters.
- Added opt-in video soundtrack preparation (`include_audio`, default off) for
  supported source components/files. Sources without available audio remain
  visual-only; image-only components cannot restore missing audio. Live modality
  model/provider qualification remains pending.
- Clarified optional retrieval/reranking versus separately requested evidence
  verification, without changing saved retrieval modes or node controls.
- Unified mixed-file-folder discovery and attachment routing: documents and
  images can be direct without RAG, while unconfigured folder video/audio are
  metadata-only inventory. Explicit retrieval failures do not fall back.
- Corrected generic verification instructions for information needs versus
  propositions; added sanitized validation diagnostics and one bounded recovery
  for completed schema-invalid output. Recovery preserves deadlines, admission,
  cancellation and strict grounding. Verification profiles can use the existing
  native/local JSON enforcement policy. Live provider quality remains PARTIAL
  until a fresh authorized qualification.

- Shared embedding and reranking services, explicit local model profiles and a
  disabled-by-default `/llmclient/v1` retrieval provider with optional bearer
  authentication or explicitly configured trusted anonymous/proxy access.
- Added local Qwen3 reranking precision, instruction, batching and resource
  controls; registration and offline fixtures do not qualify live inference.
- Unified retrieval settings and execution-profile resolution across native and
  HTTP paths, with automatic settings discovery and per-instance binding.
  Optional text evidence verification uses explicit operator profiles. Strict
  evidence policy requires meaningful exact quotes for supporting/contradictory
  labels. Search verifies ranked primary passages before applying delivery
  budgets and adding unverified context neighbors; no result guarantees truth or
  live qualification.
- External embeddings work independently of workflows and collections; anonymous
  callers share one fixed namespace and cannot perform administrative operations.
- Sampled-video indexing splits frames into compatible inference batches.
  Multimodal selection admits supporting captions individually after primary
  evidence; media-only intent skips unrelated text retrieval.
- Opt-in SQLite document collections, resumable batch indexing, compatible
  incremental reuse, owner/build-scoped lexical search, hybrid rank fusion,
  revision-bound evidence and bounded expansion. Mixed native text/media search
  shares selection and serialized-context budgets.
- RAG Config retains its existing sockets and initial widget order, with
  additional retrieval, persistence, segmentation, context and independent
  retrieval-stage candidate budget settings.
- Added typed LLM Media Sources wiring and partial local media retrieval,
  approved storage selectors, shared operator retrieval settings and
  administrative provider operations. Media/model live qualification remains
  pending; OCR, automatic captions and temporal video understanding are not
  implemented. Agent visual evidence attachment is an explicit
  `search_documents` opt-in and remains partial/unqualified.
- Ephemeral remains the native privacy default. Direct attachments and session
  ownership are unchanged. Model/backend live qualification and release gates
  are recorded separately; model registration does not certify inference quality.

## 1.0.1

Security maintenance release.

- Raised the pypdf requirement to `>=7.2,<8`. Versions below 7.2.0 could
  exhaust memory when loading CMap entries from a crafted PDF; the upstream
  fix rejects oversized entries before splitting the input. Document
  ingestion is otherwise unchanged.
- Upgrading the node does not upgrade an already-installed pypdf. If your
  ComfyUI Python environment has pypdf below 7.2, run
  `python -m pip install -U "pypdf>=7.2,<8"` with that environment's Python.

## 1.0.0

First stable release. Summarizes changes since the 0.1.0 registry release
(2026-10-08), which shipped the initial chat-oriented node pack. The node
set and workflow format are now the public compatibility contract.

### Nodes and workflows

- Unified chat and agent generation into a single Generate node; Agent
  Config attaches an authorized tool loop to it.
- Added Video Config, Debug Config, Text Preview, and Free Comfy Models
  nodes; safe provider lifecycle through Unload.
- Typed Pattern Extract with unbounded output fields, sockets arranged in
  declaration order, and native node help.
- Structured JSON output with schema validation and bounded repair
  requests; multi-image batches.

### Media inputs

- Video analysis through bounded sampled frames: v2 sampling pipeline,
  grouped decoding, host-aware resources, and megapixel-area caps for
  sampled frames and explicit images.
- Explicit image preparation settings, image metadata defaults, and reuse
  of unchanged connected video from memory.
- Unified direct file inputs and document retrieval (RAG) with embedding
  device selection.

### Sessions and context

- Persistent sessions with continuity promotion, automatic session
  continuity, and attachment reuse across sessions.
- Provider-native token counting with preflight capacity validation, live
  context usage, measurement-first accounting with overflow recovery, and
  optional compaction of older history.

### Agents and tools

- Agent tool loop with searchable local asset discovery and opt-in web
  access (multi-provider web search and web fetch).
- Tool list modes (static, dynamic, discovery), reasoning effort controls,
  and configurable request timeouts.

### Providers and sampling

- API key management through a credential vault; provider discovery for
  llama.cpp, vLLM, Strata, and OpenAI-compatible endpoints.
- Sampling penalty controls with explicit provider-default state;
  calibrated visual token accounting, with uncalibrated estimates advisory.

### UI and observability

- Bundled frontend entry with stabilized node layouts and auto-growing
  prompt editors.
- Execution monitoring with real execution stages, measured context
  reporting, and interval-gated live stats (independent prompt/decode
  metrics and media statistics).

### Compatibility

- Older Chat/Agent workflows require manual migration to Generate; old
  session files are not automatically imported. The migration guide
  (`docs/migrations/migration-guide.md`) and converter script
  (`tools/migrate_workflow.py`) cover the 0.1.0 path.
- Legacy aliases and obsolete schema inputs are retired.
