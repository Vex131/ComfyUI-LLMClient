# Changelog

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