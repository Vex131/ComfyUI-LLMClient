# Agent tools

Tools are available only when **LLM Agent Config** is connected to **Generate**.
Without that connection Generate runs directly with no tool loop or agent
guidance. Agent Config defaults enable local-asset and web tools; workflow
inspection and local-network fetching remain off, and document search is
unavailable without retrieval configuration. A configured system prompt describes
the job, not permissions: permissions are enforced by the execution-local
dispatcher. Tool results and documents are untrusted; review the final answer.

## Tools and controls

| Tool | Config/control | Behavior |
|---|---|---|
| `search_local_models` | `assets_tool` (true) | Text-search installed model filenames and local metadata/sidecars; category filter and pagination. Not semantic search. Tag-table-only hits are strength-filtered and reported with training counts. |
| `list_local_models` | `assets_tool` (true) | List installed ComfyUI model assets. |
| `get_model_details` | `assets_tool` (true) | Read safetensors metadata and adjacent `.txt`, `.md`, `.json` cards. |
| `web_search` | `web_tool` (true) | Search Tavily when keyed, then configured SearXNG, then DuckDuckGo. |
| `web_fetch` | `web_tool` (true) | Fetch web pages; public addresses only by default, redirects and URL credentials rejected. |
| `search_documents` | Connected files plus valid `rag_config` | Retrieve relevant passages and source identifiers; `include_media=true` opts into compatible visual evidence when a media source is connected. |
| `inspect_workflow` | `inspect_workflow_tool` (false) | On-demand bounded, sanitized, read-only workflow inspection. |

Asset metadata indexing is built on first use: a search waits (up to 120
seconds) until its scope is fully indexed, so the first result set is already
complete, and indexes are rebuilt after ComfyUI restart. Pathologically large
libraries that exceed the wait finish incrementally across repeated searches
and report `index_complete: false`. Embedded
training tag-frequency tables (`ss_tag_frequency`, the copy inside
`ss_datasets`) are auto-tagger statistics about the training corpus, not
author claims about the model: they are not double-counted, a match evidenced
only by them must clear a minimum-count floor (2 occurrences, or 2% of
training images when known) and reports `match_detail` with tag counts, and
rare single-image tag artifacts are dropped. Web results are cached and
unavailable engines cool down. `allow_local_web` is false by default;
enabling it permits model-directed fetches to reachable private/local
services, so use only with trusted workflows and networks. See
[Security](security.md).

Files without RAG are sent as full direct references but do not expose
`search_documents`. Invalid connected retrieval settings fail explicitly.
RAG Config selects lexical, semantic, hybrid reciprocal-rank fusion, or hybrid
with a local reranker. Advanced retrieval returns structured source passages,
extracted-text locations, index identity, expansion flags and coverage diagnostics.
Neighbor expansion selects original text under the configured passage and byte
budgets; it is not a summary or proof of complete source coverage. Candidate
scores from different engines are not on a shared scale. A missing index,
model, or explicitly requested retrieval capability fails rather than sending
the entire collection or substituting another strategy. Explicit persistence
can reuse compatible retained indexes; ephemeral creates no retrieval database
on disk. Tool authorization still depends on the current execution's available
index, never document instructions or earlier successful calls.
Inspection and automatic workflow context are separate opt-ins; automatic
context is attached through Context Management, while inspection is an Agent tool.
See [Files and RAG](files-and-rag.md) and the workflow-context section of
[Security](security.md).

### Partial media retrieval

Connect the typed **LLM Media Sources** output to RAG Config's optional
`media_sources` input. This exposes authorized media evidence alongside text
search; it does not grant a new Agent tool permission. `search_documents` uses
text-only retrieval by default. With `include_media=true`, compatible still-image
or sampled-video evidence may be resolved and attached to a subsequent Agent
generation request if its provider supports visual input. The resolver checks
collection, asset and source revision; media bytes are not returned in the tool
result. Audio is not attached: use indexed transcript text where available.
Current image/text and audio/text adapters plus sampled-frame search remain
**PARTIAL and unqualified**. Temporal video understanding and automatic
OCR/caption generation are not implemented.
See [multimodal retrieval](multimodal-retrieval.md) for route contracts.

## Schema registration and invocation

`tool_registration` (advanced, default `dynamic`) determines advertised
schemas. `dynamic` advertises enabled and available regular tools only.
`static` advertises regular feature schemas even when disabled, but omits
`search_documents` when retrieval is unavailable. `discovery` advertises only
`list_available_tools`, `get_tool_details`, and `execute_tool`; those expose
only currently authorized, available regular tools.

`tool_mode` independently chooses invocation: `native` requires provider
tool-calling support; `json` uses a textual JSON protocol; `auto` tries native
and can fall back to JSON when the server rejects native tools. Public model
calls must be on the current execution's advertised surface regardless of
mode. A schema in static mode is not authorization. Past schemas or successful
historical calls do not enlarge current permissions. Discovery's
`execute_tool` uses an internal regular-tool dispatch path and cannot recurse
into discovery tools; it does not provide a bypass around authorization,
availability, argument validation, resource limits, or interruption checks.

`list_available_tools` has optional query/group/page/page_size and schema
inclusion/budget controls (page defaults to 1, page size 20/max 50, schema
budget 8000/max 12000 characters). `get_tool_details` returns only available
tool guidance and schema. `execute_tool` invokes a named available tool with
validated arguments. Public failures are bounded categories such as
`not_exposed`, `disabled`, `unavailable`, `invalid_arguments`,
`execution_failure`, and `resource_limit`.

Registration tradeoffs: dynamic minimizes schema tokens but availability
changes may invalidate a provider prefix; static spends tokens on disabled
schemas but stabilizes most regular schemas; discovery begins with three small
schemas at the cost of extra model calls. No mode guarantees provider KV-cache
reuse. Static/discovery authorization policy may be represented as user-role
text and is sent to the provider; only its local metadata marker is stripped
from provider-bound messages. Compaction checkpoints restore current policy.
See
[tool catalog and registration](development/architecture.md#extending-the-tool-catalog).

## Agent workflow and examples

`max_iterations` defaults to 18. If exhausted, the engine requests one final
tools-off answer; a truncated final answer is marked `[max iterations reached]`.
Generate's `session` output is a versioned canonical session envelope, populated
even with memory off. `entry.messages` preserves retained user/assistant turns and
completed tool exchanges and attached file text, not request-only
system/workflow-context/repair messages.
Connect it to another Generate's `session` input to continue the conversation;
an empty system prompt inherits the active instruction, while a nonempty prompt
replaces it. Each node's current mode, configuration and tool authorization remain
independent. Automatic cache continuity is best-effort, not an authorization
grant or a guarantee of reuse. Do not feed the envelope back as prompt text.
The previous JSON-array output consumers
must migrate to `entry.messages`. See [session format and conflicts](context-and-memory.md#snapshots-conflicts-and-output-format).

Example prompts:

- “Search my local models for watercolor LoRAs. Report filenames and any
  trigger words found; distinguish missing metadata from no matching model.”
- “Search the connected documents for the warranty period. Cite the source
  path and page, and say if the evidence is incomplete.”
- “Find the official documentation for this API and summarize the relevant
  steps with source links.”
- “Inspect the related workflow branch and write a prompt that fits its
  connected model. Report uncertainty; do not invent model metadata.”

For JSON output, select `json`. If `json_schema` is nonempty, the result is
validated against that supported schema; if empty, the result is strictly parsed
as JSON without schema validation. Connect
the final JSON to **LLM Typed Pattern
Extract** when genuine typed sockets are needed. See
[Structured output](structured-output.md) and
[Typed Pattern Extract](typed-extraction.md).
The [Agent direct-files](../examples/advanced/llm-agent-files-starter.json) and
[Agent RAG](../examples/advanced/llm-agent-rag-starter.json) workflows illustrate the
two file modes.

For an executed tool-use demonstration, see the
[agent walkthrough](../examples/README.md#product-walkthroughs).
The [read-only agent template](../example_workflows/08-agent-inspection.json)
enables local-asset search/metadata tools and sanitized workflow inspection,
with web access off. Its editable example request asks for an installed-model
recommendation grounded in tool results, not a guessed inventory or an image render.

## Workflow context and inspection

Workflow assistance is read-only and opt-in; it does not run generation nodes
or alter widgets/workflows. Inspection is an on-demand Agent tool controlled by
`inspect_workflow_tool` on **LLM Agent Config**. Automatic context is controlled
by `include_workflow_context` on **LLM Context Management** and is a request-time
compact snapshot. They are independent:

| `inspect_workflow_tool` | `include_workflow_context` | Effect |
|---|---|---|
| false | false | Neither feature; generic defaults. |
| true | false | Agent may call `inspect_workflow`; initial request omits graph facts. |
| false | true | Attach bounded current facts to the request; no inspection tool. |
| true | true | Both; the tool can inspect further. |

Both options default false. Direct Generate has no tool loop. Tool-only mode
keeps the initial request independent of graph contents. The current workflow
controls are `inspect_workflow_tool` on Agent Config and
`include_workflow_context` on Context Management; legacy API aliases are not
current controls and are not documented as supported.

### Inspection request and response

The request object has optional fields:

```json
{"section":"generation","scope":"related","include_profiles":true}
```

| Field | Values/default |
|---|---|
| `section` | `summary` (default), `models`, `prompting`, `conditioning`, `generation`, `loras`, `topology`, `node` |
| `scope` | `related` (default), `upstream`, `downstream`, `workflow` |
| `node_id` | Optional, only meaningful for `node`; safe ASCII string up to 80 characters; defaults to current Agent. |
| `include_profiles` | `true` |

Unknown fields or invalid values return `invalid_request`. `related` focuses
on the connected prompt/generation branch; upstream/downstream follow links
from Agent; `workflow` covers the sanitized whole graph and can expose
unrelated branches. Prefer `related`; choose a wider scope only when needed.
Node IDs are execution-specific; use IDs from fresh results.

Sections focus on summary, model identities, prompting, conditioning,
generation settings, LoRAs, topology, or one node. A typical response shape:

```json
{
  "schema_version": 1,
  "status": "resolved",
  "truncated": false,
  "node_count": 7,
  "sampler_count": 1,
  "samplers": [{"node_id": "4", "source": "execution", "branch_status": "active", "will_execute": null}],
  "target_models": [{"filename": "checkpoint.safetensors", "source": "execution", "branch_status": "active", "will_execute": null}],
  "warnings": []
}
```

Actual fields depend on section and available facts. Data-bearing responses
include schema version, status, and `truncated`; errors such as `unavailable`
or `invalid_request` may contain only version/status and warnings. Status can
be `resolved`, `partial`, `ambiguous`, `unresolved`, `unavailable`, or
`invalid_request`. Execution records are authoritative and marked
`source: "execution"`, `branch_status: "active"`, `will_execute: null`;
active means executable graph membership/relationship, not proof it ran.
Configured records use `source: "configured"` and may report `bypassed`,
`muted`, or `unknown`; `will_execute: false` requires explicit inactivity.
Treat partial/truncated data as incomplete. `node_count` counts selected
executable nodes; `sampler_count`/`samplers` count downstream executable
prompt consumers, separate from configured sampler counts. Counts precede
list limits.

### Snapshot, bounds, and privacy

Execution-time hidden prompt/IDs/dynamic prompt are authoritative for queued
membership. When present, sanitized frontend workflow metadata supplements
configured graph facts, including inactive nodes/modes; it does not override
execution values. Unknown/custom schemas can remain unresolved; serialized
subgraph internals, custom node mappings, and ambiguous model merges are not
fully interpreted. This is a bounded projection, not a general graph engine.

Caps: 300 nodes, 800 edges, traversal depth 20, 40 returned items per detailed
result, 32 inspection calls and 32 distinct metadata reads per execution.
Tool responses cap at 18,000 characters; automatic context at 5,000.
Automatic context compacts up to eight targets, eight LoRAs and four profile
records; omissions set `truncated`. Node IDs, class names, and filenames are
validated/bounded. The projection excludes arbitrary prompts, raw widget
values, credentials, node titles, layout notes, extras, provider data, asset
descriptions, trigger words, training tags, and sidecar text. It may expose
sanitized model/LoRA identities, approved settings/topology, and advisory
family hints derived from recognized metadata. Filenames and hints are
untrusted.

Enabled inspection results and automatic context are sent to the configured
LLM provider. Explicit `workflow` scope lets the model request sanitized facts
from unrelated branches without further confirmation. Do not enable these
features if those facts should not be disclosed to the provider.

### Prompting profiles and cache behavior

Bundled offline profiles are advisory, family/version-specific guidance, not
verified architecture or universal prompting rules. Current families include
Stable Diffusion 1.5, SDXL, Pony Diffusion V6 XL, Illustrious XL, NoobAI XL,
FLUX.1/2, MOSS-Image, Qwen-Image, Z-Image, Wan2.1/2.2, HunyuanVideo,
LTX-Video/LTX-2, and MiniMax H3. Source URLs/revisions live in
[`resources/workflow_profiles/manifest.json`](../resources/workflow_profiles/manifest.json),
including the [MOSS-Image guide](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md),
[Qwen-Image card](https://huggingface.co/Qwen/Qwen-Image),
[Wan2.1 repository](https://github.com/Wan-Video/Wan2.1), and
[LTX-Video card](https://huggingface.co/Lightricks/LTX-Video).
Unknown or ambiguous families remain unresolved; filename and architecture
matches are hints, not proof.

Automatic context changes the outbound system prefix and may affect provider
prefix/KV reuse. On the tested ComfyUI host graph data is unavailable during
node fingerprinting. Generate now conservatively re-executes with all settings,
including fixed seeds, because session consumers of a disconnected root cannot
be identified reliably there. Other ComfyUI nodes retain their normal caching.
Transient automatic context is not saved in history. Inspection exchanges
are saved when memory is enabled and can be sent on later turns; disabling
inspection prevents new calls but does not erase old results. Use a fresh
session when old facts must not be sent. Usage anchors require a compatible
outbound representation; a reusable compaction checkpoint alone does not
establish measurement compatibility. See [Context and memory](context-and-memory.md)
for session-history and checkpoint behavior.

### Workflow troubleshooting

- `unavailable`: execute Generate in the intended workflow; snapshot or
  current node ID may be missing.
- Node ID not found: request a fresh summary/topology and use a returned ID.
- Inspection tool absent: connect Agent Config and enable
  `inspect_workflow_tool`.
- Unresolved model/branch: verify connections; selector/schema support,
  ambiguity, or truncation may prevent resolution.
- Partial/truncated result: narrow section/scope or request one node; absence
  is not evidence that a fact does not exist.
- Repeated execution: expected on the tested host when workflow features are
  opted in.
- Context-size rejection: 5,000 characters is not a token guarantee; shorten
  prompt/history, use context management, or disable automatic context.
- [`workflow-context-api.json`](../examples/api/workflow-context-api.json) is a
  headless `/prompt` payload, not a GUI workflow; replace its placeholders.

## Troubleshooting

- Tool absent: check Agent Config switches, connected files/RAG, and
  registration mode. In discovery mode ask the Agent to list available tools.
- Tool returns disabled/unavailable: current permissions or resources differ
  from the schema/history; advertising does not enable execution.
- Native calls rejected: use `auto` or `json`; `native` requires server
  support. For llama.cpp, server configuration commonly needs `--jinja`; for
  vLLM, automatic tool choice and a parser must be enabled.
- No asset match: indexing may be incomplete, or matching is literal rather
  than semantic. A term seen in very few training images may also be dropped
  as tag-table noise. Repeat a search or inspect indexing status.
- Local fetch denied: local/private destinations require explicit
  `allow_local_web`; do not enable it for untrusted workflows.
