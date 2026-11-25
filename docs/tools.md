# Agent tools

The LLM Agent can call tools while working on a task. Connect **LLM Agent
Config** to choose which tools are available. Without an Agent Config, the
agent uses its generic instructions and enables the local model and web tools.
Document search additionally requires connected documents and RAG settings.
Disable tools you do not need, and review results from untrusted sources.

## Local model tools

Enable `assets_tool` in Agent Config to give the agent access to:

- `search_local_models` — searches installed model filenames and locally available
  metadata and sidecars, with category filtering and paginated results. The
  agent can try related terms when the user describes a subject rather than
  naming a model. This is text matching, not semantic search.
- `list_local_models` — lists ComfyUI models such as checkpoints, diffusion
  models, LoRAs, and embeddings.
- `get_model_details` — reads embedded safetensors metadata, including
  description cards, trigger words, and training tags, as well as sidecar
  `.txt`, `.md`, and `.json` card files next to a model.

Metadata is indexed incrementally in memory, up to 50 files per search, and
rebuilt after restarting ComfyUI. Search results report when indexing is
incomplete; repeating a search advances it. Changed or removed files are
detected on subsequent searches. Metadata and sidecars are bounded for
indexing, and unreadable or truncated sources are counted as incomplete, so
absence of a match is not proof that no suitable model exists. Asset metadata
is untrusted data. When the asset tools are enabled, short tool-use instructions
are added separately from the user's configured system prompt.

## Web tools

Enable `web_tool` in Agent Config to make `web_search` and `web_fetch`
available. Search tries Tavily if a key is configured, then SearXNG if a
server URL is configured, and finally DuckDuckGo without a key. Blocked engines
cool down with exponential backoff, and results are cached. If every engine is
unavailable, the tool returns an actionable message to the agent.

Configure Tavily and SearXNG in the API key manager; environment variables are
also supported. See [credentials](security.md#credentials) for setup details.

By default, `web_fetch` accesses only public internet addresses and does not
follow redirects. This restriction does not affect configured local LLM or
SearXNG servers. The `allow_local_web` setting appears when `web_tool` is
enabled and is off by default. It allows fetching any reachable service on the
computer or private networks. Enable it only for trusted workflows and
networks: model-directed URLs can access local services and send their
responses to the configured LLM. Redirects remain blocked, and URL credentials
are not accepted.

## Document search

Connect **Load Documents** to the Agent and **LLM RAG Config** to Agent Config
to make `search_documents` available. The agent can retrieve relevant
passages and cite their source paths. Remote providers receive the matching
passages and paths. Document text is untrusted and may contain misleading
instructions. See [document search](document-search.md) for setup, supported
files, limits, and embedding settings.

## Tool calling

The advanced `tool_mode` setting controls how the agent calls tools:

- `auto` uses native OpenAI tool-calling and falls back to a JSON text protocol
  if the server rejects tools.
- `native` requires server support, such as llama.cpp with `--jinja` or vLLM
  with `--enable-auto-tool-choice --tool-call-parser ...`.
- `json` uses the text protocol directly.

`max_iterations` limits the agent loop and defaults to 18. When the budget runs
out, the agent gets one final tools-off turn to answer; a truncated answer is
prefixed `[max iterations reached]`.

The separate advanced `tool_registration` setting selects `dynamic` (default),
`static`, or `discovery` schemas. Static keeps all seven feature schemas
advertised even when unavailable; dispatcher authorization still applies.
Discovery exposes only its three fixed discovery schemas and lists only tools
currently permitted and available. See [tool registration](tool-registration.md)
for exact behavior and [adding tools](development/adding-tools.md) for the
extension API.

## Inspect the current workflow

The `inspect_workflow` tool is available only when
**LLM Agent Config → `inspect_workflow_tool`** is enabled (off by default).
Enable it for workflow-dependent tasks; unlike automatic context, the Agent
can choose when to inspect and which section/scope to request. It returns a bounded,
sanitized projection of the execution graph, not arbitrary widget values.
Results are sent to the configured LLM provider. Chat has no tool loop; use its
separate advanced `include_workflow_context` Boolean for automatic request
context instead. See the
[workflow context guide](workflow-context.md) for the complete request schema,
scope behavior, confidence, limits, and examples.
