# Agent tools

The LLM Agent can call tools while working on a task. Connect **LLM Agent
Config** to choose which tools are available. Without an Agent Config, the
agent uses its generic instructions and enables the local model and web tools.
Document search additionally requires connected documents and RAG settings.
Disable tools you do not need, and review results from untrusted sources.

## Local model tools

Enable `assets_tool` in Agent Config to give the agent access to:

- `list_local_models` — lists ComfyUI models such as checkpoints, diffusion
  models, LoRAs, and embeddings.
- `get_model_details` — reads embedded safetensors metadata, including
  description cards, trigger words, and training tags, as well as sidecar
  `.txt`, `.md`, and `.json` card files next to a model.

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
