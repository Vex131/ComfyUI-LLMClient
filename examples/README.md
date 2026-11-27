# Generate examples

All examples use `LLMGenerate`. Select your own provider URL and model before
executing. API examples contain a `prompt` object for `/prompt`; node-editor
examples contain `nodes` and `links`. They do not include credentials.

| Recipe | Example |
| --- | --- |
| Basic text, Provider → Generate → Text Preview | [API](generate-basic-api.json) |
| JSON without tools | [API](generate-json-api.json) |
| Schema-validated scene prompts and typed extraction | [API](generate-schema-api.json) |
| Ordered multiple-image analysis and structured output | [API](multiple-images-structured-api.json) |
| Agent execution with workflow inspection | [API](workflow-context-api.json) |
| RAG-enabled agent execution | [Node editor](llm-agent-rag-starter.json) |
| Chained Generate nodes | [API](generate-chain-api.json) |
| Shared connected system prompt | [API](generate-shared-system-api.json) |
| All configuration nodes | [API](generate-all-configs-api.json) |
| Direct files without Agent Config | [Node editor](llm-chat-files-starter.json) |
| Direct files with Agent Config | [Node editor](llm-agent-files-starter.json) |
| Pattern extraction into downstream prompts | [Node editor](prompt-connections.json) |

Some existing example filenames retain `chat` or `agent` to avoid breaking
documentation links; their execution nodes are now Generate, not retired nodes.
The shared-system API example uses the installed stock `StringConcatenate` node
as a STRING source. In the editor, Generate's prompt widgets can be used directly,
or connected to any compatible STRING output without an override input.

The image example requires two uploaded images and a vision-capable model. RAG
requires a local embedding model; it does not automatically download one.
Workflow-inspection examples with diffusion nodes are partial workflows: choose
your own models and connections. Inspecting a graph does not load its weights.
