# LLM Agent Config

Connect `agent_config` to **LLM Generate** to enable its tool-using Agent loop. Without this connection Generate answers directly and does not invoke tools.

## Inputs

| Input ID | Default / choices | Description |
| --- | --- | --- |
| `assets_tool` | true | Allow searching/listing installed ComfyUI assets and reading supported metadata. Model weights are not uploaded by this tool. |
| `inspect_workflow_tool` | false | Permit bounded, sanitized, read-only workflow inspection. Results go to the provider. |
| `web_tool` | true | Permit web search and page reading. Search queries and retrieved content leave the machine for their respective services/provider. |
| `allow_local_web` (`allow local network access`) | false | Allow web reader access to private/local network addresses. Relevant only when web tool is enabled; enable only for trusted workflows. |
| `tool_registration` | `dynamic` (advanced): `dynamic`, `static`, `discovery` | Controls how tool schemas are advertised, not whether disabled tools may execute. |
| `tool_mode` | `auto` (advanced): `auto`, `native`, `json` | Native tool calls or JSON-text protocol; `auto` can fall back when native tools are rejected. |
| `max_iterations` | 18; 1–64 (advanced) | Maximum Agent rounds; more rounds can increase time and provider cost. |
| `rag_config` | Optional `LLM_RAG_CONFIG` | Enables search of files connected to Generate; without it connected files are direct references. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `agent_config` | `LLM_AGENT_CONFIG` | Tool and Agent settings for Generate. |

## Example

```text
LLM Agent Config.agent_config → LLM Generate.agent_config
```

Ask `prompt` to search connected files for a specific fact. For document retrieval, also connect Load Files → Generate `files` and RAG Config → Agent Config `rag_config`.

## Limitations and common mistakes

Tool availability depends on enabled settings and connected resources. Web and workflow data may be sent externally; treat tool results and documents as untrusted. `static` schema advertising does not override execution authorization.
