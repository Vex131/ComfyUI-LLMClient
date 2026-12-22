# LLM Provider

Choose an OpenAI-compatible server and model. Connect **model** to **LLM Generate** or **LLM Unload**.

## Inputs

| Input ID | Default | Description |
| --- | --- | --- |
| `base_url` | `http://127.0.0.1:8080/v1` | API root; `/v1` is appended when missing. |
| `model` | First discovered model (or connection prompt) | Model selected for requests. Use **Test Connection** in the node controls to refresh the model list. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `model` | `LLM_PROVIDER` | Provider URL and selected model. |

## Example

```text
LLM Provider.model → LLM Generate.model
```

For a local server on port 8080, keep the default URL, test the connection, then select the model and wire this output to Generate.

## Limitations and common mistakes

Optional API keys are managed separately with **Manage API Keys** and matched to the URL at runtime; do not put credentials into workflows. A reachable server and valid model are required. Model parameter, vision, tool, and administrative support depend on the server.
