# LLM RAG Config

Connect `rag_config` to **LLM Agent Config**. RAG is used for files connected to Generate; it does not itself load files.

## Inputs

| Input ID | Default / choices | Description |
| --- | --- | --- |
| `embedding_model` | Dynamic preset/local model selector | Local model used for passage and query embeddings. Presets can be downloaded from the control; select the custom/local option to provide a path. |
| `embedding_model_path` | Empty; shown for custom/local model | Folder on the ComfyUI server containing an existing Sentence Transformers embedding model. |
| `top_k` | 5; 1–20 | Maximum matching passages returned per search, not number of files. |
| `device` | `GPU` (or `CPU`) | Where local embedding computation runs; does not select the generation provider's device. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `rag_config` | `LLM_RAG_CONFIG` | Retrieval configuration for Agent Config. |

## Example

```text
LLM RAG Config.rag_config → LLM Agent Config.rag_config
```

Choose an embedding preset, connect this node to Agent Config's `rag_config`, then connect Load Files output to Generate's `files`. Ask Generate to search those documents for a specific answer.

## Limitations and common mistakes

Embedding runs locally, but retrieved passages and source IDs are sent to the generation provider. Model availability, download/storage, device memory, and file readability can prevent retrieval. Without valid RAG configuration the Agent uses direct-file mode; invalid retrieval configuration fails rather than silently falling back.
