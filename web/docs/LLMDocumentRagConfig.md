# LLM Document RAG Config

Optional document-specific settings for current `LLMRagConfigV3`, displayed as
**LLM RAG Config**. Connect `document_rag` to its matching input;
connect that coordinator through **LLM Agent Config** to Generate. This node
does not load files. The existing LLM RAG Config settings remain supported.

## Inputs

| Input ID | Default / choices | Description |
| --- | --- | --- |
| `embedding_model` | Dynamic local model selector | Select a registered preset or custom local embedding model. Model files must already be available; retrieval does not install or download one. |
| `embedding_model_path` | Empty; custom/local option | Existing server-local Sentence Transformers model directory, used when the custom/local embedding choice is selected. |
| `device` | `GPU` (`GPU` / `CPU`) | Device for document/query embedding, subject to operator policy. |
| `embedding_config` | `model-default` | Choose `custom` to name a trusted `execution_profile`; the profile is operator-configured. |
| `chunk_size` | 800; 64–16,000 | Target extracted-character passage size; actual model-token bounds also apply. |
| `chunk_overlap` | 150; 0–2,000 | Overlap between passages; must be less than chunk size. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `document_rag` | `LLM_DOCUMENT_RAG_CONFIG` | Settings for the document modality input on LLM RAG Config. |

## Example

```text
LLM Document RAG Config.document_rag → LLM RAG Config.document_rag
LLM RAG Config.rag_config → LLM Agent Config.rag_config
Load Files.files → LLM Generate.files
```

The original `LLMRagConfig` remains deprecated and preserves its historical
schema and execution; saved graphs are not automatically rewritten. See
[`LLM RAG Config`](LLMRagConfig.md) and [Files and RAG](../../docs/files-and-rag.md).

## Limitations and common mistakes

Models must be installed; conversion does not fetch weights. This node does not
replace Load Files or the LLM RAG Config coordinator. Live model quality and
hardware/provider qualification are separate and pending.
