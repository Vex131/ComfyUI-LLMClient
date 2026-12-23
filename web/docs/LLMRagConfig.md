# LLM RAG Config

`context_tokens` limits returned passage text using the embedding tokenizer.
Lexical-only mode uses conservative UTF-8 byte units without loading a model.
This budget is separate from `context_bytes`, passage count and the generation
model's own context window.

Connect `rag_config` to **LLM Agent Config**. RAG is used for files connected to Generate; it does not itself load files.
Connect an optional `media_sources` descriptor from **LLM Media Sources**
when using partial multimodal retrieval. In Agent searches, `include_media=true`
opts `search_documents` into compatible visual evidence; text-only search remains
the default.

## Inputs

| Input ID | Default / choices | Description |
| --- | --- | --- |
| `embedding_model` | Dynamic preset/local model selector | Local model used for passage and query embeddings. Presets can be downloaded from the control; select the custom/local option to provide a path. |
| `embedding_model_path` | Empty; shown for custom/local model | Folder on the ComfyUI server containing an existing Sentence Transformers embedding model. |
| `top_k` | 5; 1–20 | Maximum matching passages, or shared selected text/media evidence items for mixed retrieval; not number of files. |
| `device` | `GPU` (or `CPU`) | Where local embedding computation runs; does not select the generation provider's device. |
| `retrieval` | `semantic`, `lexical`, `hybrid`, `hybrid_rerank` | Select independent lexical/semantic matching, reciprocal-rank fusion, or fusion followed by model scoring. |
| `reranking_model` | `bge-reranker-v2-m3`; reranking only | Registered installed reranker ID; never automatically downloaded. |
| `persistence` | `ephemeral`, `automatic`, `collection` | Ephemeral creates no durable retrieval database. The other modes explicitly retain extracted text and indexes. |
| `collection_name` | Empty; collection mode only | Name of the retained native collection; external API namespaces remain isolated. |
| `storage` | `default` | Persistent modes may select the default retrieval directory, an operator-approved location, or a custom server path below an approved root. |
| `location` | Empty; approved storage | Stable operator-approved storage ID, never a browser-local path. An unavailable configured location fails without fallback. |
| `path` | Empty; custom storage | Absolute server-side directory within an operator-approved root. |
| `chunk_size` | 800 characters | Target passage size, respecting structure and the embedding model's token limit. |
| `chunk_overlap` | 150 characters | Overlap must be smaller than target size. |
| `candidate_count` | 40; 1–200 | Candidate count per lexical/semantic stage before fusion and reranking. |
| `context_bytes` | 16,000 UTF-8 bytes | Text-only passage budget; mixed retrieval bounds serialized evidence and metadata together. Whole items are omitted, not paraphrased. |
| `context_tokens` | 4,096; 1–32,768 | Embedding-tokenizer budget, or conservative UTF-8 byte units in lexical-only mode; not the generation tokenizer. |
| `neighbor_count` | 0; 0–3 | Adjacent passages considered on each side within the same section and context budget. |
| `media_sources` | Optional `LLM_MEDIA_SOURCES` | Typed image/video/WAV source from LLM Media Sources; does not change the document-only `files` socket. |
| `visual_model` / `audio_model` | CLIP / CLAP IDs | Local adapter choices; live qualification is pending. |
| `media_limit` | 4; 1–16 | Maximum distinct media references in retrieval output, not inline payloads. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `rag_config` | `LLM_RAG_CONFIG` | Retrieval configuration for Agent Config. |

## Example

```text
LLM RAG Config.rag_config → LLM Agent Config.rag_config
```

Choose an embedding preset, connect this node to Agent Config's `rag_config`, then connect Load Files output to Generate's `files`. Ask Generate to search those documents for a specific answer.

For partial multimodal retrieval, connect **LLM Media Sources** to
`media_sources`. See the [multimodal retrieval guide](../../docs/multimodal-retrieval.md).

## Limitations and common mistakes

Embedding runs locally, but retrieved passages and source IDs are sent to the generation provider. Model availability, download/storage, device memory, and file readability can prevent retrieval. Without valid RAG configuration the Agent uses direct-file mode; invalid retrieval configuration fails rather than silently falling back.
Persistent storage selectors are operator constrained: `location` is an
approved server-side ID and `path` must remain below an approved custom root.
Unavailable paths fail closed. Media model profiles are local adapter
candidates, not live-qualified models. Visual evidence may be attached to a
subsequent Agent request only when `include_media=true` and provider visual
support is available; this remains unqualified. Audio is not attached. OCR,
automatic captions and temporal video understanding are not provided.

External embeddings do not need this node or a running RAG workflow. The
disabled-by-default external provider has separate operator enablement and
optional authentication; trusted anonymous access needs no extra LLMClient token.
See the [retrieval API guide](../../docs/retrieval-api.md).
Video frame coverage may exceed 16 frames; indexing uses bounded inference
batches. Supporting captions share the context budget but are omitted individually
without discarding a primary image that fits.
