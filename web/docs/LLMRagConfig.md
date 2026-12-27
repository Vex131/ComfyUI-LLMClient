# LLM RAG Config

`context_tokens` limits returned passage text using the embedding tokenizer.
Lexical-only mode uses conservative UTF-8 byte units without loading a model.
This budget is separate from `context_bytes`, passage count and the generation
model's own context window.

This help page describes deprecated `LLMRagConfig`, retained for compatibility
with saved workflows. New workflows use [`LLMRagConfigV3`](LLMRagConfigV3.md),
displayed as **LLM RAG Config**, with typed modality config nodes. The original
node's schema and execution are unchanged, including explicit native
verification, legacy embedding fields, and `media_sources`. **LLM Media Sources**
is also deprecated. No graph rewrite occurs automatically.

## Inputs

| Input ID | Default / choices | Description |
| --- | --- | --- |
| `embedding_model` | Dynamic preset/local model selector | Local model used for passage and query embeddings. Presets can be downloaded from the control; select the custom/local option to provide a path. |
| `embedding_model_path` | Empty; shown for custom/local model | Folder on the ComfyUI server containing an existing Sentence Transformers embedding model. |
| `top_k` | 5; 1–20 | Maximum matching passages, or shared selected text/media evidence items for mixed retrieval; not number of files. |
| `device` | `GPU` (or `CPU`) | Where local embedding computation runs; does not select the generation provider's device. |
| `embedding_config` | `model-default` | Optional execution settings for the embedding service; choose `custom` to name a trusted `execution_profile`. |
| `retrieval` | `semantic`, `lexical`, `hybrid`, `hybrid_rerank` | Select independent lexical/semantic matching, reciprocal-rank fusion, or fusion followed by model scoring. |
| `reranking_model` | `bge-reranker-v2-m3`; reranking only | Registered installed reranker ID; never automatically downloaded. |
| `reranking_precision` | `model-default`; hybrid reranking only | Qwen precision: model-default, bf16, fp32 or fp16. Operator policy takes precedence; explicit bf16/fp16 require supported CUDA hardware. Other rerankers reject explicit precision. |
| `reranking_instruction` | Empty; hybrid reranking only | Optional Qwen retrieval instruction, bounded to 4,096 UTF-8 bytes and 512 tokens. Empty uses the existing default; unsupported backends reject a supplied instruction. Scores measure relevance, not factual truth. |
| `reranking_device` | `inherit`; hybrid reranking only | Inherit the embedding device or select CPU, GPU, or provider default, subject to operator policy. `reranking_execution_profile` optionally names a trusted operator profile. |
| `embedding_config.execution_profile` | Empty | Optional trusted operator execution profile for embedding; physical GPU selectors are never accepted from workflow/API callers. |
| `verification` | `disabled` | Optional text evidence verification. `profile` selects a trusted named verifier; `native` selects a separate provider/model and matching operator-isolated resource profile. No implicit Generate-model reuse. |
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
| `exact_phrase` | false | Optional requirement that the complete query phrase occur in returned text passages. |
| `cosine_filter` / `relevance_threshold` | Disabled / 0.0 | Optional minimum semantic cosine similarity from -1 to 1; not available for lexical-only retrieval and not a truth score. |
| `profile` | Empty; verification `profile` mode | Name of the trusted operator verification profile. It does not inherit Generate's provider. |
| `resource_profile` | Empty; verification `native` mode | Operator-isolated resource profile that authorizes the selected verification provider/model. |
| `verification_model` | Required in `native` mode | Separate explicitly connected LLM Provider for text verification. |
| `verification_model_config` | Required in `native` mode | Separate LLM Model Config for verification generation limits/sampling; not Generate's config. |
| `evidence_selection` | `broad` | `broad`, `support_or_contradict`, `support_only`, or `classify_only`. A successful filter may return no candidates. |
| `verification_instruction` | Empty; 4,096 UTF-8 bytes maximum | Optional information-need instruction, not a universal entailment test. |
| `verification_candidates` | 16; 1–32 | Maximum retrieved text candidates sent to one verifier request. |
| `media_sources` | Optional `LLM_MEDIA_SOURCES` | Typed image/video/WAV source from LLM Media Sources; does not change the document-only `files` socket. |
| `visual_model` | `openai/clip-vit-base-patch32` | Installed registered image/text adapter for images and sampled frames; not a temporal video encoder; live qualification is pending. |
| `audio_model` | `laion/clap-htsat-unfused` | Installed registered audio/text adapter; distinct from speech transcription; live qualification is pending. |
| `document_rag` | Optional `LLM_DOCUMENT_RAG_CONFIG` | Modality node for document model/device/chunk settings and optional trusted execution profile. |
| `image_rag` | Optional `LLM_IMAGE_RAG_CONFIG` | Modality node selecting the installed image/text profile. |
| `video_rag` | Optional `LLM_VIDEO_RAG_CONFIG` | Modality node selecting the image/text profile for sampled frames, not a temporal encoder. |
| `audio_rag` | Optional `LLM_AUDIO_RAG_CONFIG` | Modality node selecting the installed audio/text profile; similarity is not transcription. |
| `media_limit` | 4; 1–16 | Maximum distinct media references in retrieval output, not inline payloads. |
| `lexical_candidates` | 0; 0–200 | Optional lexical-stage budget; `0` inherits `candidate_count`. Positive values cannot exceed `candidate_count` or the operator ceiling. |
| `semantic_candidates` | 0; 0–200 | Optional semantic-stage budget; `0` inherits `candidate_count`. Positive values cannot exceed `candidate_count` or the operator ceiling. |
| `rerank_candidates` | 0; 0–200 | Optional reranking-stage budget; `0` inherits `candidate_count`. Positive values cannot exceed `candidate_count` or the operator ceiling. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `rag_config` | `LLM_RAG_CONFIG` | Retrieval configuration for Agent Config. |

## Example

```text
LLM RAG Config.rag_config → LLM Agent Config.rag_config
```

Choose an embedding preset, connect this node to Agent Config's `rag_config`, then connect Load Files output to Generate's `files`. Ask Generate to search those documents for a specific answer.

For new workflows, connect typed modality configs to V3; do not use Media
Sources. See the [current RAG Config help](LLMRagConfigV3.md).

## Limitations and common mistakes

For document search, connect **Load Files → Generate.files** and
**RAG Config → Agent Config.rag_config → Generate.agent_config**.
An unconnected RAG node is not executed. Legacy workflows containing only
embedding model, top-k and device retain those choices on reload; the download
button is UI-only, not a saved retrieval option.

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

Verification only classifies bounded text candidates; it does not assess image,
audio, or video evidence and is not a factual-truth guarantee. Failed and
malformed model responses are unqualified, not negative evidence, and stop
selection. Native use requires a trusted `operator_isolated` resource profile
with bounded `max_context`. The external verification route additionally
requires `external_enabled: true` on a named profile. Offline fixtures do not
qualify a provider/model's live classification quality.
Hybrid and hybrid-rerank searches work with `verification=disabled`, without a
generation verifier. An unverified source passage is not verified evidence.
Verification instructions can specify term/entity information needs or strict
claims; a shared name alone does not establish an event. One completed
schema-invalid response may be retried under the same deadline; uncertain
execution and grounding failures are not retried. Operator profiles, not extra
node controls, select supported native JSON enforcement. See the
[API contract](../../docs/retrieval-api.md#structured-output-diagnostics-and-recovery).
Stage-specific candidate controls are appended after the existing inputs to keep
saved widget positions stable; they can only narrow the shared `candidate_count`.
Video frame coverage may exceed 16 frames; indexing uses bounded inference
batches. Supporting captions share the context budget but are omitted individually
without discarding a primary image that fits.
