# LLM RAG Config

`LLMRagConfigV2` is a deprecated compatibility coordinator, displayed as
**LLM RAG Config**. Connect its output to the single `rag_config` input on
**LLM Agent Config**.

## Inputs

Connect at least one typed modality input:

- `document_rag` from **LLM Document RAG Config**
- `image_rag` from **LLM Image RAG Config**
- `video_rag` from **LLM Video RAG Config**
- `audio_rag` from **LLM Audio RAG Config**

The node exposes `top_k`, retrieval strategy, and persistence. Shared candidate,
context, and media budgets are in collapsed advanced controls. Reranking controls
are conditional on `hybrid_rerank`; persistence-specific controls are conditional
on the selected persistence mode. A run with no connected modality is rejected.

| Control | Purpose |
| --- | --- |
| `top_k` | Overall selected evidence count. |
| `retrieval` | Semantic, lexical, hybrid, or conditional hybrid reranking. |
| `persistence` | Ephemeral by default; explicit retained indexes use existing storage policy. |
| Advanced controls | Shared candidate, context and media budgets; not modality model settings. |

## Outputs

`rag_config` connects to Agent Config; it contains settings, not source content.

## Example

```text
Document RAG Config -> LLM RAG Config -> Agent Config -> Generate
Load Files -------------------------------------------> files
```

Connect **Load Files** to Generate's `files` input to provide sources. A
configured modality uses retrieval; documents and images without their matching
RAG config remain direct inputs. Direct document handling preserves complete
existing text/PDF pages; direct images use the native Image Config encoder and
its capability, count, size, and context gates. Video/audio in a Load Files
folder are metadata-only inventory unless configured for retrieval; no duration
is promised. Retrieval errors stop the run rather than silently switching to
direct handling. Direct video uses the existing sampled-frame path. Audio
generation transport is unsupported; explicit audio requires supported Audio
RAG.

## Limitations

Media retrieval needs an already installed compatible model and supported
runtime. Sampled video frames do not establish comprehensive temporal or audio
understanding. Normal retrieval neither exposes nor calls a generative verifier;
the external verification API is independent.

## Common mistakes

Do not connect content to a configuration node or enable a modality merely to
list files. Unconfigured folder video/audio remains inventory-only. Explicitly
requested retrieval failures stop execution and never become direct fallback.

## Existing workflows

`LLMRagConfig` is the deprecated original node and remains registered with its
historical schema and execution behavior, including explicit native verification,
legacy embedding settings, and the `media_sources` socket. `LLMMediaSources` is
also deprecated, but its ID, type, paths, and annotation fields remain available.
There is no automatic graph rewrite. Existing editor and API graphs therefore
remain loadable without losing legacy strict verification behavior. Use V2 and
typed modality configs in existing workflows. For new workflows use
`LLMRagConfigV3` with Visual RAG Config; do not use Media Sources.

See the [Files and RAG guide](../../docs/files-and-rag.md) and
[node reference](../../docs/nodes.md#llm-rag-config-current-and-legacy).
