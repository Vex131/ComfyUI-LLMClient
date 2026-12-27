# LLM RAG Config

`LLMRagConfigV3` is the current compact retrieval coordinator. Configuration
does not contain source content: connect files to Generate and the output of
this node to Agent Config.

## Inputs

| Input | Purpose |
| --- | --- |
| `document_rag` | Optional document embedding and chunk settings. |
| `visual_rag` | Optional shared image and sampled-video settings. |
| `audio_rag` | Optional audio embedding settings. |

Connect at least one modality. Shared `top_k`, retrieval and persistence controls
and advanced candidate, context and media budgets apply across configured
modalities. Reranking and persistence-specific controls are conditional.

## Outputs

`rag_config` (`LLM_RAG_CONFIG`) connects to Agent Config.

## Example

```text
Visual RAG Config.visual_rag → LLM RAG Config.visual_rag
LLM RAG Config.rag_config → Agent Config.rag_config
Load Files.files → Generate.files
```

## Limitations

The V2 coordinator and separate image/video RAG nodes remain registered for
existing workflows. Graphs are not automatically rewritten. Video uses sampled
frames; audio similarity is not transcription. Models require explicit local
installation. SigLIP Base and CLAP passed bounded synthetic-media CPU/GPU
embedding and retrieval checks; this is not a production-scale benchmark or
provider-quality qualification. The other visual presets have not been
live-run qualified.

## Common mistakes

Do not connect source content to configuration sockets, or assume that model
registration means weights are installed. A requested retrieval failure stops
execution instead of silently falling back to a different handling path.
