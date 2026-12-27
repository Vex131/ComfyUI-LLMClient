# LLM Video RAG Config

Deprecated compatibility node for `LLMRagConfigV2`. For new workflows use
LLM Visual RAG Config with `LLMRagConfigV3`.

Select the installed image/text profile used for sampled video frames in the
legacy `LLMRagConfigV2` coordinator. This is
not a temporal video encoder
or a video preparation node.

## Inputs

| Input ID | Default | Description |
| --- | --- | --- |
| `visual_model` | `openai/clip-vit-base-patch32` | Registered local image/text adapter ID for sampled frames. Model files must already be installed. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `video_rag` | `LLM_VIDEO_RAG_CONFIG` | Sampled-video retrieval settings for LLM RAG Config. |

## Example

```text
LLM Video RAG Config.video_rag → LLM RAG Config.video_rag
LLM RAG Config.rag_config → LLM Agent Config.rag_config
```

Images-only video components have no audio to recover. Video RAG searches
sampled visual observations; it does not infer events between frames. Profile
registration is not live qualification. See
[Multimodal retrieval](../../docs/multimodal-retrieval.md).

## Limitations and common mistakes

Sampling can miss events between selected frames; this configuration does not
provide temporal video understanding. The profile must be installed locally,
and live retrieval/provider qualification remains pending.
