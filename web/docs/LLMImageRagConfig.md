# LLM Image RAG Config

Deprecated compatibility node: select the installed image/text profile used by `LLMRagConfigV2`
coordinator. Connect `image_rag` to **LLM RAG Config.image_rag**. This is a
retrieval adapter selection, not a generation-provider setting.

For new workflows use LLM Visual RAG Config with `LLMRagConfigV3`.

## Inputs

| Input ID | Default | Description |
| --- | --- | --- |
| `visual_model` | `openai/clip-vit-base-patch32` | Registered local image/text adapter ID. Model files must already be installed. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `image_rag` | `LLM_IMAGE_RAG_CONFIG` | Image retrieval settings for LLM RAG Config. |

## Example

```text
LLM Image RAG Config.image_rag → LLM RAG Config.image_rag
LLM RAG Config.rag_config → LLM Agent Config.rag_config
```

Model registration is not model/provider qualification. Media retrieval and
visual Agent handoff remain partial and live-unqualified. See
[Multimodal retrieval](../../docs/multimodal-retrieval.md).

## Limitations and common mistakes

This profile is for retrieval, not provider image generation. The model must be
installed locally. Profile registration and offline fixtures do not establish
live retrieval quality or provider compatibility.
