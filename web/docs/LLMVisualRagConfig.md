# LLM Visual RAG Config

Select one installed visual embedding model for images and sampled video frames.
This is retrieval configuration, not content or a generation-provider setting.

## Inputs

| Input | Purpose |
| --- | --- |
| `embedding_model` | Installed preset or approved server-local model path. |
| `device` | GPU or CPU, subject to server policy. |
| `index_images` | Enable image indexing; on by default. |
| `index_videos` | Enable sampled video-frame indexing; off by default. |
| `execution_profile` | Optional trusted operator execution profile. |

The device is independent of document, audio, reranking, and generation devices.
Install models explicitly under `ComfyUI/models/llm_media`; selection never
downloads weights. A local path refers to a supported local model, not an
external retrieval service.

| Preset | Parameters | Weights (approx.) | Embedding | Input |
| --- | ---: | ---: | ---: | --- |
| `openai/clip-vit-base-patch32` (CLIP B/32) | 151M | 605 MB | 512 dim | 77 tokens, 224 px |
| `openai/clip-vit-large-patch14` (CLIP L/14) | 428M | 1.7 GB | 768 dim | 77 tokens, 224 px |
| `google/siglip-base-patch16-224` (SigLIP Base) | 203M | 816 MB | 768 dim | 64 tokens, 224 px |
| `google/siglip-so400m-patch14-384` (SigLIP SO400M) | 878M | 3.5 GB | 1152 dim | 64 tokens, 384 px |

The dropdown keeps stable model values and shows installed/local availability
separately. Installation requires an explicit operator action; there is no
automatic download. CLIP B/32 passed local CPU and GPU embedding/retrieval
checks with synthetic media. The other three presets have not been installed
and live-run qualified here; no preset listing implies a quality ranking or
benchmark.

## Outputs

`visual_rag` (`LLM_VISUAL_RAG_CONFIG`) connects to LLM RAG Config V3.

## Example

```text
Visual RAG Config.visual_rag → LLM RAG Config.visual_rag
LLM RAG Config.rag_config → Agent Config.rag_config
Load Files.files → Generate.files
```

## Limitations

Video retrieval uses bounded sampled frames, not a temporal video encoder.
Image similarity is not OCR or caption generation; video frames do not provide
audio transcription. Production-scale and application-level retrieval quality
remain unqualified.

## Common mistakes

Do not enable a modality just to inventory files, and do not treat a preset as
proof that its weights are installed. Explicit retrieval failures do not silently
fall back to direct handling.
