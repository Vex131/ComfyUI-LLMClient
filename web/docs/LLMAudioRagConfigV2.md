# LLM Audio RAG Config

Select an installed audio/text embedding model for retrieval. This configuration
is separate from the generation provider and from the source audio input.

## Inputs

| Input | Purpose |
| --- | --- |
| `embedding_model` | Installed audio embedding preset. |
| `device` | GPU or CPU, subject to server policy. |
| `execution_profile` | Optional trusted operator execution profile. |

Install models explicitly under `ComfyUI/models/llm_media`; selection does not
download models. The embedding device is independent of other modalities,
subject to server policy. Arbitrary local audio model directories are not
currently supported by native model validation.

The preset is `laion/clap-htsat-unfused` (CLAP; 154M parameters, approximately
618 MB of weights, 512-dimensional embeddings, 48 kHz audio, segments up to 10
seconds). The fused CLAP variant is not offered because it does not match the
retrieval preprocessing contract. Local CPU and GPU embedding/retrieval checks
passed with synthetic media; this is not a production-scale benchmark or
provider-quality qualification.

## Outputs

`audio_rag` (`LLM_AUDIO_RAG_CONFIG`) connects to LLM RAG Config.

## Example

```text
Audio RAG Config.audio_rag → LLM RAG Config.audio_rag
LLM RAG Config.rag_config → Agent Config.rag_config
Load Files.files → Generate.files
```

## Limitations

Audio similarity is not speech transcription or direct audio generation.
The historical `LLMAudioRagConfig` remains registered for existing workflows.
Production-scale and application-level retrieval quality remain unqualified.

## Common mistakes

Do not assume an audio embedding model includes speech recognition, and do not
interpret similarity scores as transcript text. Explicit retrieval failures stop
the run rather than silently substituting direct audio generation.
