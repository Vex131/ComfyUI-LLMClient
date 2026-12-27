# LLM Audio RAG Config

Deprecated compatibility node: its historical `audio_model` input remains
available for saved workflows. For new workflows use `LLMAudioRagConfigV2`.

Select the installed audio/text profile used for audio retrieval by the
compatible RAG coordinator. Connect `audio_rag` to
**LLM RAG Config.audio_rag**.

## Inputs

| Input ID | Default | Description |
| --- | --- | --- |
| `audio_model` | `laion/clap-htsat-unfused` | Registered local audio/text adapter ID. Audio/text similarity is not speech transcription. Model files must already be installed. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `audio_rag` | `LLM_AUDIO_RAG_CONFIG` | Audio retrieval settings for LLM RAG Config. |

## Example

```text
LLM Audio RAG Config.audio_rag → LLM RAG Config.audio_rag
LLM RAG Config.rag_config → LLM Agent Config.rag_config
```

Current generation adapters do not transport audio. Transcription is not
selected by this node and must not be assumed available. Live model and
provider qualification remains pending. See
[Multimodal retrieval](../../docs/multimodal-retrieval.md).

## Limitations and common mistakes

Audio/text similarity is not transcription. Current generation adapters do not
transport audio, and this configuration does not enable that transport. The
profile must be installed locally; live qualification remains pending.
