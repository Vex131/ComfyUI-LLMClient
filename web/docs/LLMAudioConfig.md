# LLM Audio Config

Configure bounded native audio preparation. Connect `audio_config` to
**LLM Model Config.audio_config** and connect Model Config to Generate.
Current generation adapters do not transport audio; audio is accepted only
when the connected Agent RAG configuration includes **LLM Audio RAG Config**.
Without that retrieval path, audio input fails rather than being ignored.

## Inputs

| Input ID | Default / choices | Description |
| --- | --- | --- |
| `max_duration` | 120 seconds; >0–3600 | Maximum duration per audio item. Oversized items fail; they are not silently truncated. |
| `channels` | `preserve` (`preserve` / `mono`) | Retain source channels or explicitly mix down to mono. Source sample rate is retained during native waveform preparation. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `audio_config` | `LLM_AUDIO_CONFIG` | Audio preparation policy for Model Config. |

## Example

```text
LLM Audio Config.audio_config → LLM Model Config.audio_config
LLM Model Config.model_config → LLM Generate.model_config
Audio source → LLM Generate.audio
LLM Audio RAG Config.audio_rag → LLM RAG Config.audio_rag
```

Input preparation validates bounded waveform shape, normalized finite samples,
sample rate, item count, channel count and media byte/duration limits. Audio
retrieval from native host tensors is ephemeral-only; persistence requires
permitted file sources. This node does not enable audio generation transport.
See [Multimodal retrieval](../../docs/multimodal-retrieval.md).

## Limitations and common mistakes

This policy prepares native audio for the retrieval path; it does not enable
generation audio transport. Use Audio RAG for retrieval or disconnect audio.
Native waveform retrieval is ephemeral-only; persistent retrieval requires a
permitted file source.
