# LLM Media Sources

**Deprecated compatibility node.** Keep it only when loading historical
workflows; use typed modality RAG Config nodes with `LLMRagConfigV3` in new
graphs. Its registered ID, output type, source path, and annotation behavior
remain available for existing workflows.

Prepare a typed server-local media source descriptor for retrieval.
This does not change **Load Files** or Generate's image/video inputs.

## Inputs

| Input | Description |
| --- | --- |
| `source_path` | Image, video, PCM WAV file or folder on the ComfyUI server. Symbolic links and junctions are rejected. |
| `annotation` | Optional human annotation. It is associated untrusted text, not OCR, transcription or original source text. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `media_sources` | `LLM_MEDIA_SOURCES` | Connect to LLM RAG Config's optional media input. |

## Example

```text
LLM Media Sources.media_sources → LLM RAG Config.media_sources
LLM RAG Config.rag_config → LLM Agent Config.rag_config
LLM Agent Config.agent_config → LLM Generate.agent_config
```

Install and register the visual or audio retrieval model explicitly. Choose CPU
unless GPU operation has been coordinated. Ephemeral retrieval stores no durable
collection; persistent retrieval references local originals in place.

## Limitations and common mistakes

Paths refer to the server, not the browser computer. Sampled video evidence is
not a temporal video encoder. Audio ingestion currently accepts bounded PCM WAV,
not arbitrary compressed audio. No model is downloaded by this node. Missing or
modified original files invalidate media access. The media descriptor alone
does not attach media: Agent `search_documents` must request `include_media=true`,
and the provider must support visual input. Only still images and sampled video
segments can be dispatched; audio remains a reference/transcript path. This
behavior and all registered media model adapters remain **PARTIAL and
unqualified** for live providers.
