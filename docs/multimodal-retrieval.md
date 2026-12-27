# Multimodal retrieval

The local media service uses independent image–text and audio–text embedding
spaces. `openai/clip-vit-base-patch32`, `google/siglip-base-patch16-224` and
`laion/clap-htsat-unfused` are registered adapter candidates, not live-qualified
models. `openai/whisper-tiny` is an optional transcription adapter. Model files
and compatible optional Transformers dependencies must be installed separately;
inference uses local files only and disables remote code. No model is downloaded
by retrieval. Real-model compatibility, quality, hardware performance and
timestamp accuracy remain **unqualified**.

The runtime shares retrieval's model residency and device admission controls.
Only embeddings with the same model-content and profile identity are compared.
Search ranks each compatible space independently and combines asset ranks; it
does not compare raw scores across models. In native mixed retrieval, text and
media evidence then share one reciprocal-rank selection, result count,
embedding-tokenizer/UTF-8 budget, and serialized-byte budget. For grouped image
evidence, visual/mixed intent admits the primary image first; supporting text
items are admitted independently against remaining bytes and text tokens.
Oversized support cannot discard a valid image. Text intent prefers ranked text.
Omitted counts count unique evidence items, including omitted supports, while
the result-count limit counts primary groups. Results carry scoped asset/revision handles
and matching timestamps. A video result is based on sampled still frames, **not**
a temporal video model.

Trusted callers may register a native local file by reference. The caller must
authorize and manage that path: paths are not a public input or output.
Referenced contents are fingerprinted and rechecked for changes before use;
changed or missing files must be ingested and indexed again. Upload callers may
instead persist bounded bytes using `ingest_bytes`, or explicitly request a
copy with `copy_source=True`. Media records and vectors live in additive SQLite
tables linked to collections and are deleted with the collection. Searches do
not create or migrate tables. Database disk limits still apply; the source
bytes of reference-in-place files live outside that database limit.

Images are single-frame and pixel-limited. Media indexing accepts bounded
16-bit mono/stereo PCM WAV. Audio preparation additionally supports compressed
formats only when optional PyAV is installed, and processes bounded segments;
CLAP embedding segments are at most 10 seconds. Videos use the existing sampler
with duration, dimensions, frame-count and derivative-byte limits. Whole videos
are not exposed by the public content route. Full long-video source bytes are
currently read eagerly before frame selection; byte limits still apply, but this
is not streaming ingestion. File bytes, decoded dimensions and durations are
bounded, but native codec processing is not an operating-system sandbox.
Deployments accepting untrusted media should use an appropriately isolated worker.

Selected video frame count is independent of inference batch size. Indexing
decodes only one compatible batch at a time (at most 16 frames, or a smaller
engine limit), closes decoded images after inference, checks cancellation and
model identity between batches, and publishes all vectors/timestamps atomically.
Compressed selected frames remain bounded in memory; this is not streaming video
ingestion. Native media-only retrieval skips unrelated text-index search;
`search_structured(..., supporting_text=True)` explicitly enables applicable
caption/transcript text retrieval alongside a media intent. Mixed intent retains
text-derived evidence by default. Cross-modal text queries use the requested
visual/audio model, not an unrelated document embedding model.

Human annotations and available timestamped Whisper transcripts become normal
retrieval documents with `media:<asset-id>` provenance and must be indexed by
the ordinary text indexing workflow. Transcript timestamps and model identity
are recorded in the media manifest. OCR/caption/transcript adapter hooks are
explicit injected callbacks; no OCR or caption model is bundled or inferred.
Video soundtrack transcription is not implemented; supply an authorized audio
source separately. The current transcription adapter accepts at most 120 seconds;
longer ingested audio is rejected before transcription rather than silently
truncated. Long-audio transcription segmentation remains DEFERRED.
Media handles require both collection and owner authorization. Upload and
attachment endpoints enforce the configured access boundary and collection
permissions and must not expose private reference paths. Anonymous access is an
explicit trusted single-user deployment choice, not authentication.

## Native setup

Use **LLM Media Sources → LLM RAG Config.media_sources → Agent Config → Generate**.
Load Files remains document-only; connect it independently for a mixed collection.
Select CPU initially. Install visual/audio profiles under
`ComfyUI/models/llm_media/<model-basename>` or register a trusted local profile.
Use `tools/download_retrieval_model.py` with the full model ID, `--models-dir`
and an immutable `--revision` only after approving the download.

Media sources are referenced in place by default. Explicit API uploads instead
store one content-deduplicated owned copy in SQLite. Neither path permanently
stores decoded PCM, thumbnails or all video frames. New vectors use binary float
storage. Search responses contain scoped asset IDs and bounded evidence metadata,
not raw base64 data. The authenticated content endpoint deliberately excludes
whole-video delivery.

API-format workflow examples are `examples/api/mixed-media-rag.json` and
`examples/api/persistent-rag.json`. Replace the placeholder model paths, input
folders and generation model; the persistent example also requires an operator
location named `archive`. These are API prompts, not editor templates or evidence
of live-model execution. Native mixed retrieval is offline-tested with synthetic
media and fake inference.

## Limits and remaining scope

The operator settings file's `media` section accepts `source_bytes` (32 MiB),
`image_pixels` (16 million), `duration_seconds` (120), `video_frames` (16),
`derivative_bytes` (16 MiB), `assets` (100), `annotation_bytes` (32,768),
`verification_bytes` (128 MiB) and `verification_assets` (4096).
These positive integer limits supplement collection, disk and indexing admission
quotas. A model's input limits still apply; audio queries are at most ten seconds.
Defaults are conservative operator budgets, not universal decoder/model ceilings;
they may be increased explicitly. Source ingestion still reads bounded original
bytes eagerly, particularly for video. Raising source limits does not make that
path streaming or safe for arbitrary file sizes. Shared audio preparation
decodes segments incrementally without retaining the full decoded waveform.
Verification applies to ranked evidence needed for delivery with bounded stale
backfill, not every source while vectors are scanned.
The waveform resampler is intended for bounded retrieval preparation, not
high-fidelity audio mastering.

Optional evidence verification applies to retrieved **text candidates only**;
it does not evaluate media payloads or turn media matches into proof. A verifier
failure or malformed response is unqualified, not a rejection, and successful
classifications are not a factual-truth guarantee. Live verifier/provider
qualification remains separate from local profile configuration. In mixed
retrieval, verification still assesses only ranked text primaries; media
evidence and later-added context neighbors are not verifier inputs.
Ordinary retrieval, including optional reranking where supported, remains
independent of generation verification. The
[verification contract](retrieval-api.md#structured-output-diagnostics-and-recovery)
does not extend verification to media.

**PARTIAL:** automatic OCR/caption generation, video soundtrack transcription,
temporal video encoders and multimodal rerankers are not implemented. Agent
`search_documents` supports explicit `include_media=true`: compatible retrieved
still images and sampled video segments can be resolved within the active
collection and added to a subsequent generation request when its provider
accepts visual input. This dispatch path is not qualified against live models
or providers. Native search fuses selected text and media evidence by rank,
not by comparing model scores.
Temporal retrieval keeps distinct indexed timestamps within the same asset;
it does not infer semantic events or full understanding of the intervening video.
`NativeMediaIndex.prepare_audio_evidence` provides a revision-validated, bounded
decoded segment for future Audio Config integration; it is not a native audio
provider attachment. Raw arrays stay out of textual tool results.
Whisper output is generated transcription, not verbatim authoritative text;
unavailable confidence diagnostics are not invented. All real-model adapters,
GPU coexistence, retrieval recall and downstream application quality remain
**LIVE QUALIFICATION PENDING**.

Exact authenticated schemas and permission requirements are in
[Retrieval API](retrieval-api.md).

Existing external multimodal JSON embeddings, media search and media
index/transcription jobs accept request-scoped `config` execution selectors:
`device` and an approved `execution_profile`, with `precision` restricted to
`model-default` for these adapters. This does not add new model capabilities.
Index jobs validate before acknowledgement, retain sanitized effective choices
and revalidate policy/compatible representation at execution. Requests cannot
select filesystem routes, credentials or physical GPU identifiers.
