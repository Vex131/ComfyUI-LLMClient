# Multimodal retrieval

The local media service uses independent image–text and audio–text embedding
spaces. Visual presets are `openai/clip-vit-base-patch32` (CLIP B/32),
`openai/clip-vit-large-patch14` (CLIP L/14),
`google/siglip-base-patch16-224` (SigLIP Base), and
`google/siglip-so400m-patch14-384` (SigLIP SO400M). Audio uses
`laion/clap-htsat-unfused` (CLAP). SigLIP Base and CLAP have passed local CPU and
GPU embedding/retrieval checks with synthetic media; GPU checks used an
authorized RTX 3060. The other three visual presets have not been installed or
live-run qualified. These checks are not production-scale benchmarks or a
quality/performance ranking; application-level quality remains pending. Model
files and compatible optional Transformers dependencies
must be installed separately; inference uses local files only and disables
remote code. No model is downloaded by retrieval. The native
workflow exposes audio/text similarity configuration, not a transcription
configuration. Any transcription capability is conditional on the installed
backend and its available adapter; do not assume Whisper is installed or
automatically invoked.

## Curated embedding presets

These are compatible architecture choices, not benchmarked quality tiers.
Downloads include the selected weight format plus processor/tokenizer metadata;
estimates below are decimal units, not runtime RAM/VRAM requirements.

| Preset | Parameters | Approximate download | Vector / text limit | Input | Live status |
|---|---:|---:|---|---|---|
| CLIP ViT-B/32 | 151M | 605 MB | 512 / 77 tokens | 224 px | UNQUALIFIED |
| CLIP ViT-L/14 | 428M | 1.7 GB | 768 / 77 tokens | 224 px | UNQUALIFIED |
| SigLIP Base | 203M | 816 MB | 768 / 64 tokens | 224 px | Synthetic CPU / RTX 3060 |
| SigLIP So400m | 878M | 3.5 GB | 1152 / 64 tokens | 384 px | UNQUALIFIED |
| CLAP HTSAT unfused | 154M | 618 MB | 512 / 77-token retrieval bound | 48 kHz, at most 10 seconds | Synthetic CPU / RTX 3060 |

CLIP uses the OpenAI CLIP MIT terms; the Google SigLIP and LAION CLAP model
cards declare Apache-2.0. Consult each official model card before deployment.
CLIP uses its image processor and CLIP tokenizer; SigLIP uses its image
processor and SentencePiece tokenizer; CLAP uses its unfused feature extractor
and RoBERTa tokenizer. The installed Transformers 5.12.1 feature-method
contracts were checked; the bounded live results do not qualify other versions
or all presets. Float32 weight bytes alone are roughly 0.60 / 1.71 / 0.81 /
3.51 / 0.61 GB respectively. Runtime memory additionally includes activations,
processor buffers and allocator overhead; shared operator admission estimates
and memory limits remain authoritative.

CLAP fused is omitted: the current validated audio contract is unfused,
repeat-padded, bounded audio with no long-audio fusion preprocessing. It is not
advertised as universally better or as an interchangeable supported preset.
Whisper remains a separate conditional transcription backend, never an audio
embedding choice.

Visual/audio selector values remain stable when installation completes; the
widget label supplies the downloaded indicator. The single download action
uses the same installer as `tools/download_retrieval_model.py`. It resolves an
immutable revision only after an explicit click; the CLI requires `--revision`.
Registered legacy binary state dictionaries use Transformers' guarded
`weights_only=True` loader. Arbitrary native-local directories require
safetensors and validated architecture, dimensions, processor and tokenizer
metadata; `trust_remote_code` remains false.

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

Human annotations and any transcript produced by an explicitly available
backend can become ordinary retrieval documents with `media:<asset-id>`
provenance and must be indexed by the ordinary text indexing workflow.
Transcript timestamps/model identity are recorded when supplied. OCR, caption,
and transcript adapter hooks are explicit injected callbacks; no OCR/caption
model is bundled or inferred. There is no workflow transcription selector.
Video soundtrack transcription is not a promised capability; supply an
authorized audio source and use only transcription support actually present in
the backend. Do not treat audio/text similarity as transcript text.
Media handles require both collection and owner authorization. Upload and
attachment endpoints enforce the configured access boundary and collection
permissions and must not expose private reference paths. Anonymous access is an
explicit trusted single-user deployment choice, not authentication.

## Native setup

Use **Load Files → Generate.files** for mixed server-local directories or UI
uploads, or connect native `image`, `video`, and `audio` Generate inputs. For
retrieval, connect the desired typed modality nodes to the new
**LLMRagConfigV3** (displayed as **LLM RAG Config**), then connect it through
**Agent Config → Generate**. At least one modality is required. Documents and
images remain direct when their RAG modality is not configured; folder video
and audio are metadata-only inventory unless their respective RAG modality is
configured. Unsupported server-local folder entries are inventoried; uploads
skip unsupported files and report them. Metadata-only inventory does not read
video/audio payloads or promise duration. Explicit retrieval failures stop
without direct fallback.

**LLMRagConfig** and **LLMMediaSources** are deprecated but remain registered.
The original RAG node keeps its exact historical schema and execute behavior,
including native verification and legacy embedding/media-source inputs. No
automatic graph rewrite occurs, so existing editor and API graphs stay loadable
without losing strict verification behavior. V2 and its separate image/video
configs are also retained for existing workflows. Use V3 and modality nodes for all
new workflows; do not connect Media Sources.
Visual/audio profiles are preset choices, not proof that files are installed.
Visual and audio each expose a model dropdown with stable values and an
installed/local status indicator; the separate installation action is explicit
and does not run automatically. Video/Audio RAG needs an available compatible
local model and supported runtime. Visual, audio, document and reranking devices
are independent, subject to server policy; these adapters use model-default
precision rather than a workflow precision selector. Install visual/audio
profiles under `ComfyUI/models/llm_media/<model-basename>` or register a trusted
local profile. Use the ComfyUI model-install action, or run
`python tools/download_retrieval_model.py MODEL_ID --models-dir ComfyUI/models/llm_media --revision FULL_40_HEX_COMMIT`
from the extension directory after approving the exact model and revision. The
CLI requires a full immutable commit SHA; the UI resolves a vetted source
revision when explicitly asked to install. Downloads are bounded to 15 seconds
per request, 5,000 files and 40 GB total, with at most two concurrent requests;
there is no built-in overall wall-clock deadline. Installation is locked and
resumable, and partial files are retained for continuation. The shared downloader
does not overwrite existing files.

Media sources are referenced in place by default. Native media created directly
from host IMAGE/AUDIO/VIDEO inputs is execution-local and accepted only with
`persistence=ephemeral`; persistent native media requires permitted file
sources. Sampled video PNGs retain source video identity, timestamp/segment
provenance and original-segment references. Explicit API uploads instead
store one content-deduplicated owned copy in SQLite. Neither path permanently
stores decoded PCM, thumbnails or all video frames. New vectors use binary float
storage. Search responses contain scoped asset IDs and bounded evidence metadata,
not raw base64 data. The authenticated content endpoint deliberately excludes
whole-video delivery.

API-format workflow examples are `examples/api/mixed-media-rag.json` and
`examples/api/modular-document-rag.json`, `examples/api/video-audio-rag.json`, and
`examples/api/persistent-rag.json`. Replace the placeholder model paths, input
folders and generation model; the persistent example also requires an operator
location named `archive`. These are API prompts, not editor templates or evidence
of live-model execution. Native mixed retrieval is offline-tested with synthetic
media and fake inference; the model checks above are separate from those
workflow-contract tests.

All upgrade live workflows remain **UNQUALIFIED** until fresh inference
authorization, operator-confirmed reconciliation of coordination quarantines,
resource preflight, and actual provider/workflow observations. Offline fixtures
and a successful browser load are not substitutes for those gates.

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

Legacy native verification applies only to legacy `LLMRagConfig` workflows;
the V3 configuration does not expose generative verification. Optional
evidence verification applies to retrieved **text candidates only**;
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

**PARTIAL:** automatic OCR/caption generation, promised video soundtrack
transcription, temporal video encoders and multimodal rerankers are not
implemented. Agent
`search_documents` supports explicit `include_media=true`: compatible retrieved
still images and sampled video segments can be resolved within the active
collection and added to a subsequent generation request when its provider
accepts visual input. This dispatch path is not qualified against live models
or providers. Native search fuses selected text and media evidence by rank,
not by comparing model scores.
Temporal retrieval keeps distinct indexed timestamps within the same asset;
it does not infer semantic events or full understanding of the intervening video.
Native audio preparation validates bounded batch/channel/rate/waveform input
and creates retrieval-ready audio; it does not create a provider-generation
attachment. Current generation adapters do not transport audio. Video Config's
`include_audio` defaults off and can extract available audio from supported
source files/components, but image-only components cannot recover it. Raw
arrays stay out of textual tool results. Any backend-produced transcript is
generated text, not authoritative source text; unavailable confidence
diagnostics are not invented. Beyond the bounded synthetic-media checks for
SigLIP Base and CLAP, other preset adapters, GPU coexistence, retrieval recall and
downstream application quality remain **LIVE QUALIFICATION PENDING**. The
checks do not establish production-scale, provider-handoff, or general
application-quality guarantees.

Exact authenticated schemas and permission requirements are in
[Retrieval API](retrieval-api.md).

Existing external multimodal JSON embeddings, media search and media
index/transcription jobs accept request-scoped `config` execution selectors:
`device` and an approved `execution_profile`, with `precision` restricted to
`model-default` for these adapters. This does not add new model capabilities.
Index jobs validate before acknowledgement, retain sanitized effective choices
and revalidate policy/compatible representation at execution. Requests cannot
select filesystem routes, credentials or physical GPU identifiers.
