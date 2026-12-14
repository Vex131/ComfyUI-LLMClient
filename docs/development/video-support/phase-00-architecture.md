# Phase 0 — Video support: architecture and capability audit

Status: complete, awaiting independent review before Phase 1.
Date: 2026-12-14.
Scope: establish the implementation contract for video support before any
public node interface or generation behaviour changes. No code in this
repository was modified by this phase.

## Phase 4 investigation correction — 2026-12-15

The original section 10.2 incorrectly classified Strata PR #1327 as merged and
PR #1609 as closed. These historical research errors are **not capability
evidence**. The original claims were “merged 2026-10-12” and “a second video PR
(#1609, Qwen3-VL layout) was closed unmerged”; they are retained here as the
correction audit trail, not as current facts.

- [PR #1327](https://github.com/Niko1221/Strata/pull/1327) was **closed without
  merging on 2026-10-12**, explicitly in favor of #1609. Its last listed branch
  revision is `6e717759911a7e245e9362c622d817b6b90d7246`. The opt-in
  `vision.video.enabled` / `qwen4_exp_16x2x2_2560_v1` design and budgets below
  describe that proposal, not installed or released Strata support.
- [PR #1609](https://github.com/Niko1221/Strata/pull/1609) is **open**, following
  reopening on 2026-12-10. Its listed head is
  `b72405241a9a4cd537c71df9b46f2f0e13b8e26a`, rebased on main `7db50583`.
  It proposes a different temporal-pair path and processing controls. Neither
  proposal may be treated as the installed provider contract.
- [Issue #9027](https://github.com/Niko1221/Strata/issues/9027), opened
  2026-12-09, reports `video_url` silently ignored with HTTP 200 on image-enabled
  Qwen4. The report identifies terminal 0.1.78 at
  `3c18849d1ec6a9d737c05a691b0f339f502da6e5` and engine 0.1.77. This is
  external failure evidence, **not a reproduction on this user's runtime**.

Sources were rechecked on 2026-12-15. The read-only installed probe reports
`build_info: "Strata 0.1.77"`, image support, and no advertised native-video
profile, configuration, formats or budgets. Application/engine versions cannot
be separated from that build string. No native inference was submitted.
See `phase-04-native-providers.md`,
`evidence/phase-04/installed-strata-initial.json` (initial build/model observation)
and `evidence/phase-04/installed-inventory.json` (final safe probe;
models/props unavailable).
Phase 4 stops at investigation; the accepted sampled-frame implementation is
unchanged.

## Independent-review amendments — Phase 1 governing contract

The following corrections result from independent Phase 0 review. They supersede
conflicting initial statements below; the original findings and evidence remain
as the historical audit, not as implementation guarantees.

- **R-001 (resource safety).** Phase 1 transmitted edges are limited to **4096**
  pixels, default **768**. Separate source-width/height, decoded-pixel,
  retained-raw-byte and decoder-work limits are mandatory. A transmitted-edge
  limit alone does not protect against oversized source frames. Resize early
  where practical, avoid float32 conversion of PyAV frames, retain only bounded
  selection candidates and promptly encode selected frames. Enforce encoded
  budgets incrementally, explicitly including `4 * ceil(PNG_bytes / 3)` Base64
  expansion and representation overhead. The earlier ≈54 MB calculation is
  aggregate resized RGB data, **not** a certified preparation-memory bound.
  Measure process-level peak additional working memory during Phase 1, including
  native decoder allocations.
- **R-002 (fixed-FPS truthfulness).** Exact spacing describes the requested
  target grid, not necessarily the selected source PTS. Use rational grid
  arithmetic, include targets strictly before the exclusive segment end, choose
  nearest eligible existing frames with earlier-frame ties, keep the first
  occurrence of a repeated source selection, and return chronological unique
  frames without interpolation or duplication. Uniform endpoint targets select
  eligible frames before the exclusive end. Report target positions, actual
  logical timestamps, unique count, duplicate reductions and effective density
  separately. Phase 1 tests must qualify these rules against real media.
- **R-003 (logical timeline and pre-roll).** Necessary bounded keyframe pre-roll
  and codec reordering may decode out-of-segment frames. Such frames must never
  be selected, retained as prepared frames, or transmitted. Preserve upstream
  trims, display-coordinate crops, rotation, composed offsets and nonzero PTS
  origins. Check interruption during metadata inspection, bounded duration
  discovery and discarded-frame decoding. Do not call unrestricted host
  metadata fallbacks.
- **R-004 (effective budgets before selection).** Preparation accepts external
  effective frame and Base64/wire-equivalent byte allowances. Frame allowance is
  the minimum of configured max_frames, 32, and caller allowance; zero fails
  before decoding. Uniform redistributes the reduced count over the complete
  segment **before** selection. Fixed-FPS rejects a target grid exceeding the
  allowance; it never silently reduces density, switches mode or truncates.
  Phase 2 calculates remaining reference-image/provider/transport allowances;
  Phase 1 implements and independently qualifies this interface.

Additionally, Phase 1 resolves the section 4.7 risks immediately: defensively
validate/copy nested video settings at execution boundaries and exclude only
`video_config` from structural continuation signatures. Provider parameters
remain unchanged. Generate receives no new input until Phase 2.

## 1. Method

- Audited the installed ComfyUI host directly: `comfy_api` VIDEO type
  registration, the three concrete `VideoInput` implementations, the built-in
  video nodes, and the host Python environment (versions captured in
  `evidence/phase-00/host-environment.txt`).
- Audited this extension's existing subsystems: image preparation, capability
  detection, context estimation, provider adapters and discovery, session
  serialization, persistent memory, frontend socket ordering/migration, and
  the node registry plus its architecture tests.
- Researched current upstream video capability evidence for Strata, vLLM,
  llama.cpp and NInfer (sources and dates recorded in section 10.2).
- Read the local provider capability cache (redacted; profiles and model
  capability flags only) to record what the installed host actually has
  configured today.

Host references below are symbolic ("the installed ComfyUI root") so the
permanent report carries no personal absolute paths.

## 2. Installed host environment

| Component | Version / state |
| --- | --- |
| ComfyUI | 0.45.6 (`comfyui_version.py`) |
| Frontend package | `comfyui-frontend-package` 1.58.5 |
| Python (host venv) | 3.13.7 |
| PyAV (`av`) | 17.1.0 — installed and imported unconditionally by `comfy_api` |
| torch | 2.12.1+cu130 |
| numpy | 2.4.6 |
| Pillow | 12.3.0 |
| torchvision | 0.27.1+cu130 |

Local provider configuration (capability cache, redacted): four llama.cpp
profile endpoints (several Qwen3.x GGUF models plus a JoyCaption vision
model), one Strata profile endpoint serving `qwen4-35b-a3b-ud-q6_k_xl` at
262144 context, and two generic OpenAI-compatible endpoints (seven
endpoints total). No vLLM or NInfer endpoint is currently configured. Every
cached model entry reports `vision: None` and no `max_images`, because none
of these servers advertise the capability fields the discovery code reads
(section 4.2).

## 3. ComfyUI VIDEO API on the installed host

### 3.1 Type and socket registration

- `comfy_api/latest/_io.py` registers the public type with
  `@comfytype(io_type="VIDEO") class Video`, whose runtime type is
  `VideoInput`. Sockets are declared with `io.Video.Input` / `io.Video.Output`
  (used by the built-in `ConcatenateVideo` autogrow template and every video
  node output). This extension will use the existing `VIDEO` type unchanged.
- A separate `VIDEO_EDIT` type exists (a trim/crop widget dictionary used by
  `Video Slice`, `VideoTrim`, `VideoCrop`). It is not needed by this feature;
  trimming is already realised as trimmed `VideoInput` objects.
- This extension's custom socket types follow `io.Custom("LLM_MODEL_CONFIG")`
  (`nodes/config.py`). `LLM_VIDEO_CONFIG` will follow the same precedent:
  a module-level `io.Custom("LLM_VIDEO_CONFIG")` used as one optional typed
  input on LLM Model Config.

### 3.2 Built-in video nodes (producers and consumers)

`comfy_extras/nodes_video.py` (0.45.6) defines `LoadVideo` (file picker →
`VideoFromFile`), `CreateVideo` (images + fps → `VideoFromComponents`,
optionally wrapped in `VideoFromList` when a codec is selected),
`ConcatenateVideo` (→ `VideoFromList`), `GetVideoComponents`, `SaveVideo`,
`SaveWEBM`, `Video Slice`/`VideoTrim`/`VideoCrop` (trim/crop widgets applied
through `as_trimmed`/`as_cropped`). `LoadVideo` fingerprints by file mtime.
These are ordinary graph inputs to the new optional Generate `VIDEO` socket;
no built-in node changes.

### 3.3 `VideoInput` implementations

Exactly three concrete implementations exist in `comfy_api/latest/_input_impl/video_types.py`:

| Class | Backing | Key bounded-access facts |
| --- | --- | --- |
| `VideoFromFile` | file path or `BytesIO` | Metadata-only accessors (`get_dimensions`, `get_duration`, `get_frame_count`, `get_frame_rate`, `get_bit_depth`, `get_color_space`, `get_container_format`) reopen the container without decoding all frames. `get_active_trim_window()` returns `(start_time, duration)` in seconds (`duration == 0` means "to end"). `as_trimmed`/`as_cropped` are lazy: they return new `VideoFromFile` objects with accumulated trim/crop windows, no decoding. |
| `VideoFromComponents` | in-memory `VideoComponents` tensor | `get_components()` returns the stored tensor references (no images copy). Frames are float BHWC in [0,1]; `frame_rate` is a `Fraction`; optional audio/metadata/alpha. `as_trimmed` is the heavy exception: it materializes through `get_stream_source()` → full `save_to` encode into a `BytesIO`, then wraps `VideoFromFile`. |
| `VideoFromList` | ordered list of chunk `VideoInput`s | Constructor pre-encodes any non-`VideoFromFile` chunk into a `BytesIO` MKV, so tensor chunks already exist as encoded buffers. `get_duration`/`get_frame_count`/`get_frame_rate` are cheap metadata sums. `as_trimmed` is lazy (returns a `VideoFromList` of trimmed sub-chunks). Chunks are held in the plain public attribute `videos` (not part of the ABC). |

`VideoComponents` fields: `images` (torch tensor), `frame_rate` (Fraction),
optional `audio`, `metadata`, `alpha`.

The `VideoInput` ABC's default implementations of `get_dimensions`,
`get_duration`, `get_frame_count` and `get_frame_rate` all materialize the
full video through `get_components()`. Only `VideoFromFile` and
`VideoFromList` override them with cheap metadata paths (`VideoFromList`
sums per-chunk metadata; see the table above). Any unknown future
`VideoInput` subclass therefore defaults to full materialization.

### 3.4 Bounded decoding, seeking and incremental frame access

- **File-backed.** PyAV `InputContainer.seek(position, stream=...)` seeks
  backward to the nearest keyframe, and decoding forward from there is
  incremental. The host's own `_decode_frames` generator demonstrates the
  exact pattern this feature needs: seek to the segment start PTS, demux,
  skip frames with `pts < start_pts`, stop at `pts >= end_pts`, and yield
  frames one at a time so a consumer can retain only what it needs. Per-frame
  `frame.pts` is the true presentation timestamp; VFR sources are handled by
  PTS, with `average_rate` only a fallback. Rotation metadata is applied per
  frame (`_rotation_quadrant`). Audio is demuxed only when requested; a
  video-only decode path can skip audio entirely.
- **In-memory.** Frame selection without copying the whole video is possible
  by indexing the stored tensor (`images[selected]` copies only the selected
  frames), then transferring each selected frame to CPU individually
  (the existing `services/images.py` pattern). Upstream tensors are never
  mutated.
- **Composed.** The logical timeline of a `VideoFromList` is the sequential
  concatenation of chunk durations. The bounded path is to iterate the public
  `videos` chunks with cumulative timeline offsets and decode each chunk
  through its own `get_stream_source()` + trim window. `get_components()`
  (torch.cat of all chunks) and `get_stream_source()` (full re-encode into
  one buffer) are the unbounded alternatives and must be avoided for large
  videos. Because `videos` is not in the ABC, the service must gate this path
  on an `isinstance` check and fail clearly for other subclasses.
- **Timestamps.** Use actual presentation timestamps where available. For
  in-memory constant-frame-rate sources, derive timestamps from the validated
  frame rate and frame indices. VFR sources use per-frame PTS. Trimmed and
  composed objects must be reported on their logical timeline (see section
  7.3).

### 3.5 PyAV reuse decision

**Reuse PyAV; it adds no new dependency.** `av` 17.1.0 is installed in the
host venv, and `comfy_api` itself imports `av` unconditionally at module load
(`_input/video_types.py`, `_input_impl/video_types.py`). Any host that can
load this extension's `comfy_api.latest` imports already provides PyAV. The
video service may `import av` directly for the bounded decode loop, exactly
as `comfy_extras/nodes_video.py` does. The extension's own
`requirements.txt` does not need a new entry (it already relies on host
provided `numpy`/Pillow without declaring them); a defensive import guard
with a clear error message is still worthwhile for exotic hosts.

### 3.6 Unsafe or unsupported paths (must not be used)

1. `VideoInput` ABC default `get_components`/`get_dimensions`/`get_duration`/
   `get_frame_count`/`get_frame_rate` — full materialization; only the
   `VideoFromFile` and `VideoFromList` overrides are cheap (section 3.3).
2. `VideoFromList.get_components()` — torch.cat of every chunk.
3. `VideoFromList.get_stream_source()` — full re-encode of every chunk into
   one in-memory buffer (cached afterwards, but the first call is unbounded).
4. `VideoFromComponents.as_trimmed()` — full `save_to` encode into a
   `BytesIO`.
5. `VideoFromFile.get_frame_count()` and `VideoFromFile.get_duration()`
   last-resort branches (`_get_raw_duration`) — decode the whole stream when
   neither stream metadata nor duration×rate estimation works. `_get_raw_duration`
   backs `get_duration()`, the logical-timeline basis of section 7.3 and the
   `as_trimmed(strict_duration=True)` check, so the cost applies wherever
   duration probing is used. Acceptable as a bounded-but-slow fallback with a
   documented cost; prefer the metadata paths first.
6. Any unknown `VideoInput` subclass — fail clearly with an actionable error;
   never fall back to unlimited full-video materialization.
7. Audio streams — never demuxed or transmitted by this feature.

## 4. Extension subsystem audit

### 4.1 Image preparation (`services/images.py`)

- `MAX_IMAGES = 32` and `MAX_REQUEST_BYTES = 128 MiB` are the existing
  transport safety limits. `encode_batch` validates BHWC float [0,1] input,
  transfers one image at a time to CPU, applies optional long-edge resize
  (`image_max_size`, aspect preserved, LANCZOS), PNG-encodes deterministically
  (float→uint8 truncation), base64-encodes, checks the cumulative byte
  budget, and supports an `interrupt` callback per frame.
- `user_content` implements the vision policy: vision override `disable`
  rejects connected images; a known text-only model (`vision is False`)
  rejects; unknown capability defers to the provider; a reliable advertised
  `max_images` is checked against the current batch.
- Content parts are `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`
  with optional `Image N` label text parts.
- The prepared-video frame encoder will reuse this PNG/base64 convention and
  the `image_url` part shape rather than duplicating the encoder; video adds
  segment sampling, bounded decode and timestamp labelling around it.

### 4.2 Capability detection (`providers/discovery.py`, `providers/capabilities.py`)

- Discovery reads `GET /models` entries: `vision` from `capabilities.multimodal`
  or top-level `multimodal`; `max_images` from `capabilities.max_images`;
  reasoning efforts from the efforts fields. Profile detection identifies
  `strata` (health `service == "strata"`), `llamacpp` (router or `/props`
  shape), `vllm` (`/is_sleeping` or ModelCard `owned_by == "vllm"`), else
  `generic`. There is currently **no video capability field** — Phase 4 must
  add one without inferring it from family/vision/generic compatibility.
- `validate_image_limit` counts `image_url` parts across the **complete**
  outgoing request (history included) against a reliable advertised limit.
  Sampled video frames, being `image_url` parts, are automatically counted by
  this existing gate.
- `validate_request_size` enforces the 128 MiB serialized request bound.

### 4.3 Context estimation (`core/context.py`)

- `estimate_tokens` replaces each `image_url` part with
  `image_tokens(...) * 4`; base64 transport data is never counted as text.
- `image_tokens` is the advisory visual allowance: 256 base + 256 per 512px
  tile, longest edge capped at 2048px, unknown dimensions 1024. Sampled
  frames, encoded as PNG `image_url` parts, are budgeted through this same
  path with their transmitted dimensions — no new estimator is needed for
  sampled video. Provider-reported usage remains authoritative.

### 4.4 Provider adapters and request path

- `providers/adapters/` holds protocol operations only: Strata
  (token-count conversion for its validated text/tool subset; unload),
  vLLM (sleep/wake lifecycle), llama.cpp (router states). Message payloads
  are built by `providers/capabilities.build_chat_payload` and streamed by
  `providers/client.chat_stream`; there is no per-provider message
  transformation layer today. Phase 4 native video will need deliberate
  transformation points, not silent field injection.
- The Strata count adapter explicitly does not represent media; media
  requests fall back (documented in `docs/development/architecture.md`).
  Phase 3/4 must not present a text-only count as video accounting.
- NInfer has no adapter; it is handled as a generic OpenAI-compatible
  endpoint. Its documented Messages/Responses parsers have no verified Chat
  mapping for counting (existing architecture doc).

### 4.5 Session serialization and persistent memory

- `core/session_transport.py`: versioned, allowlisted, HMAC-signed envelope.
  Message content parts are whitelisted to `text` and `image_url`
  (with `url`/`detail` keys only). **Sampled video frames survive sessions
  unchanged as ordinary `image_url` parts.** Native video content parts would
  be dropped by this whitelist; Phase 4 must extend it deliberately.
- 128 MiB session bound (`core/memory.MAX_SESSION_BYTES`) enforced on pack,
  unpack and storage. Persistent storage keeps full stored history with
  revision/digest conflict detection; temporary promotion and omitted-turn
  provenance are independent of media type.

### 4.6 Frontend socket ordering, serialization and migration

- `web/nodes/layouts.mjs` maps node classes to ordered frontend features.
  Node classes whose `comfyClass` starts with `LLM` but are not listed
  automatically receive the `ConnectedText` feature — the new
  `LLMVideoConfig` needs no frontend catalog entry.
- `web/modules/generate-layout.mjs` owns Generate widget ordering, named
  widget serialization (`widgets_values_named`), saved-input-order
  reconstruction (`restoreInputOrder`) and appended-socket restoration
  (`ensurePromptSockets`). Saved graph links refer to exact input indices;
  new sockets must therefore be **appended**, never inserted, and the
  existing reconstruction logic preserves old workflows.
- `web/modules/migration.mjs` holds positional→named widget migration for
  legacy layouts. A new optional input socket on Generate does not shift
  existing widget positions; no new migration marker is expected, but Phase 2
  must verify save/reload/copy/paste/duplication with the existing tests.

### 4.7 Node registry and architecture gates

- `nodes/registry.py` is the explicit catalog (13 nodes today);
  `tests/test_architecture.py::test_public_nodes_in_historical_order`
  asserts the exact class list and `len(node_list()) == 13`. Adding
  `LLMVideoConfig` requires updating that gate deliberately.
- `nodes/generate.py::execute` rejects unexpected inputs via a `**legacy`
  whitelist (`cache_policy`, `console_logs`); the new `video` parameter must
  be declared explicitly.
- `LLMGenerate.fingerprint_inputs` always returns NaN (conservative
  invalidation); video inputs do not change that behaviour.
- `core/generation/preparation.py::settings` copies `model_config` with
  `dict(model_config or {})` — a **shallow** copy. A nested `video_config`
  dict would otherwise be shared by reference between executions; Phase 1
  must treat it as immutable (or deep-copy) to satisfy "do not mutate shared
  configuration dictionaries".
- `core/generation/preparation.py::signature` hashes the structural sampling
  dict (model config minus temperature/top_p/top_k/seed/max_tokens/
  timeout_seconds/max_context). A nested `video_config` key would change this
  signature and therefore invalidate continuation/checkpoint state for
  workflows that share the Model Config — including text-only continuations.
  Phase 3 must decide explicitly how video *preparation* settings relate to
  the structural signature (frames are encoded transcript content; the
  expected contract is that preparation-only changes must not invalidate
  text/image continuation state).
- Both direct and agent paths call `preparation.prepare` exactly once per
  execution and reuse the resulting user `content` list across Agent
  iterations, compatibility retries, structured-output repairs and
  finalization. This is the single integration point that satisfies
  "prepare once per execution, reuse throughout" — no second preparation
  path may be introduced.

## 5. Confirmed architecture decisions

The master plan's decisions are feasible on the installed host as stated:

1. Use the existing ComfyUI `VIDEO` type (`io.Video.Input/Output`).
2. New node `LLMVideoConfig` with custom output type
   `LLM_VIDEO_CONFIG` (`io.Custom`, existing precedent).
3. Video Config connects to Model Config (one optional typed input), not to
   Generate. No video-specific widgets on Generate.
4. Generate receives the video through one optional `VIDEO` socket named
   `video`, appended after existing inputs so saved link indices survive.
5. Preparation settings stay in the video config; provider sampling
   parameters stay in Model Config/Generate as today.
6. Prepare once per Generate execution inside the existing
   `preparation.prepare` path; the prepared representation is immutable and
   execution-local. No global mutable video-processing state.
7. Register through the explicit V3 registry (`nodes/registry.py`), updating
   the architecture test gate.

## 6. LLM Video Config node contract

- Node ID `LLMVideoConfig`, display name `LLM Video Config`, category
  `LLM Client`.
- Single output `video_config` of type `LLM_VIDEO_CONFIG`.
- Widgets (all with schema-level defaults; strict validation in Phase 1):
  `mode` (auto | native | sampled_frames), `sampling` (uniform | fixed_fps),
  `sample_fps` (2.0), `max_frames` (32), `max_resolution` (768),
  `start_time` (0.0), `end_time` (-1.0), `frame_timestamps` (true).
- The node emits a plain validated dict (same pattern as the other config
  nodes); it performs no decoding.
- LLM Model Config gains one optional `video_config` input of type
  `LLM_VIDEO_CONFIG`; all existing widgets, defaults and the `model_config`
  output contract are unchanged. Model Config objects without video settings
  remain valid (absence means automatic defaults).

## 7. Configuration validation and sampling semantics

### 7.1 Numeric ranges (initial contract)

| Setting | Range | Default | Notes |
| --- | --- | --- | --- |
| `mode` | `auto` \| `native` \| `sampled_frames` | `auto` | Explicit `native` fails until Phase 4 qualification (section 10). |
| `sampling` | `uniform` \| `fixed_fps` | `uniform` | |
| `sample_fps` | finite float 0.1–30.0 | 2.0 | Target temporal density; matches Strata's upstream default of 2 FPS. |
| `max_frames` | integer 1–32 | 32 | Upper bound equals the existing combined 32-image safety limit; frames share that budget with reference images. |
| `max_resolution` | integer 64–16384 | 768 | Longest transmitted edge; aspect ratio preserved (existing `image_max_size` semantics). |
| `start_time` | finite float ≥ 0 | 0.0 | Logical timeline (section 7.3). |
| `end_time` | `-1.0` or finite float > `start_time` | -1.0 | `-1.0` means "to the end". Reversed or non-finite segments rejected. |
| `frame_timestamps` | boolean | true | Emit per-frame timestamp text parts. |

Validation rejects invalid types, booleans where numbers are expected,
non-finite values, negative durations, reversed segments, and unsupported
combinations. Validation happens at node execution (strictly) and is
re-checked defensively where the config is consumed; nested dicts are never
mutated in place.

### 7.2 Sampling semantics

- **Uniform.** Compute the desired count from the requested segment length
  and `sample_fps`; cap at the available frame budget (32 minus any reference
  images already attached, per Phase 2). When capped, lower the effective
  density rather than truncating coverage: frames still span the complete
  selected segment. Report the actual sampled timestamps and the effective
  sampling rate.
- **Fixed-FPS.** Maintain the requested temporal spacing exactly. If the
  segment requires more frames than the budget allows, fail with an actionable
  explanation (segment length, requested FPS, budget); never silently switch
  to uniform.
- All sampling is deterministic for the same source and configuration: same
  selected frames, same timestamps, same PNG bytes.
- Selection uses actual presentation timestamps where available; in-memory
  CFR sources derive timestamps from the validated frame rate and frame
  indices; VFR sources use per-frame PTS; duplicate/edge cases resolve
  deterministically (documented in Phase 1).

### 7.3 Logical timeline contract

`start_time`/`end_time` are expressed on the video's **logical timeline**:
position 0 is the first displayed second of the `VIDEO` object as the graph
sees it, and the timeline spans `get_duration()` seconds.

- `VideoFromFile` with an existing trim window: user offsets are added to the
  active trim window start; internal PTS comparisons use absolute file time.
- `VideoFromList`: chunks are laid out sequentially from 0; a segment may
  cross chunk boundaries, and per-chunk decoding respects each chunk's own
  trim window.
- `VideoFromComponents`: timeline is `0 .. frame_count / frame_rate`.
- Reported frame timestamps (to the model and in stats) are logical-timeline
  timestamps, so they match what a viewer of the VIDEO object would see.
- Frames outside the selected segment are never decoded or transmitted: the
  decode window is bounded to the segment PTS range and decoding starts with
  a seek where safe.

## 8. Prepared-video representation (immutable)

Produced once per Generate execution by the new `services/video.py`; consumed
by message construction, context budgeting and stats. Contract:

- **Source description:** representation kind (`file`, `tensor`, `composed`),
  source dimensions, source duration, frame rate, active trim window, and
  (file-backed) container format.
- **Selected segment:** start/end in logical seconds, actual source duration.
- **Frames:** an ordered immutable sequence of frame records, each with:
  logical timestamp, original `(width, height)`, transmitted `(width, height)`,
  encoded PNG bytes and encoded byte count.
- **Sampling record:** requested mode/sampling, effective sampling frequency,
  actual frame count, and any applied budget reductions.
- **Totals:** total encoded bytes.
- **Excluded by construction:** decoder objects, open file handles, upstream
  tensors, mutable temporary paths, audio. Nothing in the representation
  references live resources; containers and decoders are opened and closed
  inside preparation only.
- Immutability: built once, then frozen (tuples/immutable mappings); passed
  by reference through the execution; no global registry, cache or
  mutable module state. Cancellation is checked between frames using the
  existing interrupt callback pattern.

## 9. Initial resource budgets (conservative)

| Budget | Value | Basis |
| --- | --- | --- |
| Combined media attachments | 32 `image_url` parts per request turn | Existing `MAX_IMAGES`; sampled frames consume this shared budget (e.g. 4 reference images leave 28 frames). |
| `max_frames` ceiling | 32 | Same limit; Phase 2 enforces the combined check. |
| Encoded payload | Shared 128 MiB serialized request limit | Existing `MAX_REQUEST_BYTES` / `validate_request_size`; no separate video allowance. |
| Session storage | Unchanged 128 MiB | Existing `MAX_SESSION_BYTES`; frames are stored as ordinary encoded image parts. |
| Decode retention | Only selected frames | Per-frame CPU transfer; no full-video materialization; bounded decode window with seek. |
| Working set estimate | ≈ selected_frames × (W×H×3) + PNG buffers | At defaults (32 frames, 768 long edge) ≈ 54 MB decoded worst case; measured in Phase 5. |
| GPU | None attributed to preparation | PyAV decode and PNG encoding are CPU-side; GPU-resident source tensors are transferred per selected frame only. |
| Source probing | Metadata first; bounded decode-count fallback documented | `get_duration`/`get_frame_count` last-resort whole-stream decode cost (section 3.6.5) acknowledged before use. |
| Provider image limits | Existing `validate_image_limit` across complete request | Sampled frames are `image_url` parts; historical media counted; no silent attachment removal. |

These are ceilings, not targets; Phase 5 measures actual preparation duration,
peak CPU RAM, GPU attribution, request size and context consumption.

## 10. Native versus sampled-frame capability contract

### 10.1 Three-valued capability model

Image support and native video support are represented separately, each as:

- **Confirmed supported** — positive qualification evidence exists for the
  exact provider/model/endpoint combination.
- **Confirmed unsupported** — the server positively rejects or documents
  absence.
- **Unknown / unverified** — no evidence either way.

Rules:

1. Native video support is never inferred from model family, vision support,
   or generic OpenAI-compatible compatibility. An HTTP 200 response does not
   prove the video was consumed.
2. Sampled frames require only image-input capability and follow the existing
   vision policy (known text-only models reject before inference; unknown
   capability defers to the provider). Sampled video is never advertised as
   confirmed video support.
3. Phase 4 qualification requires controlled videos with distinct scenes,
   changing content, known ordering/timestamps and content not inferable from
   text; plus provider-side decode/visual-token evidence where available.
   A phase recorded without qualified native providers is partial or blocked.
4. No automatic retry of a submitted native request as sampled frames.

### 10.2 Current provider evidence (researched 2026-12-14)

| Provider | Video transport evidence | Status for this feature |
| --- | --- | --- |
| **Strata — historical proposal, corrected in Phase 4** | PR #1327 "serve: opt-in finite video input" was **closed without merging on 2026-10-12** in favor of #1609, which is **open as rechecked 2026-12-15**. The following are #1327 proposal details only: opt-in `vision.video.enabled`; encoder/engine profile `qwen4_exp_16x2x2_2560_v1`; OpenAI `video_url`, Anthropic/Responses `input_video`, Qwen `video`; FFmpeg/FFprobe executables and Pillow; fixed timestamp grid; proposed defaults 2 FPS, 600 s clip, 1024 frames, 32768 source frames, 256 MiB source/RGB, 4 GiB decoder output, 65536 visual rows, 512 MiB wire, 600 s deadline; no per-request sampling/resolution override or expanded video count estimate. | **Not an established released or installed native contract.** See the correction above, PR #1609 and silent-drop issue #9027. Do not implement speculative Strata transport or infer support from images/model/HTTP 200. |
| **vLLM** | OpenAI-compatible server accepts a `video_url` content part (a vLLM extension to the Chat Completions schema) with a remote URL or base64 data URL; optional media UUID caching; fetch failures return HTTP 422; video decoding requires server-side dependencies; the model must support video. Documented at docs.vllm.ai (stable + latest, retrieved 2026-12-14). | Documented native transport shape; **not configured on this host**. Phase 4 qualification would need a running vLLM with a video-capable model. |
| **llama.cpp** | libmtmd supports image/audio/video. llama-server chat accepts an `input_video` content part (`data` raw base64 or `url`); the OpenAI-standard `video_url` alias and `data:video/*` URIs were **merged 2026-09-23** (PR #27921, commit `057494f`). Video decoding is an external FFmpeg subprocess (user-installed `ffmpeg` or `--video-ffmpeg-dir`); multimodal remains experimental and requires an mmproj with video support. Server README documents the part shapes. | Transport shape confirmed upstream; the host has several llama.cpp endpoints but their builds/versions and mmproj presence are unverified. Phase 4 must probe the installed servers; older builds reject `video_url` (pre-PR behaviour) and would need `input_video` with raw base64. |
| **NInfer** | Requires `--vision` at server start. Accepts image and video data URLs (HTTP(S) URLs only with `--media-urls`); video containers MP4/MOV/WebM/Matroska/animated GIF; codecs H.264/HEVC/AV1/VP8/VP9/MPEG-4 Part 2. Server-side sampling defaults: 2.0 FPS, min 4 / max 768 frames, 600 s max duration, bounded encoded-media bytes. Per-model processors differ (Gemma 4: 32 evenly sampled frames at 70 soft tokens each; DeepSeek-V4.1 accepts images only). Documented in ninfer-all docs (retrieved 2026-12-14). | Documented native transport with server-controlled sampling; **not configured on this host**. Client-requested FPS/frame control is not established — Phase 4 must not pretend client sampling settings were obeyed. |
| Other OpenAI-compatible endpoints | No standard video content part exists in the OpenAI Chat Completions schema; `video_url` support is a per-server extension. | Unknown unless positively qualified; sampled frames only (when image-capable). |

### 10.3 Mode resolution semantics (Phase 4 target contract)

- **auto:** native only when support is positively established for the
  selected provider/model and the requested configuration is compatible;
  otherwise sampled frames when image input is supported; the selected
  representation is surfaced through diagnostics.
- **native:** requires qualified native handling; fails clearly when
  unsupported or unverified; never silently substitutes sampled frames.
  Until Phase 4 qualification, explicit `native` fails everywhere.
- **sampled_frames:** always the established sampled-frame pipeline; no
  native content parts.

## 11. Files and subsystems affected per phase

### Phase 1 — Video Config and bounded preparation

- New: `nodes/video_config.py` (node + `LLM_VIDEO_CONFIG` custom type),
  `services/video.py` (source inspection, timeline validation, sampling,
  bounded decode, resize/encode via the existing PNG convention, prepared
  metadata), `docs/development/video-support/phase-01-video-preparation.md`.
- Modified: `nodes/config.py` (optional `video_config` input on LLM Model
  Config), `nodes/registry.py` (catalog append), `tests/test_architecture.py`
  (node count/order gate), registration and UI tests
  (`tests/test_registration_http.py`, `tests/test_registration_scenarios.py`,
  `tests/test_ui_registration.cjs` as applicable), new
  `tests/test_video*.py` fixtures/cases.
- Frontend: no catalog change required (`LLM`-prefixed classes get
  `ConnectedText` automatically); verify only.

### Phase 2 — Sampled-frame generation integration

- Modified: `nodes/generate.py` (appended optional `video` VIDEO input;
  explicit execute parameter), `core/generation/preparation.py` (prepare video
  once; combine with image content; vision policy gating),
  `services/images.py` (shared encoding reuse; combined 32-part budget),
  `services/video.py` (frame → timestamped content parts),
  `core/stats.py` / execution-stage reporting (video stage, attachment
  accounting), `core/context.py` only if the existing allowance needs a
  documented adjustment (expected: none — frames are `image_url` parts).
- Unchanged by design: output socket order/types, text-only and image-only
  payload construction, `validate_image_limit` (frames count automatically),
  request size limit.
- Docs: `docs/development/video-support/phase-02-sampled-generation.md`,
  updates to `docs/multiple-images.md` or a new user guide as decided.

### Phase 3 — Sessions, memory and KV-cache continuity

- Modified (as needed): `core/session_transport.py` (expected: no change —
  sampled frames are existing `image_url` parts; verification instead),
  `core/generation/preparation.py::signature` (explicit decision on nested
  video settings vs structural signature), `core/memory.py` (verification of
  size/promotion semantics with media), compatibility signature tests.
- Qualification: deterministic video fixtures for stable encoding, order,
  prefix compatibility and measured provider cache reuse (separate from
  structural compatibility).

### Phase 4 — Native video provider support

- Modified: `providers/capabilities.py` + a video capability module
  (three-valued model), `providers/discovery.py` (optional advertised video
  capability), `providers/client.py` (deliberate per-provider request
  transformation points), provider adapters (Strata first candidate),
  `core/session_transport.py` (strict native video part whitelist),
  `core/context.py` (adapter-aware native video accounting),
  `services/video.py` (immutable native bytes representation with MIME/codec/
  duration/size validation).
- Qualification harness per section 10.1 rule 3.

### Phase 5 — Final integration and live qualification

- `examples/` reusable workflows (basic video analysis; video-generation
  review with session inheritance), `docs/video-support.md` complete user
  guide, `docs/development/video-support/phase-05-final-qualification.md`,
  consolidated implementation report, permanent evidence under
  `docs/development/video-support/evidence/phase-XX/` (Git-trackable; current
  `.gitignore` does not exclude `docs/`). Browser verification via Chrome and
  Playwright MCP on isolated test workflows.

## 12. Risks and open items for Phase 1

1. **Structural signature interaction** (section 4.7): nested video settings
   must not invalidate text/image continuation state. The exact exclusion
   rule is a Phase 1 decision that Phase 3 verifies.
2. **Shallow config copy** in `preparation.settings`: Phase 1 must make the
   nested video config immutable at the node boundary.
3. **Combined image budget arithmetic** (reference images + frames vs the 32
   limit) must be defined before Phase 1 encoding defaults are finalised;
   Phase 1 prepares the full `max_frames` selection, Phase 2 applies the
   combined availability check at message construction.
4. **`VideoFromList.videos` is not ABC-guaranteed**: gate the composed-chunk
   path on `isinstance` and fail clearly otherwise (section 3.6.6).
5. **Installed Strata/llama.cpp versions** on this host are unverified for
   video profiles; Phase 4 starts with probing, not assumptions.
6. **VFR and rotation edge cases**: the host decoder applies rotation per
   frame; sampled timestamps must remain monotonic on the logical timeline.
   Phase 1 tests include VFR and one-frame sources.
7. **Audio** is present in `VideoComponents` and in file containers; the
   service must never demux or transmit it (deferred enhancements list).

## 13. Evidence log

- Host probes: Python 3.13.7 venv; `av` 17.1.0; `torch` 2.12.1+cu130;
  `numpy` 2.4.6; `Pillow` 12.3.0; `torchvision` 0.27.1+cu130;
  `comfyui-frontend-package` 1.58.5 (captured
  `evidence/phase-00/host-environment.txt`).
- Host source anchors: `comfy_api/latest/_io.py` (VIDEO registration),
  `comfy_api/latest/_input/video_types.py` (ABC),
  `comfy_api/latest/_input_impl/video_types.py` (three implementations),
  `comfy_extras/nodes_video.py` (built-in nodes).
- Repo anchors: `services/images.py`, `providers/discovery.py`,
  `providers/capabilities.py`, `core/context.py`, `core/session_transport.py`,
  `core/memory.py`, `core/generation/{preparation,direct,agent}.py`,
  `nodes/{config,generate,registry}.py`, `web/nodes/layouts.mjs`,
  `web/modules/{generate-layout,migration}.mjs`,
  `tests/test_architecture.py`.
- Provider research (retrieved 2026-12-14): original Strata PR #1327/#1609
  status classifications were incorrect; see the preserved claims and verified
  2026-12-15 correction above. vLLM multimodal docs (stable/latest);
  llama.cpp multimodal docs, server README, PR #27921 (merged 2026-09-23,
  commit `057494f`); NInfer serving/CLI/Gemma-4 docs.
- Local provider capability cache inspected with secrets redacted; only
  profiles, model ids and capability flags recorded.
