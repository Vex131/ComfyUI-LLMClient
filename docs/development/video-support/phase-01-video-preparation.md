# Phase 1 — Video Config and bounded video preparation

Status: Phase 1 complete. Automated/resource qualification, independent review
and user-confirmed restarted-host/browser acceptance passed.
Date: 2026-12-14.

**External-review status:** the status and measurements below are the historical
Phase 1 implementation record. Subsequent external review identified decoder-loop
retention undercounting and missing archive screenshots. Both corrections are
complete and focused independent review passed; see `phase-01-corrections.md`.
Phase 1 is ready for external re-review, not authorization to begin Phase 2.

## Scope and Phase 0 amendments

This phase adds reusable configuration and an independently qualified local
preparation service, not video inference. Generate's inputs and four STRING
outputs remain unchanged. No provider capability discovery, native submission,
session content-part whitelist, compaction, persistent memory, stats, Debug
Config or Live stats contract changes are authorized.

The explicit independent-review amendments at the beginning of
`phase-00-architecture.md` govern this implementation:

| Finding | Correction |
| --- | --- |
| R-001 | 4096 transmitted-edge ceiling, separate source/decode limits, incremental Base64-aware budgets and measured native working memory; the historical ≈54 MB figure is not a memory limit |
| R-002 | Requested grid and actual existing-frame timestamps are distinct; deterministic nearest-frame selection, earlier ties, chronological deduplication, no interpolation |
| R-003 | Bounded keyframe pre-roll is permitted; no out-of-segment prepared frames; logical trims/crops/orientation/origins must be preserved |
| R-004 | Apply external effective frame and transport budgets before selection; uniform preserves coverage, fixed-FPS rejects insufficient allowance |

Historical Phase 0 audit findings and evidence have not been removed.

## Public configuration architecture

```text
LLM Video Config --video_config--> LLM Model Config --model_config--> LLM Generate
```

`LLMVideoConfig` is appended after the thirteen historical registrations. Display
name **LLM Video Config**, category **LLM Client**, exactly one output named
`video_config`, type `LLM_VIDEO_CONFIG` using module-level `io.Custom`.
It receives no video and performs no decoding. The Model Config socket is
optional and appended after all existing schema inputs.

| Widget | Default | Allowed values |
| --- | --- | --- |
| mode | auto | auto, native, sampled_frames |
| sampling | uniform | uniform, fixed_fps |
| sample_fps | 2.0 | finite number, 0.1–30.0 |
| max_frames | 32 | integer, 1–32 |
| max_resolution | 768 | integer longest edge, 64–4096 |
| start_time | 0.0 | finite nonnegative logical seconds |
| end_time | -1.0 | -1 or finite logical seconds greater than start |
| frame_timestamps | true | boolean |

Aspect ratio is preserved without upscaling. FPS requests density, not
interpolation; max_frames is an upper bound, not a promise. Segment end is
exclusive; -1 resolves to video end. Native is valid configuration, but
preparation must reject it until Phase 4 qualification.

### Validation and object isolation

`services/video_config.py` owns the frozen `VideoSettings`, defaults and strict
resolver. An absent whole configuration requests defaults. An explicitly supplied
dictionary must have exactly all eight fields. Reject unknown/missing keys,
wrong types, booleans as numbers, nonfinite values, fractional/inexact types for
integer fields, invalid enums/ranges and empty/reversed segments. Even internal
`VideoSettings` values are revalidated at consumption.

The node emits a fresh validated dictionary. Model Config stores another
normalized defensive copy only when connected. Disconnected Model Config keeps
its exact old output shape, without a nested default dictionary.
`copy_model_settings` validates/copies nested video settings at both
`preparation.settings` and `preparation.prepare`, isolating separate nodes and
executions. No global mutable execution settings are introduced.

### Structural compatibility and provider separation

The only new exclusion in `preparation.signature` is `video_config`. Every
pre-existing inclusion/exclusion and JSON/hash convention remains unchanged.
Regression tests compare the exact historical signature algorithm for both
direct and Agent representations, vary every video field, and preserve
checkpoint, usage-anchor, chat/Agent signature and live-continuation state.
Unrelated structural fields remain significant.

Consumer audit: direct generation, Agent execution and its closing/summary/
discovery paths construct provider parameters through the existing
`providers/capabilities.py::build_chat_payload` explicit allowlist. Context,
timeout, image preparation and diagnostics consumers read named fields.
No consumer expands the entire Model Config or sampling dictionary into a
request. No provider implementation changed. Captured local HTTP requests prove
text-only and image-only payload equality with/without Video Config in direct
and Agent modes; explicit unused native configuration does not trigger media
preparation. These tests submit to a local synthetic HTTP responder, not an LLM.

## Installed-host audit

`tests/qualify_video_host_config.py` uses the installed host interpreter and real
V3 schema classes, without starting a server or inference. Versions exactly
match Phase 0: ComfyUI 0.45.6, frontend 1.58.5, Python 3.13.7, PyAV 17.1.0,
torch 2.12.1+cu130, numpy 2.4.6, Pillow 12.3.0.

The four required host sources were inspected directly. Phase 0 did not retain
source hashes, so a byte-for-byte historical comparison cannot be claimed.
Current hashes and offline schema/transform audit are preserved in
`evidence/phase-01/host-compatibility.json`. VIDEO registration and the three
concrete source implementations remain as audited.

Important host constraints: file duration/frame-count methods have unrestricted
fallbacks; ABC metadata may materialize; file `get_stream_source` resets shared
BytesIO cursors; crop is display-coordinate, after counterclockwise frame
rotation; list construction may already encode non-file chunks upstream.

## Preparation service and source paths

Public internal entry point:

```python
prepare_video(video, video_config=None, *,
              available_frames=None, available_bytes=None, interrupt=None)
```

`video_config` is absent/defaults, a complete normalized dictionary, or
`VideoSettings`; all forms pass through the same validator. Caller budgets
are nonnegative integers, never booleans/floats. The effective frame allowance is
`min(max_frames, 32, available_frames)` (absent caller allowance means 32).
Zero frame/byte allowances fail before source inspection. `available_bytes`
means exact Base64 expansion plus a conservative 256-byte per-frame representation
allowance, capped at 128 MiB. It is not a complete serialized-request budget.
`auto` resolves to `sampled_frames`; explicit `native` fails, never substitutes.

Source adapters classify the three exact installed concrete implementations
before accessing metadata. Unsupported subclasses fail without ABC calls.
The source adapter intentionally depends on the qualified host's private stored
file/components/trim/crop fields; host-interface qualification is required after
host changes. No aggregate `get_components` or `get_stream_source` is used.

- **File:** independently owned path handle or zero-copy pinned BytesIO view
  with independent cursor. Metadata supplies duration/dimensions/time base;
  ambiguous or unknown duration fails with a re-encoding remedy, not a hidden
  unbounded fallback. Seek to a preceding keyframe, demux video only, decode
  incrementally, discard pre-roll while checking interruption, select by actual
  PTS and close container/owned handle on all paths.
- **Tensor:** inspect stored BHWC references and validated frame rate/dimensions;
  derive logical timestamps from rational index/rate. Only selected individual
  frames transfer to CPU, never a full or selected batch. Values must be finite
  floating-point [0,1]. No upstream tensor is modified.
- **Composed:** inspect supported chunks individually, accumulate rational
  logical offsets and stream eligible chunk windows in order. Per-chunk metadata
  preserves heterogeneous sizes/rates; no concatenation or aggregate encode.

### Logical timeline and transformation policy

Stream PTS origin is subtracted before applying upstream trim and composed
offsets. Negative host trim starts resolve relative to metadata duration.
Configured offsets are relative to the already-trimmed logical object. Explicit
end beyond duration is an error, not silent clipping; start at/beyond duration
and segments without eligible source frames fail clearly.

Eligibility is `[start, end)`. Source rotation follows the host's
counterclockwise quadrants, followed by host-normalized display-coordinate crop.
Per-frame metadata retains source/display/transmitted dimensions and transform
details. Missing, duplicate or decreasing PTS fails rather than inventing VFR
timestamps from average frame rate.

### Sampling algorithms and truthful metadata

All target arithmetic uses `Fraction` rather than accumulated floating-point
steps. Desired count is `ceil(segment_duration * requested_fps)`, at least one
for a nonempty segment.

Uniform reduces count to the effective allowance before decoding. Multiple
targets evenly span both segment endpoints; the final end target is not eligible
source content and resolves to an existing frame before the exclusive boundary.
A single target uses the midpoint. This preserves complete-segment coverage,
not a dense first-N subset.

Fixed-FPS constructs `start + k/fps` strictly before end. If desired count
exceeds allowance, fail with duration/FPS/count/allowance and remedies. Do not
change frequency, mode or segment. Source selection streams nearest eligible
preceding/following candidates; equal-distance ties choose earlier. Repeated
source identities are emitted only on their first target and remain chronological.
There is no interpolation or fabricated duplicate density.

The immutable output preserves the full requested target grid, requested count
and FPS, allowance, unique count, actual logical timestamps, actual density
`unique_count / segment_duration`, frame-budget reduction and duplicate reduction
separately. Timestamp-label preference does not remove actual timestamp metadata.

### Encoding and immutable output

Selected frames become PNG bytes immediately; no selected raw-frame collection
is retained. Ordinary IMAGE encoding is unchanged. File frames do not traverse
the float32 ComfyUI IMAGE path. Untransformed oversized file frames resize through
PyAV reformat before RGB/RGBA array conversion where practical; rotated/cropped
and tensor frames use Pillow LANCZOS after the display transformation. Both
preserve aspect ratio, round each edge with a minimum of one and do not upscale.

Grayscale, RGB and RGBA tensor frames preserve their channel semantics;
separate host alpha becomes PNG alpha, including grayscale expansion to RGB.
Supplying separate alpha with RGBA is rejected as ambiguous. Paletted file
alpha is retained through RGBA. Unsupported file HDR/float color transformations
and host HDR/HDR PQ component color spaces fail rather than silently
misrepresenting color.

Frozen `PreparedVideo`, `VideoChunkMetadata` and `PreparedFrame` records contain
only immutable scalars, tuples and PNG bytes: source/chunk/segment information,
sampling records, logical timestamps and diagnostic identities, dimensions,
PNG/Base64/wire totals, timings and bounded decode counters. They contain no
decoder, open handle, tensor, raw audio or mutable historical file reference.

### Effective resource safety limits

| Resource | Effective limit / policy |
| --- | --- |
| Configured/effective selected frames | 32 maximum; caller allowance can only reduce it |
| Transmitted longest edge | Default 768; maximum 4096; no upscaling |
| Source width / height | Each ≤8192 pixels |
| Decoded source pixels per frame | ≤16,777,216, independently of transmitted edge |
| Retained raw decoded selection candidates | At most two; combined plane bytes ≤128 MiB |
| Individual tensor frame | ≤128 MiB using conservative conversion-width accounting |
| Decode/scan work per preparation | ≤32,768 frames and ≤64,000,000,000 pixels |
| Demux work | ≤131,072 packets per file decoding pass |
| Input reads | ≤2 GiB per source open; ≤1 MiB per read |
| Composed source chunks | ≤1024 |
| Encoded transport-equivalent media | `min(caller bytes, 128 MiB)`; Base64 plus 256 bytes/frame |
| Session transport ceiling | Existing 128 MiB, unchanged |
| Decoder parallelism / preparation device | One codec thread; CPU processing |
| Duration-discovery fallback | None: trustworthy metadata required; decoded probe frames zero |
| Audio | Not demuxed, decoded, extracted or returned |

Limits are ceilings, not guarantees about total process memory. Codec buffers,
native reformat/conversion, encoding temporaries, compressed output and runtime
memory add to the candidate byte limit. The ≈16.8M source-pixel limit prevents
oversized conversion allocations but is not a complete native decoder bound.
Actual decoded dimensions are checked before conversion. Byte totals use
`4 * ((PNG_bytes + 2) // 3)` and are checked cumulatively after each encoded frame.
Failure is atomic: no silently truncated output, retries or automatic resampling.

### Cancellation and resource ownership

Interrupt checks cover metadata and source I/O, packets, discarded pre-roll,
eligible frames, chunk transitions, individual CPU transfers, resizing, encoding
and return. Exceptions are propagated; containers and owned cursors close in
`finally` paths. A native call already in progress is not immediately
interruptible. Caller-owned BytesIO remains open and its cursor unchanged;
concurrent readers get independent pinned cursors. Its owner must not modify
the buffer while preparation holds an exported view. No persistent cache or
decoder background service is introduced.

## Actual fixtures, determinism and resource qualification

Trackable generators in `tests/video_fixtures.py` construct controlled local
media; no private videos are retained. Tests verify decoded frame identities and
spatial content, not just counts: CFR/VFR/nonzero origins, inter-frame GOP
pre-roll, trim/crop, rotation plus audio, odd dimensions, paletted alpha,
BytesIO concurrency, CPU and a small CUDA tensor, fractional frame rates,
heterogeneous composed chunks and explicit malformed-source rejection.
Spies cover prohibited materialization, per-frame transfers, incremental budget
failure, cancellation and decoder cleanup. Repeated preparation compares actual
timestamps/identities, PNG content, sizes and byte totals in the same environment.

`video-rss-synthetic.json` records isolated-process RSS sampled every 2 ms
during preparation, after fixtures/upstream sources exist. This captures native
decoder/image allocations, unlike Python-only allocation tracking. Sampled peaks
may miss brief maxima; they are measured observations, not certified upper bounds.
The long FFV1 cases are deliberately low-detail and low-FPS; they qualify memory
retention with duration, not normal high-FPS decode throughput. Metadata/probe,
decode and resize/encode timings and retained-plane counters are included.

Representative measured results (uniform, requested 2 FPS; transmitted file
frames 768×432 in these landscape cases):

| Source | Duration s | FPS | Requested targets | Allowance | Unique | Actual timestamp range s | Transmitted | PNG bytes | Base64 bytes | Prep s | Additional sampled RSS bytes |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| File FFV1 720p | 20 | 2 | 40 | 32 | 32 | 0–19.75 | 768×432 | 58,598 | 78,152 | 0.7716 | 12,500,992 |
| File FFV1 720p | 90 | 2 | 180 | 32 | 32 | 0–89 | 768×432 | 58,598 | 78,152 | 0.8567 | 12,554,240 |
| File FFV1 720p | 300 | 2 | 600 | 32 | 32 | 0–298 | 768×432 | 58,598 | 78,152 | 1.1799 | 12,554,240 |
| File FFV1 1080p | 2 | 2 | 4 | 32 | 3 | 0–1.5 | 768×432 | 4,999 | 6,668 | 0.0732 | 19,374,080 |
| File FFV1 4K | 2 | 2 | 4 | 32 | 3 | 0–1.5 | 768×432 | 4,999 | 6,668 | 0.3507 | 73,371,648 |
| High-detail tensor 720p | 4 | 2 | 8 | 32 | 7 | 0–3.5 | 768×432 | 6,745,760 | 8,994,356 | 0.4682 | 17,285,120 |

The three 32-frame file workloads observed two retained decoded candidates and
7,372,800 candidate plane bytes, while decoded frame counts increased
80 → 90 → 150. These observations do not show retention proportional to complete
video duration. They do not imply constant decoding time or cover all codecs.
The 100-byte high-detail transport allowance failed atomically as intended.
The refreshed observations above follow the reference-lifetime corrections.
They supersede preliminary measurements and are not certified maxima.

`video-determinism.json` records two identical preparations each for file,
VFR/nonzero-origin, trim/crop, tensor and composed sources. It includes actual
PNG SHA-256 values, identities/timestamps, dimensions, byte totals and sampling
metadata. Timing fields are intentionally excluded from equality comparisons.

## Regression, independent review and browser gates

Initial full run: 771 Python tests, one stale expected Model Config schema-field
set failure, one opt-in Windows credential-vault smoke skip; no actual test errors.
That expected set was deliberately updated for the appended optional socket.
The follow-up focused delta plus configuration/preparation suite passed 39/39.
After independent-review fixes, the authoritative aggregate passed:
**773 Python tests: 772 passed, zero failures/errors, one skipped**.
The sole skip is the explicitly opt-in Windows credential-manager smoke test;
it is not video behavior accepted without testing. **Frontend: 119 passed,
zero failures/skips.** Exact commands, logs, skip reason and unchanged source
hashes are in `regressions.json` and `regression-{python,frontend}.txt`.

Independent review directly inspected source and ran the 39-test focused suite.
Two major findings were confirmed and corrected: stale decoded-frame references
could outlive two-candidate accounting; tensor HDR/HDR PQ color spaces needed
explicit rejection. Root released stale sampler/consumer references and added
a WeakSet object-lifetime regression, plus actual-host HDR rejection tests before
transfer. Independent focused recheck ran nine tests, all passed, and returned
`pass` with no remaining findings. See `independent-review.md`.

The actual question tool requested restart confirmation after tests, resource
qualification and independent review. The user selected **Restarted — continue**.
No automatic stop/restart/relaunch was performed.

### Installed-host and Chrome acceptance

The restarted host at `http://127.0.0.1:8189` exposes fourteen extension nodes.
`registration.json` records actual `/object_info` for Video Config, Model Config
and Generate; `registration-summary.json` checks registry count and unchanged
Generate socket names/types. Chrome used an isolated browser context and local
test workflows. The original browser tab was not changed; the owned test tab
was closed afterward. No workflow was queued or real inference submitted.

| Acceptance | Actual observation / evidence |
| --- | --- |
| Category and registration | Node Library search shows LLM Video Config beneath LLM Client; `browser-library.{txt,png}` |
| Eight widgets and typed sockets | Actual rendered default widgets and ranges, one `LLM_VIDEO_CONFIG` output and optional Model Config input; `browser-initial.json`, `browser-default-widgets.png` |
| Shared-node fan-out | One Video Config → two Model Config nodes; one Model Config → two Generate nodes; four accepted links in `browser-config-sharing.png` |
| Existing workflow compatibility | Legacy Model Config without video socket retained all five custom widget values and two outgoing links; `browser-legacy-model.json` |
| Existing converted-widget link | A legacy temperature FLOAT socket link was restored by name to its correct new socket index with outgoing Model Config links intact; `browser-legacy-connected-widget.json` |
| Workflow save/load | Serialized fixture and loaded graph have matching values/inputs/outputs/links; `browser-workflow-roundtrip.json` |
| Actual page reload | Five test nodes and four links plus custom values survive navigation/reload and the unsaved-workflow confirmation; `browser-page-reload.json` |
| Duplication and copy/paste | Video Config clone retains values/type; pasted Video Config/Model Config pair retains values and its internal typed connection; `browser-copy-duplicate.json` |
| Undo/redo | Actual Ctrl+Z/Ctrl+Y restored graph from 8 → 5 → 8 nodes with values and three video-config links intact; duplicate-plus-paste mutations formed one native history entry; `browser-undo-redo.json` |
| Phase boundary | Generate has no video/video_config socket; output, reasoning, session, stats remain STRING; registration evidence |

The host emitted existing missing optional userdata/autocomplete resource 404s,
third-party Crystools message errors and extension deprecation warnings.
No LLM Video Config error occurred during the acceptance actions.

### Permanent evidence inventory and integrity

All evidence lives in `docs/development/video-support/evidence/phase-01/`:

- `host-compatibility.json`: qualified versions, host hashes and offline schemas.
- `registration{,-summary}.json`: restarted host public contracts.
- `browser-*.json`, `browser-library.txt`, three `browser-*.png`: actual Chrome
  category/defaults/sharing/legacy/save-reload/clipboard/undo observations.
- `video-rss-synthetic.json`, `video-resource-notes.md`: measured native RSS,
  timings, counters, byte accounting and methodology/limitations.
- `video-determinism.json`: repeated hashes and stable selected-frame metadata.
- `regressions.json`, `regression-{python,frontend}.txt`: final exact counts,
  source hashes and full logs.
- `independent-review.md`: initial findings, source fixes and passing recheck.
- `README.md`, `verify_evidence.py`, `integrity.json`: reproduction and final
  source/evidence hash and Git-ignore checks.

Evidence is Git-trackable, not automatically staged, and contains no private
user video, real provider response or credentials. The source-integrity helper
verifies the final aggregate's recorded runtime/test hashes after browser
acceptance; documentation-only additions do not alter runtime evidence.

### Remaining supported-path limitations

- Native video preparation and all video inference remain unavailable.
- No tone mapping: file HDR/float formats and HDR/HDR PQ components fail clearly.
- A trustworthy metadata duration is required. Unknown video duration in
  multi-stream containers is rejected rather than using audio/container duration.
- A packet returning more than one decoded frame fails closed under the initial
  raw-candidate policy. Some codec/reordering combinations therefore require
  upstream re-encoding; this phase does not claim universal container/codec support.
- Limits are work/retention boundaries, not an OS-enforced process-memory cap.
  Long-file measurements qualify synthetic low-FPS FFV1, not every codec/GOP.
- Rotation fixture generation uses an already installed FFmpeg executable in
  tests only. Runtime preparation uses PyAV and has no executable dependency.
- Private host storage fields are intentionally version-qualified; host upgrades
  require repeating the source/interface audit.
- Native calls are interruptible only at surrounding callback checkpoints.

## Phase 2 handover boundary

1. Resolve `model_config.get("video_config")` through `resolve_video_config`.
   Keep the shared node dictionary untouched; no default nested dictionary needs
   to be injected into legacy Model Config objects.
2. Calculate remaining attachment allowance from the existing 32-image ceiling,
   connected reference images, complete-request historical media and any reliable
   provider limit. Pass the resulting effective integer as `available_frames`;
   do not prepare 32 and drop excess afterward.
3. Calculate remaining complete-request encoded capacity before preparation.
   Pass a conservative remaining Base64/wire-equivalent integer as
   `available_bytes`. Account separately for reference images, existing history,
   prompts/tools, JSON overhead and optional timestamp labels. The service's
   per-frame 256-byte allowance does not replace complete-request serialization.
4. Invoke `prepare_video` once within the existing per-execution preparation
   boundary, using the established interrupt callback. Keep the immutable result
   execution-local and reuse it across Agent iterations, provider compatibility
   retries, structured-output repairs and finalization.
5. Convert `prepared.frames`, already chronological, from `png_bytes` to the
   existing PNG Base64 `image_url` content parts. If `frame_timestamps` is true,
   add logical timestamp text with each frame; never label raw container PTS.
   If false, omit labels without deleting internal timing metadata.
6. Include every transmitted frame in existing image attachment checks and
   visual-token estimation using transmitted dimensions. Do not count Base64 as
   text tokens or claim provider-native video token counts.
7. Store the chronological text/image parts in canonical session history so
   inherited and persistent sessions retain actual visual content, not mutable
   paths or source objects. Preserve existing history projection, context
   checkpoints and request/session size validation.
8. Run final existing complete-request serialized size and provider image-limit
   gates before submission. Preparation has neither the complete request nor
   authority to silently remove content to make it fit.

These are handover requirements only. Phase 1 adds no Generate VIDEO input,
no provider content-part construction, no Direct/Agent video consumption, no
native transport and no session whitelist or context-compaction changes.

## Change inventory

- New runtime: `nodes/video_config.py`,
  `services/{video_config,video_sampling,video}.py`.
- Narrow runtime changes: `nodes/config.py`, `nodes/registry.py`,
  `core/generation/preparation.py`.
- Regression changes: `tests/test_architecture.py`, `tests/test_generate.py`,
  `tests/test_timeouts.py`, `tests/test_ui_registration.cjs`;
  new `tests/test_video_{config,sampling,preparation}.py`,
  `tests/video_fixtures.py`,
  `tests/qualify_video_{host_config,preparation,determinism,regressions}.py`.
- Documentation: this report, Phase 0 amendments, `docs/nodes.md`,
  `docs/development/testing.md` and permanent `evidence/phase-01/`.
- Intentionally unchanged: `nodes/generate.py`, `nodes/debug_config.py`,
  provider code, ordinary image encoding, context/session/memory behavior and
  frontend runtime source.

No Git staging, commit, push, reset or destructive action was performed.

## External-review corrections — decoder ownership and archive completeness

This section supersedes the historical retention and archive-completeness
acceptance claims above. Full details and permanent evidence are in
`phase-01-corrections.md` and `evidence/phase-01/corrections/`.

**External R-001:** the actual `_iter_frames` packet list and frame local retained
an obsolete exclusive-end/discarded frame while another chunk began pre-roll.
The actual decoder reproduction observed three live decoded objects although
sampler-only diagnostics reported two. The original sampler `selected` and
consumer `candidate` deletions were valid but insufficient and are preserved.

The decoder now empties the packet collection immediately and clears each frame
before the next packet/demux advance or source close, including error/cancel
paths. The timing wrapper, sampler and consumer close their nested generators
and clear yielded references explicitly; encoding cleanup and source-open
interruption handling also release their owned references/resources. Unique
execution-local `id → plane bytes` accounting observes decoder frames before
filtering and unions them with legitimate sampler candidates. It includes
pre-roll and exclusive-end frames without retaining frames for accounting.
The two-frame and 128 MiB raw limits, all other resource ceilings, sampling
algorithm and public `prepare_video` interface are unchanged.

The authenticated old review ZIP supplies the exact original source modules,
matching historical regression hashes. Running the same actual-decoder
regression against old/current implementations records the expected old failure
(three) and current pass (two), with 80-byte maximum in the small-plane fixture.
A 134,217,729-byte candidate/pre-roll combination is rejected under the original
134,217,728-byte ceiling. Independent close-boundary observers verify discarded
frame release, empty packets, no-eligible/multiple-pre-roll chunks and
failure/cancellation cleanup. Focused actual-decoder tests: 8 passed.

Twelve deterministic comparisons against the original implementation preserve
targets, selected identities/timestamps, PNG hashes, dimensions and byte/sampling
metadata. Refreshed process-level measurements cover 20/90/300-second 720p files,
a true pre-roll trim, two trimmed composed chunks and a 4K file. Maximum
application-retained raw count is two throughout; raw bytes are 7,372,800 for
the FFV1 720p cases, 2,764,800 for MPEG-4 trim/composition and 66,355,200 for 4K.
The new trim/composition workloads independently record 5/10 pre-roll frames.
Additional sampled RSS is 11.88 / 11.87 / 11.95 / 9.83 / 9.90 / 70.96 MiB,
respectively. No RSS improvement or certified total memory cap is claimed.

**External R-002:** all three original browser PNGs exist, are readable and match
their original manifest hashes. The actual old ZIP omitted them because the
local exporter explicitly skips all PNG files, not because of Git ignore rules
or untracked-file omission. Preserve the originals. The documented narrow export
`tests/qualify_video_corrections.py archive` retains general image exclusions with
exact exceptions for these three permanent artifacts and verifies actual ZIP
entries and hashes. The evidence verifier now validates required existing
entries and rejects missing evidence rather than silently dropping it.

Final aggregate: **786 Python passed / 1 opt-in credential-manager skip /
0 failures or errors (787 total); frontend 119 passed / 0 failures or skips**.
Source hashes were unchanged during the gate. Focused independent review
inspected the actual implementation/evidence, independently passed the eight
actual-decoder tests and strict verifier, checked ZIP integrity/screenshot
presence, and returned **pass, findings `[]`**. Final integrity covers 212 source
hashes and 42 permanent evidence files; the actual repacked review ZIP contains
all three original PNGs and all required manifest/source entries with matching
hashes. No blocking or substantive finding remains.

Installed-host qualification uses fresh installed-ComfyUI Python processes with
the real supported `VideoInput` classes. It needs no server restart and does not
claim the existing running server has reloaded corrected code. Original browser
artifacts are recovered, so no browser acceptance matrix or workflow submission
is repeated. No real inference, automatic restart or Phase 2 work occurred.
