# Sampled-frame video

Connect **Load Video** or **Create Video** directly to LLM Generate's optional
native ComfyUI **VIDEO** socket. Select an image-capable model. Direct and Agent
requests use chronological sampled PNG frames; the original video and its audio
are not sent. IMAGE and supported documents can be supplied at the same time.

```text
LLM Video Config → LLM Model Config → LLM Generate
Load Video / Create Video ── VIDEO ──→ LLM Generate
```

Video Config is optional and connects to Model Config, not Generate. Its eight
settings are:

| Setting | Default | Range / meaning |
| --- | --- | --- |
| `mode` | `auto` | `auto`, `sampled_frames`, or `native`; auto resolves to sampled frames. Explicit native fails until native support is qualified. |
| `sampling` | `uniform` | `uniform` or `fixed_fps`. |
| `sample_fps` | `2.0` | 0.1–30.0 FPS; requested density, not interpolation. |
| `max_frames` | `32` | Integer 1–32; an upper bound, not a guaranteed count. |
| `max_resolution` | `768` | Integer 64–4096; transmitted longest edge, aspect preserved, no upscaling. |
| `start_time` | `0.0` | Finite nonnegative logical seconds after upstream trims/composition. |
| `end_time` | `-1.0` | `-1` means video end; otherwise a finite logical second greater than start. End is exclusive. |
| `frame_timestamps` | `true` | Include logical timestamp labels in request text. Internal timestamps remain available when labels are off. |

Without connected video, these preparation settings do not affect text/image
requests. Configuration is not a provider sampling parameter.
One Video Config may feed several Model Config nodes, and one Model Config may
feed several Generate nodes. Shared settings do not share execution state or
conversation history.

## Sampling, attachments, and resource limits

The desired target count is `ceil(segment_duration * sample_fps)` (at least one
for a nonempty segment). The requested target grid and actual source timestamps
are distinct: frames are selected from existing eligible source frames, with no
interpolation. Duplicate source frames are emitted once, in chronological order;
ties between equally near frames select the earlier frame. Consequently actual
timestamps and density can differ from the requested grid.

- **Uniform** sampling reduces its target count to the effective allowance before
  selection and spreads targets across the full segment. Coverage is retained,
  but density may be lower than requested.
- **Fixed FPS** preserves the requested grid and rejects if its desired count
  exceeds the effective allowance. It does not lower FPS, truncate the segment,
  switch strategy, or duplicate frames.
- Reference images and newly sampled frames share a **32 attachment allowance
  per current turn**. A configured mixed-turn image-count allowance, when
  present, also applies. Reliable provider complete-request image limits may
  further reduce the video allowance, including for projected historical images.
  The 32 current-turn ceiling is not a new total-history limit for image-only
  sessions.
- Final complete-request image and serialized-size checks still apply after
  preparation. Request and session limits remain **128 MiB each**. Preparation
  does not silently discard media to fit.
- Visual-token estimates are advisory, including for context planning: an
  estimate alone does not reject a request. Compatible provider-reported usage
  is authoritative. Base64 image data is not counted as ordinary text. Encoded
  frame size and complete request size are different quantities.

For example, at the default 2 FPS with no competing images or stricter provider
limit:

| Segment duration | Desired targets | Uniform, max 32 | Fixed FPS, max 32 |
| ---: | ---: | --- | --- |
| 5 s | 10 | Up to 10 unique selected frames, spread over the segment | Accepts grid; up to 10 unique source frames |
| 10 s | 20 | Up to 20, full-segment coverage | Accepts grid; up to 20 unique source frames |
| 30 s | 60 | Reduces to at most 32, full-segment coverage | Rejects: 60 targets exceed 32 |
| 90 s | 180 | Reduces to at most 32, full-segment coverage | Rejects: 180 targets exceed 32 |
| 300 s | 600 | Reduces to at most 32, full-segment coverage | Rejects: 600 targets exceed 32 |
| Longer than 300 s | `ceil(duration × 2)` | At most 32, full-segment coverage | Rejects whenever desired targets exceed the effective allowance |

Actual unique source-frame counts may be lower than targets because the source
may not contain a frame near every target. A smaller `max_resolution` reduces
transmitted dimensions and can reduce encoded bytes, but **does not reduce
sequential source decode/scan work**.

At 32 selections, effective densities are at most about 1.07 FPS over 30 seconds,
0.36 FPS over 90 seconds, and 0.11 FPS over five minutes. These are not continuous
observation. A two-hour, 30-FPS file has about 216,000 source frames, far above the
32,768-frame work ceiling even though only 32 frames would be transmitted.
Resolution and pixel-work limits can reject a source sooner. Bounded expanded
tensor tests accept 32,768 scans and reject scan 32,769; at 3840×2160 they accept
7,716 scans and reject the next under the 64-billion-pixel ceiling. These are
scan-boundary tests, not certification of a four-minute 4K codec/file workload.
Select a shorter logical segment, use uniform sampling, reduce reference images,
and use existing authorized context controls rather than assuming arbitrary
long movies will fit.

Preparation has additional independent ceilings; these are safety limits, not a
total-process-memory guarantee:

| Resource | Ceiling / policy |
| --- | --- |
| Selected frames | 32 maximum; caller/provider allowances can lower it |
| Transmitted longest edge | 4096 pixels maximum; default 768; no upscaling |
| Source width and height | 8192 pixels each |
| Decoded source pixels per frame | 16,777,216 |
| Retained raw decoded selection candidates | At most 2; combined plane bytes at most 128 MiB |
| Individual tensor frame | 128 MiB conservative conversion-width accounting |
| Decode/scan work per preparation | 32,768 frames and 64,000,000,000 pixels |
| Demux work | 131,072 packets per file decoding pass |
| Input reads | 2 GiB per source open; 1 MiB per read |
| Composed source chunks | 1024 |
| Encoded transport-equivalent media | At most 128 MiB, and no more than the caller's remaining byte allowance; accounting includes Base64 expansion plus 256 bytes/frame |
| Session and complete request | Existing 128 MiB limit each |
| Decoder / processing | One codec thread; CPU processing |
| Duration discovery | Trustworthy metadata required; no unbounded fallback or decoded probe frames |
| Audio | Not demuxed, decoded, extracted, or returned |

Codec buffers, native conversions, encoder temporaries, allocator behavior and
other request data add to memory use. Sampled RSS observations are measurements,
not certified maxima. Limits fail atomically; there is no automatic retry or
resampling.

## Sources, transforms, and privacy

Supported input paths are the installed ComfyUI file, tensor, and composed
video sources. File sources require trustworthy duration metadata and use
bounded keyframe pre-roll; tensors transfer only selected frames to CPU;
composed sources stream chunks in logical order. Only the supported concrete
host source implementations are accepted. Unknown subclasses, missing or
ambiguous duration, invalid/nonmonotonic timestamps, empty eligible segments,
and unsupported frame/color cases fail clearly rather than using guessed
timestamps or hidden fallbacks. Some container/codec combinations may require
upstream re-encoding; universal codec support is not claimed.
HDR/float color transformations are unsupported; there is no automatic tone
mapping. Packets returning multiple decoded frames fail closed under the
candidate-retention policy. Private host storage fields are version-qualified;
ComfyUI upgrades require interface requalification.

Sampling follows the logical timeline after upstream trims and composed offsets.
Rotation and display-coordinate crop follow ComfyUI's video transforms; configured
times are relative to that transformed logical object. The selected output
contains immutable PNG bytes and timing/diagnostic metadata, not decoder objects,
raw audio, source paths, or mutable source handles. Caller-owned buffers remain
caller-owned.

This is sampled visual understanding—not native video transport, audio
understanding, or continuous motion observation. Frames, prompts, and relevant
history are sent to the configured provider. Canonical sessions retain inline
encoded images and sampling text, not the original video; persisted images do
not require the source file. Session files are unencrypted under
`ComfyUI/user/llmclient/sessions`. Process-signed session output strings are not
reusable after restarting ComfyUI: re-execute the upstream node; saved memory
remains available.
Remote providers may have different retention and privacy policies from local
inference. Selected PNGs and their related text leave ComfyUI for the configured
provider; original audio is never transmitted.

## Sessions and continuation

Memory controls persistence, not inheritance:

| Memory chain | In-flight history | Persistent history |
| --- | --- | --- |
| OFF → OFF | Both turns, including video | None |
| ON → OFF | Both; inherited persistent identity | First turn only |
| OFF → ON | Temporary prefix promoted into destination | Prefix and enabled turn |
| ON → ON | Both; first persistent identity wins | Both, once |
| ON → OFF → ON | All three, including temporary-only video | First and third only |

Inherited frames are reused without decoding or encoding them again. An inherited
persistent identity takes precedence over a downstream local selector. A
temporary middle turn in ON → OFF → ON remains available in flight but is not
saved. Receiving models must allow images actually present in the outgoing
request; incompatible inherited media is not silently removed.

All eight Video Config fields are excluded from structural continuation
signatures: changing preparation settings alone does not invalidate an existing
request prefix or re-prepare inherited frames. Actual provider/model,
instructions, tools, format, and lifecycle changes remain significant.
Session envelopes are process-signed; restarting ComfyUI invalidates old output
strings but does not delete saved canonical history.

KV-cache continuation is automatic and best effort. Structural compatibility
does not guarantee cache residency or a cache hit. Cache misses do not stop
generation. Agent and multiple-request boundaries remain conservatively
unverified even when provider cached-token usage is observed. Visual estimates
alone do not establish context rejection or cache reuse.

## Troubleshooting

- **“native” mode fails:** expected until an installed provider/model has
  positively established a native-video contract. Use `auto` or
  `sampled_frames`; do not infer support from image capability or HTTP success.
- **Model does not support images / vision disabled:** choose an image-capable
  receiving model and permit visual input. This also applies to historical
  sampled media actually included in an outgoing request. Frames are not silently
  discarded. A compatible context checkpoint that legitimately projects out old
  images does not require image capability solely because canonical history
  still retains them.
- **Fixed-FPS budget error:** reduce `sample_fps`, shorten the selected segment,
  or increase available frame allowance within supported limits. Fixed-FPS will
  not lower density automatically. For long clips, uniform sampling covers the
  whole selected segment with up to the available number of frames.
- **Attachment or request-size limit:** reduce reference images, FPS or duration,
  manage retained history through existing authorized session/context controls,
  or select a provider/model with a larger supported allowance. A resolution
  reduction may lower encoded size, but does not reduce sequential decode work.
- **Duration, timestamp, or unsupported-source error:** verify the source has
  trustworthy video duration and valid frames; trim/re-encode unsupported
  containers or use a supported ComfyUI video source. Audio/container duration
  is not substituted for video duration.
- **High preparation work on a long clip:** this path scans/decodes source
  frames sequentially within bounded work ceilings to select targets. Fewer
  output pixels do not make that scan cheaper. Shorten the selected interval or
  use a source with less decode work.
- **Context estimate looks high:** visual-token estimates are advisory, not
  provider usage and not by themselves a rejection. Check provider-reported
  usage and actual request/context errors separately.
- **Context capacity exceeded:** shorten the selected segment or use fewer
  frames/references; lower transmitted resolution to reduce visual context and
  use the existing Context Management controls for eligible older history.
  Current-turn media is preserved during supported overflow recovery.
- **Session size exceeded:** inline images and serialization overhead must fit
  the 128-MiB limit. Start a new conversation or reduce newly supplied media.
  A failed turn is not partially persisted; disabling memory alone does not
  shrink the in-flight session.
- **Structured JSON fails validation:** local enforcement cannot force a model
  to obey JSON-only instructions. Markdown fences are not valid strict JSON.
  Use the existing native/auto JSON enforcement when supported, or improve the
  prompt/model. Invalid output is rejected rather than stripping or silently
  weakening validation; bounded repair requests retain current media.
- **Old session string after restart:** re-execute the upstream Generate node;
  persistent session memory remains available.

Future enhancements (not currently implemented or qualified) may investigate
native provider transport, audio, scene-aware selection, or additional codec
support. No such capability is implied by this guide.

## Qualification status

Phases 1–3 document sampled preparation, generation, sessions, and their bounded
qualification evidence. Phase 4's native-provider investigation remains
deferred/blocked: no installed native transport is positively established, and
explicit `native` still fails. Do not interpret this as a Phase 5 pass or as
unexecuted measurement evidence. Final Phase 5 acceptance status and evidence
are recorded in
[`docs/development/video-support/final-acceptance.md`](development/video-support/final-acceptance.md).

Implementation and historical evidence:
[Phase 1 preparation](development/video-support/phase-01-video-preparation.md),
[Phase 1 corrections](development/video-support/phase-01-corrections.md),
[Phase 2 sampled generation](development/video-support/phase-02-sampled-generation.md),
[Phase 3 sessions](development/video-support/phase-03-video-sessions.md), and
[Phase 4 native-provider investigation](development/video-support/phase-04-native-providers.md).
