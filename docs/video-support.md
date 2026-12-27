# Sampled-frame video

Connect Load Video or Create Video to Generate's **VIDEO** input. Connect
**LLM Video Config → LLM Model Config → LLM Generate** for optional settings.
The provider receives chronological lossless PNG images, not native video.
Audio is never submitted. Native provider video transport remains **DEFERRED**.
Separate Visual RAG can index images and sampled video frames; see
[Multimodal retrieval](multimodal-retrieval.md). This retrieval path does not
change the generation-provider attachment contract described here.

## Current sampling catalog

| Method | Purpose | Controls |
| --- | --- | --- |
| All Frames (`all_frames`) | Exact source-frame fidelity for short clips, subtle movement and animation inspection | No sampling controls |
| Fixed temporal (`fixed_fps`, default) | Predictable observations at a rate or interval, independent of clip length | `sampling_unit` and its active numeric field |
| Uniform Count (`uniform_count`) | A requested quantity spread over the whole segment, including beginning and ending coverage when at least two source frames are available | `target_frames` |

All methods select existing source frames with logical presentation timestamps.
They never interpolate or manufacture duplicate source frames. Nearest-frame
ties choose the earlier frame. Uniform Count uses elapsed time, not frame-list
positions; this matters for variable-frame-rate and composed sources. Its count
is a user target, not an extension-wide limit. Source availability can lower it.

Fixed temporal sampling uses `sampling_unit=fps` for frames per second or
`interval_seconds` for seconds between observations. For example, 0.2 FPS and
one frame every five seconds express the same grid. Only the active numeric
field affects execution. Unlike Uniform Count, the rate stays constant as the
segment length changes and does not promise an ending observation.

All Frames preserves every eligible original frame, including visually identical
frames, unless **Reduce Frames** or **Balanced** explicitly authorizes temporal
reduction. Use **Error** when that loss is unacceptable. Reduced All Frames is
not full frame-by-frame fidelity; inspect the reported submitted count.

### Removed methods

Fixed Interval is consolidated into Fixed temporal; there is one implementation.
Scene Detection, Adaptive Motion and Smart Adaptive are no longer supported.
The real Sintel baseline showed specific useful examples but did not establish
repeatable equal-budget environment or movement-progression advantages.
Smart Adaptive additionally failed preparation scaling (3,021.44 seconds and
three further 900-second timeouts) and produced 34.71-second gaps at 270 frames.
Those results do not justify an exposed intelligent default. Removal is not a
claim that temporal sampling detects scenes or subject motion.

No replacement intelligent sampler is qualified. Semantic scene recognition,
camera/subject separation and automatic action detection are not offered.
The baseline report and frozen annotations remain historical evidence; they are
not fresh qualification of changed code.

## Settings and conditional controls

| Setting | Default | Meaning |
| --- | --- | --- |
| `mode` | `auto` | Auto or sampled frames; explicit native requests fail |
| `sampling` | `fixed_fps` | One of the three methods above |
| `sampling_unit` | `fps` | Fixed temporal units: `fps` or `interval_seconds` |
| `sample_fps` | 2.0 | Positive finite frames/second, active only with FPS units |
| `interval_seconds` | 5.0 | Positive finite seconds/frame, active only with interval units |
| `target_frames` | 128 | Positive requested count, active only with Uniform Count |
| `remove_duplicates` | false | Optional visual near-duplicate removal; unavailable for All Frames |
| `context_overflow` | `reduce_frames` | Error, Reduce Frames, Reduce Resolution or Balanced |
| `max_megapixels` | 0.5 | Maximum pixel area per transmitted frame, in millions of pixels; 0 preserves original dimensions; never upscales |
| `min_megapixels` | 0.05 | Minimum automatic area limit; visible only for spatial reduction policies; naturally smaller frames are not upscaled |
| `start_time` / `end_time` | 0 / -1 | Inclusive start and exclusive end in logical seconds; -1 means source end |
| `frame_timestamps` | true | Includes timestamp text; internal timing remains when disabled |
| `calibrate_frame_tokens` | false | Calibrates token budgeting using frames from the connected video. Sends separate sample requests when needed; reuses compatible saved results. No video input means no calibration requests. Requests may consume inference time or API credits. |

Megapixels mean pixel **area per frame**, not height, longest edge, or total
pixels across the video. Both Image and Video Config use the same area fit,
preserving aspect ratio and rounding dimensions down within the limit, without
upscaling, padding or a multiple-of-32 requirement. A 1440 × 600 frame becomes
1095 × 456 at 0.5 MP and remains unchanged at 1 MP. Megapixels do not specify an
exact token budget. Positive limits must allow at least one pixel (0.000001 MP).
Recreate old pixel-based config nodes; there is no compatibility sizing mode.

Visual duplicate removal is off because similar frames can contain important slow
movement. Optional removal protects beginning and ending observations but can
remove intermediate progression and requires preview work. It is not semantic
redundancy detection. All Frames never applies it.

Only requested temporal candidates participate in duplicate decisions. Decoder
preroll and timestamp-indexing frames do not generate previews. Candidates are
compared chronologically with the last retained candidate using the existing
lightweight CPU threshold, before any remaining policy-permitted fitting.
There are no all-pairs comparisons or new sensitivity controls. Session-side
exact media deduplication is a separate storage/request concern.

Controls update immediately with method, unit and policy. Hidden inactive numeric
values are normalized before validation and cannot influence preparation.
The node retains its identity and existing sockets. There are no sensitivities,
version widget, max_frames, upgrade button, aliases or workflow migrations.
Obsolete configurations require manual correction or node recreation.

## Context and overflow

Preparation requires reliable active serving context or a positive explicit
Context Management target. The effective target cannot exceed known serving
capacity. Planning includes projected conversation history (including cached
media), system/user text, references, workflow context, tools, schema, timestamp
and wrapper text, and explicit output reservation. Cached tokens still occupy
context.

Authoritative equivalent complete multimodal request counts take precedence.
Images and video share visual estimation and compatible saved calibration.
Text-only counters are not exact
visual accounting. Without stronger evidence, the generic allowance remains
256 base tokens plus 256 per 512-pixel tile at transmitted dimensions.
Generic estimates are advisory only: they cannot reject a video or reduce its
frame count or resolution. Only compatible results from `calibrate_frame_tokens`
(including saved results) may enforce estimated token budgets. Failed or
unavailable calibration leaves estimates advisory. Confirmed provider-native
complete request counts and provider frame/host byte limits remain enforced.
Live input/context statistics show only provider counts or measurements, not
heuristic visual estimates. The final video block omits visual-token estimates
and token budgets, suppresses repeated frame counts and rates, and reports
unavailable calibration simply as `unverified` without a zero-probe suffix.
No universal 261-token-per-frame formula is used. No model-family substring establishes an
exact vision tokenizer. Calibration is conservative, dimension- and
identity-specific, and remains an estimate. `calibrate_frame_tokens` defaults OFF
and authorizes extra inference only for actual newly prepared VIDEO. OFF sends no
probes; verified native counting and saved compatible estimates remain available.
ON prefers complete native counts, then saved evidence, then bounded isolated
representative-frame probes before final context fitting. It does not change the
sampler or increase a requested frame count. It never recalibrates an inherited
video or IMAGE-only input.

Qualification is adapter-specific, not universal. Official OpenAI Chat and the
inspected Strata Qwen4 0.1.77 API support bounded empirical calibration. Strata
requires matching live model, engine/build, vision and template metadata; its
text-only counter does not disable calibration. Other versions/families and
unqualified endpoints retain generic estimates and a diagnostic reason.
Six probes check repetition and two-frame scaling. The saved bound includes the
whole single-frame prompt plus 20%, with timestamp and request uncertainty
allowances additional. Probes have no conversation, tools or task instructions
and are excluded from sessions and final-request usage.

Saved numeric estimates survive client restart and are endpoint/model/revision/
preprocessing/dimension-specific; discovery refresh does not invalidate them.
Strata's engine contract and template digest also identify its serving path.
Complete known model/processor revisions expire after 30 days; unknown or partial
revisions after three days. Same-name replacements or unreported processor
changes can remain undetected until expiry. No arbitrary-resolution extrapolation
or binary attestation is claimed. See [context accounting](context-and-memory.md).

Conservative fallback retains a 15% context uncertainty allowance or a larger
configured management margin. When output reservation is unknown, authoritative
video fitting also retains that headroom; it is not presented as an invented
output limit. Explicit output limits are never silently lowered.

Equivalent-count fitting brackets overflowing candidates and refines a successful
fit with bounded additional counts instead of accepting the first halved budget.
Counting is not generation; completed Agent tool effects are never replayed.
Provider constraints, host memory limits and context capacity remain separate.

* **Error:** no temporal or spatial compromise.
* **Reduce Frames:** lower temporal density across the segment; retain resolution.
* **Reduce Resolution:** lower spatial detail to the permitted floor; retain frames.
* **Balanced:** permit modest spatial reduction and temporal reduction, spending
  further permitted spatial detail when needed for a minimal representation.

No policy silently truncates the end of the selected segment or bypasses genuine
provider/resource limits. Naturally sparse requests are not expanded to fill
context. Uncalibrated requests may still exceed the provider's actual context;
the provider can reject them.
Neither calibration nor native counting guarantees a particular utilization.

## Resources, sources and sessions

Supported sources are ComfyUI file, tensor-component and composed VIDEO objects.
Unsupported formats, unknown duration, invalid timestamps and empty segments fail
explicitly. HDR/float transforms and automatic tone mapping are not supported.
Codec and container support is not universal.

Nearby sparse targets share a decoder pass rather than independently repeating
backward seeks. Ambiguous seeking retains a safe sequential fallback. Tensor
sources can use arithmetic access. Temporary disk-backed indexes are cleaned up;
the whole decoded video is not retained in memory. Dynamic allocation guards
reserve host-memory headroom rather than imposing arbitrary source-duration,
frame-count or attachment limits.

Video preparation uses the optimized CPU media stack. There is no processing
device selector, dedicated CUDA path or hardware-decoder admission subsystem.
This does not disable GPU inference: the selected LLM provider still owns model
execution and visual understanding.

Only current selected PNGs and text are prepared. Inherited sessions preserve
their exact previously submitted content, timestamps, frame/message ordering and
instructions without re-encoding or reading the source video again. Persistent
sessions use lossless content-addressed sidecars; they are unencrypted under
`ComfyUI/user/llmclient/sessions`. Signed runtime session outputs do not survive a
ComfyUI restart; saved sessions remain available through the selector.

With memory enabled and a stable hidden node owner, the same Generate node can reuse an unchanged connected
video already saved in its persistent conversation, including through an
up-to-date persistent session input. Built-in file, buffered, component and
composed sources are compared by content and active Video Config settings,
not Python object identity. Hashing reads source bytes or tensor frames but does
not decode video files; tensor checks use bounded per-frame CPU transfers.
Unknown or changing sources are prepared normally.

The new turn carries a short attachment reference while the exact earlier
frames remain in the projected request. If compaction removes them, their
canonical parts are attached to the current turn instead. Ownership and reuse
records persist with the saved conversation, without retaining source tensors.
Memory-off calls retain normal new-attachment behavior. A receiver with no video
input still sees inherited video frames without rereading or decoding the source;
normal compaction can limit exact historical recall. See
[repeated connected attachments](context-and-memory.md#repeated-connected-attachments).

## Qualification

Qualification is provider- and installation-specific. Passing deterministic
tests does not establish model understanding, precise visual tokenization or
provider-observed KV reuse. An unfamiliar model may initially underutilize
context when no trustworthy complete multimodal count is available.

### Historical GPU comparison (removed implementation)

Historical qualification of the now-removed GPU subsystem passed on the selected RTX 3060 through the
installed ComfyUI executor and actual Video Config selector, without selector
patches or relaxed resource admission. Full 888-second Sintel (1280×544), a
270-frame allowance and 768-pixel output edge passed all six CPU/GPU comparisons:
all three methods, duplicates off/on, with All Frames forcing duplicates off.
Selected identities, timestamps, dimensions, rotation and duplicate decisions
matched exactly. Per-frame RGB limits were mean ≤2, 99th percentile ≤10 and
maximum ≤96; observed worst values were 1.835, 10 and 51.

| Method | Duplicates requested | CPU seconds | GPU seconds |
| --- | --- | ---: | ---: |
| All Frames | off | 101.56 | 91.29 |
| All Frames | on (ignored) | 102.92 | 62.92 |
| Fixed FPS | off | 106.20 | 73.68 |
| Fixed FPS | on | 186.64 | 209.51 |
| Uniform Count | off | 94.44 | 87.38 |
| Uniform Count | on | 282.93 | 183.14 |

These are single fresh-process measurements, not isolated statistical speed
guarantees. GPU was slower in the Fixed FPS duplicate case. CPU area aggregation
was optimized and its two affected cases remeasured; unchanged CUDA measurements
were retained. Peak sampled process RSS was about 861 MiB CPU / 1070 MiB GPU;
peak board VRAM was 2625 MiB including other resident workloads, not a
process-attributed allocation. Peak decoder utilization was 85–99% across GPU
cases. Real-CUDA tests also cover hybrid decoding, cross-process device admission,
ComfyUI/keyboard cancellation and subsequent recovery. General codec/HDR
capabilities outside the documented support policy remain **PARTIAL**.

The historical Sintel baseline used 768 × 326 PNGs and only about 26–27% of a
262,144-token context for dense 270-frame requests. Those measurements motivate
the overhaul; they do not certify a new tokenizer formula or current speedup.
Model grounding failures, including invented content without supplied images,
are separate from sampling defects.

### CPU preparation qualification

A current matched full-Sintel Fixed FPS run (2 FPS requested, 270-frame allowance,
768-pixel longest edge) decoded **34,735 frames**, preserving the optimized
historical work count. All submitted identities, timestamps, dimensions and PNG
hashes matched the historical CPU output exactly. Preparation took 103.19 seconds
versus the historical 106.20 seconds; these single unisolated runs are not a
statistical speed guarantee.

Full-film Uniform Count with 60 requested candidates generated zero previews
with duplicate removal off (33.46 seconds), and exactly 60 previews with it on
(45.80 seconds), removing three candidates and submitting 57. Corresponding
decoded work was 11,115 and 16,395 frames. The measured packet-retention maximum
was three frames / 3,133,440 bytes. Process RSS was sampled after each run, not
certified as a peak. Short-segment runs covered all three methods; All Frames
retained the 72 eligible frames of a three-second segment without duplicate
previews. These measurements qualify preparation only, not model understanding.

See [architecture](development/architecture.md),
[testing](development/testing.md#video-support-qualification-status) and
[current workflow examples](../examples/video/README.md).
