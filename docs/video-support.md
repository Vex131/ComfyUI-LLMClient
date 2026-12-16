# Sampled-frame video

Connect **Load Video** or **Create Video** directly to Generate's native
ComfyUI **VIDEO** socket. Connect optional **LLM Video Config** through **LLM
Model Config**:

```text
LLM Video Config → LLM Model Config → LLM Generate
Load Video / Create Video ── VIDEO ──→ LLM Generate
```

The provider receives chronological PNG frames as image content, not the source
video. Audio is never demuxed or sent. Use an image-capable model. Sampling is a
set of visual observations, not continuous motion understanding; do not infer
events between frames. IMAGE references and supported documents can accompany
the video.

## Video Config V2

V2 is the default when Video Config is absent. `mode=auto` resolves to sampled
frames. Explicit `native` is deferred and fails. The settings node itself does
not decode video; its output connects only to Model Config. A shared config can
feed several models, but does not share execution state or sessions.

| Setting | Default | Meaning |
| --- | --- | --- |
| `sampling` | `smart_adaptive` | `all_frames`, `fixed_fps`, `fixed_interval`, `uniform_count`, `scene_detection`, `adaptive_motion`, or `smart_adaptive`. |
| `sample_fps` | 2.0 | Requested rate for `fixed_fps`; any positive finite rate is accepted. Source frames are selected, never interpolated. |
| `interval_seconds` | 5.0 | Positive interval for `fixed_interval`. |
| `target_frames` | 128 | Positive requested count spread across the segment for `uniform_count`. |
| `minimum_fps` / `maximum_fps` | 0.1 / 2.0 | Density bounds for content-aware sampling; minimum must not exceed maximum. |
| `scene_sensitivity` / `motion_sensitivity` | 0.5 / 0.5 | Active content detector sensitivity in [0, 1]. |
| `remove_duplicates` | method-dependent | False for Fixed FPS, Fixed Interval and Uniform Count; true for content-aware methods. Explicit selections override the applicable default. Disabled and inapplicable for All Frames. |
| `context_overflow` | `reduce_frames` | `error`, `reduce_frames`, `reduce_resolution`, or `balanced` response to a context/frame budget. |
| `max_resolution` | 768 | Longest transmitted edge. `0` preserves original resolution; positive caps do not upscale. |
| `min_resolution` | 256 | Minimum longest edge for resolution-reduction policies. |
| `start_time` / `end_time` | 0 / -1 | Inclusive start and exclusive end on the transformed logical timeline; -1 means source end. |
| `frame_timestamps` | true | Adds logical timestamps to request text; internal timing remains available when disabled. |

Strategy controls follow the selected sampling method in the UI:

| Sampling method | Additional controls | Intended use |
| --- | --- | --- |
| All Frames | None | Exact frame-by-frame inspection of short clips, including identical consecutive frames. |
| Fixed FPS | `sample_fps` | Predictable timing for choreography, gestures and animation. |
| Fixed Interval | `interval_seconds` | Sparse observations of long recordings, surveillance or construction progress. |
| Uniform Count | `target_frames` | A predictable quantity distributed over logical elapsed time, independent of source FPS. |
| Scene Detection | `minimum_fps`, `maximum_fps`, `scene_sensitivity` | Distinct shots, compositions and visual environments rather than dense action coverage. |
| Adaptive Motion | `minimum_fps`, `maximum_fps`, `motion_sensitivity` | Movement progression, including slowly accumulated displacement. |
| Smart Adaptive | Both sensitivities and density bounds | Combined full-video, visual-scene and motion representation under a context budget. |

Common controls are mode, sampling, overflow policy, maximum resolution, segment
start/end and timestamp labels. Duplicate removal is offered except for All
Frames. Minimum resolution is shown only for Reduce Resolution or Balanced.
When a connected controlling input has an unknown runtime value, the frontend
conservatively exposes potentially applicable controls. The node has no version
field, frame allowance, or upgrade button.

Linked or inactive values are preserved, not cleared. `all_frames` can be very expensive:
it requests every eligible source frame and remains subject to independent
provider attachment/context restrictions and host allocation safeguards.

Content-aware processing uses small CPU-side RGB previews and no additional AI
model or GPU allocation:

* **Scene Detection** combines color distributions, spatial color histograms,
  coarse composition and spatial edge maps. Adjacent changes and cumulative
  distance from a scene anchor form visual intervals before representative
  selection. Exposure/structure quality and temporal centrality favor interior
  frames instead of blank or fading boundaries.
* **Adaptive Motion** estimates bounded global camera translation and local
  block displacement, compensates uniform exposure shifts, and accumulates
  apparent movement over time. It allocates observations to progression rather
  than using the scene-sensitivity control.
* **Smart Adaptive** combines baseline coverage and scene representatives with
  motion, novelty, representative quality and elapsed time. Constrained budgets
  reserve slots for distinct scene representatives and movement before filling
  logical-time gaps; smaller reductions also use time-aware candidate buckets.
  It is not a simple OR between scene and motion thresholds.

These are classical visual heuristics, not semantic scene recognition. The
small preview and bounded translation search can miss fine detail, large
camera displacements, subtle motion or visually similar environments.
Global translation compensation is not reliable camera/subject separation:
camera-only movement can still trigger motion selections. Reported motion means
apparent visual progression, not proven subject activity.

Maximum density is a real constraint, including for short visual scenes.
When two candidates are closer than `1 / maximum_fps`, deterministic selection
must omit one rather than silently exceed that density. The initial eligible
frame anchors coverage; an ending frame is not guaranteed if it conflicts with
an accepted candidate. A very small context budget can instead prioritize a
distinct scene representative over endpoint coverage. Context reduction can omit additional scenes and motion
stages. Review represented/omitted scene counts rather than assuming complete
scene coverage from the method name.

The default workflow template demonstrates adaptive sampling. Importable
single-purpose workflows and guidance for common setups are in
[`examples/video/`](../examples/video/README.md).

### Choosing a method

* **Short clips / animation inspection:** All Frames when every frame matters;
  select Error to prevent an automatic loss of temporal detail. Use a short
  segment and an adequate context capacity.
* **Fast action, dancing and choreography:** Fixed FPS gives a predictable timing
  grid. Adaptive Motion is intended to spend more observations on movement
  progression; it cannot identify actions or poses semantically.
* **Slow motion:** Fixed FPS is the safest predictable baseline. Apparent-motion
  analysis can accumulate gradual visual displacement but cannot reliably
  identify cinematic slow motion.
* **Movies and environmental transitions:** Scene Detection targets visual
  shot/composition representation. Similar-looking locations can remain
  indistinguishable; continuous camera movement is not proof of a semantic
  location change.
* **Long recordings:** Fixed Interval provides an easily interpreted sparse
  schedule; Uniform Count gives a predictable quantity covering the segment.
* **General video understanding:** Smart Adaptive is intended to combine visual
  scene representation, movement and temporal coverage. Inspect the actual
  submitted count and reported omissions when context is tight.

Classical visual analysis is not an AI understanding model. Camera pan, shake,
occlusion, lighting, blur and compression can affect apparent motion or scene
boundaries. A frame budget may be too small to represent every short scene or
movement stage; no sampler can guarantee observation of unsampled events.

## Budget behavior and context

V2 planning requires either reliable active serving capacity from the provider
or an explicit **LLM Context Management** `max_context` target, even when
automatic compaction is off. The effective capacity cannot exceed known reliable
serving capacity. Planning accounts for the baseline request (history, inherited
media, references, readable files, tools, schema and other request content) and
the configured output-token reserve. Conservative fallback planning retains a
15% capacity uncertainty allowance or a larger explicit Context Management
margin. An equivalent authoritative count of the complete prepared multimodal
request takes precedence over a larger generic estimate; cached input still
occupies context. With compaction enabled, eligible older history is compacted
before video decode when needed.

Visual-token costs are approximate planning estimates, not provider counts or a
guarantee the provider will accept the request. The generic conservative estimate
is 256 base tokens plus 256 per 512-pixel tile, without an implicit 2048-pixel
cap. No verified model-specific visual formula is currently provided; the
implementation does not guess one from a model name. The existing llama.cpp
complete-request counter can be authoritative for an identified compatible
instance and a successfully counted equivalent prepared request. Strata and
vLLM text-only counting paths do not establish exact multimodal usage; generic
providers use the conservative fallback. Unsupported request shapes and counter
failure retain conservative safeguards. Final transformed requests are checked
again before dispatch. No estimate alone establishes exact visual usage.

Counting an initially prepared candidate can avoid unnecessary generic-estimate
reduction. If that candidate overflows or counting becomes unavailable, fitting
may require bounded additional preparation under the selected policy. This is
not a provider-generation retry and must not replay completed Agent tools.

Overflow policies apply to V2 media fitting:

* `error` does not adapt frame count or resolution.
* `reduce_frames` spreads a reduced set using actual logical timestamps across the
  selected segment (default), not candidate-list positions. Uneven source FPS
  therefore does not give a high-FPS interval disproportionate coverage.
* `reduce_resolution` reduces resolution down to `min_resolution`.
* `balanced` first reduces resolution modestly, then reduces frame count as
  needed. A policy cannot bypass hard resource limits.

Frame and image attachments share any explicit user attachment allowance, with
provider complete-request limits enforced separately. There is no extension-wide
32-image, 32-frame or 128-MiB request/session content ceiling. Encoded payload and
serialization allocations are checked against current host memory headroom.
Resolution reduction may lower visual context and encoded bytes, but does not
eliminate necessary scene/motion analysis. Media fitting does not silently
truncate or itself retry generation. Existing bounded context-overflow recovery
can compact eligible history and retry a provider request without replaying
completed Agent tools.

## Sources, limits, and privacy

Supported sources are ComfyUI's built-in file, tensor-components and composed
video implementations. File duration metadata must be trustworthy; tensors
transfer only selected frames to CPU; composed inputs follow logical chunk
order. Unsupported implementations, invalid timestamps, unsupported color
formats, unknown duration and empty intervals fail explicitly. Codec/container
coverage is not universal. HDR/float transforms and audio are unsupported; no
automatic tone mapping or guessed duration is used.

V2 has no fixed cumulative source-duration or total decoded-frame ceiling.
Eligible single-file temporal requests can seek backward to keyframes and
decode preroll to the nearest actual presentation timestamp, rather than
indexing the entire source first. Ambiguous seeks fall back to sequential
selection. This optimization is not universal: composed sources, unsupported
timelines and analysis-dependent requests may require the sequential path.
Sparse decoding reports an unknown eligible source count rather than inventing
one from nominal FPS.

Sequential processing uses a temporary disk-backed SQLite frame index and CPU
preview analysis, with automatic index cleanup; it does not retain every decoded
source frame in memory. Processing time and temporary-disk use therefore grow
with the source and selected interval. Each individual allocation is checked
against representable size and available host memory with headroom; decode
candidates are released as scanning proceeds. Selected attachments, provider
frame allowances, context, encoded payload, request/session serialization and
host memory remain independent constraints. Long clips can still be slow or exhaust available disk,
memory, or provider/context budget.

Only selected PNG frames and associated text are sent. Memory-enabled canonical
sessions retain exact frame content, not the source video. Persistent storage
deduplicates identical inline image references into content-addressed sidecar
files and reconstructs the exact image content when loading; the source video is
not needed. Session data is unencrypted under
`ComfyUI/user/llmclient/sessions`. Runtime signed session outputs do not survive
a ComfyUI restart; re-execute upstream Generate while saved memory remains
available.

## Current workflows and qualification

Video Config accepts only its current sixteen settings. There is no historical frame allowance, version field, upgrade button, or automatic workflow conversion. Recreate obsolete Video Config nodes and choose the desired sampling method and overflow policy explicitly.

Sampled-frame processing is the implemented path. Native provider video is
**DEFERRED**; native investigation is **blocked at investigation**, and explicit
`native` fails. Audio is outside scope. Current end-to-end qualification remains
**PARTIAL** until all current release gates complete; historical PASS records
are not current verification. See [architecture](development/architecture.md)
and [testing](development/testing.md#video-support-qualification-status) for
current boundaries.
