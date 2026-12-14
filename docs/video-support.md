# Sampled-frame video

Connect **Load Video** or **Create Video** to LLM Generate's optional native
**VIDEO** socket. Select an image-capable model. Direct and Agent modes use
chronological sampled PNG frames; the original video and audio are not sent.
IMAGE and supported documents can be supplied at the same time.

```text
LLM Video Config → LLM Model Config → LLM Generate
Load Video / Create Video ── VIDEO ──→ LLM Generate
```

Video Config is optional. Defaults are automatic sampled frames, uniform
sampling at a requested 2 FPS, at most 32 frames, 768-pixel longest transmitted
edge, whole logical segment, and timestamp labels enabled. Explicit `native`
mode fails; it never silently falls back. Without connected video, these
preparation settings have no effect on text/image requests.

## Sampling and limits

- Reference images and new frames share **32 attachments per current turn**.
  Provider-advertised complete-request image limits can reduce the remaining
  allowance further, including outgoing historical images.
- Uniform sampling reduces density before selection while covering the selected
  segment. Fixed-FPS rejects a requested grid that cannot fit; it never changes
  sampling strategy, truncates the segment, or duplicates frames.
- Frames use actual logical timestamps after upstream trims/composition, not raw
  container timestamps. Existing unique frames are selected; actual density can
  differ from the requested grid.
- The concise summary identifies sampled observations, segment and density
  reductions. Timestamp labels can be disabled without changing frame order.
- Request and session limits remain **128 MiB** each. Final complete-request
  validation remains necessary after preparation. Context consumption is a
  separate resource; visual-token estimates are advisory.

If capacity is exhausted, reduce reference images, requested FPS or duration;
manage retained context through existing authorized mechanisms; or choose a
provider/model with a larger supported allowance. Frames are not silently
discarded to make a request fit.

## Sessions and privacy

Canonical sessions retain inline encoded images, chronological labels and
sampling text, not decoder objects, video sources or mutable source paths.
Inherited frames are reused without decoding or encoding them again. Media can
make sessions much larger, and relevant history is sent to the selected provider.
Ordinary stats count frames as image attachments without adding video-specific
lines.

Memory controls persistence, not inheritance. OFF/OFF retains temporary history;
OFF/ON promotes the initial temporary history once. An inherited persistent
identity wins over a downstream local selector. In ON/OFF/ON chains, every turn
remains available in flight, but the middle temporary turn is not saved.
Persisted frames do not require their original source file.

Session outputs are process-signed: after restarting ComfyUI, re-execute the
upstream node instead of reusing an old session string. Saved memory remains
available. Receiving models must permit the images actually present in the
outgoing request; unsupported inherited media is not silently discarded.

KV-cache continuation is automatic and best effort. Structural compatibility
does not guarantee residency or a cache hit, and a miss does not stop generation.
Agent/multiple-request boundaries remain conservatively unverified even when the
provider reports cached tokens.

This is sampled visual understanding—not native video transport, audio
understanding, or continuous motion observation. Phase 3 automated, reviewed and
installed-host qualification is documented with provider-cache and Agent limits.

Implementation and qualification status:
`docs/development/video-support/phase-03-video-sessions.md`.

## Native-video investigation

Phase 4 stopped at the investigation boundary: no available installed
provider/model has positively established native support. Initial Strata
metadata reported `Strata 0.1.77` and images, but exposed no native-video
capability/profile/budgets in the inspected metadata. Other configured endpoints
returned no usable metadata; vLLM and NInfer are not configured. The final safe
probe returned Strata health only; its model/version observation is preserved
separately. Missing metadata is unverified, not confirmed unsupported.

Strata PR #1327 was closed, not merged; replacement #1609 remains open.
HTTP 200 and image support do not prove video consumption (upstream issue #9027).
No native transport or configuration was enabled. `native` still fails clearly;
`auto` and `sampled_frames` retain the accepted sampled path.

Findings and exact references:
`docs/development/video-support/phase-04-native-providers.md`.
