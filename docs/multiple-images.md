# Multiple images

Generate uses its optional **IMAGE** socket. Connect a ComfyUI IMAGE
batch, not a list of numbered sockets. All images are sent in batch order in
one user message for **joint analysis**, not independent batch execution.
Single-image messages retain their previous prompt/image formatting.

For example: “Use Image 1 as the character reference and Image 2 as the style
reference.” The client never creates a contact sheet, silently truncates the
batch, or retries a rejected batch with fewer images.

## Settings

Connect **LLM Image Config → LLM Model Config → LLM Generate** to control
submission packaging. These settings apply only to newly connected explicit
IMAGE inputs, never sampled VIDEO frames or inherited session media.
When Image Config is disconnected, defaults apply. Its `image_labels` setting
controls labeling for multiple explicit IMAGE inputs; video timestamps and
inherited media behavior are unchanged.

| Setting | Default | Meaning |
| --- | --- | --- |
| `max_megapixels` | `0` | Maximum pixel area per transmitted image, in millions of pixels. Zero preserves original dimensions; positive values preserve aspect ratio without upscaling. |
| `image_labels` | true | Retains labels for multiple explicit images, in original batch order. |

The shared image service always encodes lossless PNG and preserves alpha from
IMAGE tensors, regardless of source format. It does not add image formats or
encoding/quality/background/detail controls. Encoding uses the existing
float-to-uint8 truncation convention and does not mutate the input; only the
current image is transferred to CPU. Image and Video Config share the same
megapixel sizing rule: `scale = min(1, sqrt(max_megapixels × 1,000,000 / (width × height)))`.
Dimensions round down to whole pixels (minimum one), keeping the transmitted
area within the limit. There is no padding or multiple-of-32 requirement.
For example, a 1440 × 600 image at 0.5 MP becomes 1095 × 456; at 1 MP it stays
1440 × 600. The limit applies independently to each image, not the whole batch,
and is not a token budget. Positive limits must represent at least one pixel
(0.000001 MP). Recreate old pixel-based config nodes; there is no legacy sizing mode.
Resizing uses the shared fixed high-quality downsampling path. Use upstream ComfyUI nodes for cropping, tiling, fit/fill transforms,
stretching, enhancement or other image editing.

The input contract is nonempty `[batch, height, width, channels]` floating-point
data with finite values in `[0,1]`. Supported channel counts are 1, 3 and 4.
Malformed input fails before inference.

## Safety limits

These limits are checked separately from context capacity:

* Provider-advertised complete-request attachment and byte restrictions;
* Host-derived allocation and payload headroom checks, rather than fixed cumulative content caps.

When VIDEO is also connected, V2 computes frame allowance from applicable reliable provider complete-request image limits after reference images, including projected historical images.
There is no universal 32-frame configuration cap: `all_frames` and other
strategies are constrained by the effective per-request allowance and separate
decode, context, payload and serialization limits. Video transmitted-area/source/decode
limits are separate from ordinary IMAGE encoding; see
[Sampled-frame video](video-support.md).

Ordinary IMAGE inputs retain their original dimensions by default; use the
optional submission-size limit or resize upstream if desired. There is no fixed
pixel-dimension or megapixel ceiling. The aggregate encoded
image data is checked against the outbound request byte budget before sending;
the full serialized request (including history) is checked separately. The
provider determines visual token consumption and supported image dimensions.
Very large images may still exceed transport, memory, or provider limits.
Errors identify the failing resource; resize upstream only if necessary.

## Capability and context

Image workflows can use strict schema-free JSON or JSON validated against an
optional supplied schema; structured-output settings do not
change image batching, context protection, or provider capability requirements.
See [Structured output](structured-output.md) for JSON behavior and constraints.

Vision is automatic: known text-only models reject connected images; unknown capabilities allow the provider to decide. There is no extension-wide attachment ceiling. When reliable provider `max_images` metadata is
available, it is checked against the complete prepared outgoing history plus
current attachments—not only the current batch. If that count cannot be
preflighted, it remains unavailable so ordinary old-history compaction can
proceed; it does not authorize dropping images. Final generation never silently
truncates the history or current batch. Without reliable metadata, the
provider's global multi-image limit remains unknown. Select a compatible
model/provider if the server rejects multiple images.

The shared context estimator accumulates a visual allowance for **each**
actual request occurrence using transmitted dimensions, without treating base64
as text. Ordinary images and sampled video use the same compatible calibration
profiles. Verified complete native accounting takes precedence; otherwise,
compatible saved empirical evidence can improve estimates conservatively.
IMAGE-only requests do not issue calibration probes; Video Config's opt-in
calibration applies only while preparing actual new video frames. Unsupported
identities, encodings, detail settings or dimensions retain generic fallback. Text-only counters
may help separate text costs but are never presented as exact image counts.
See [shared accounting and isolation](context-and-memory.md#measured-usage-and-request-planning).

Provider usage remains aggregate: per-image token consumption is not invented.
Statistics show the current attachment count, original/transmitted dimensions,
and aggregate encoded bytes. Repeated Agent iterations reuse the same user
message, not additional copies within each request.

Current images and direct documents remain protected during compaction and
overflow recovery. If confirmed model capacity is insufficient, reduce image
count/dimensions or document context, or choose a larger supported model
context. Transport bytes and visual context tokens are different resources.

## Memory, privacy and caching

Encoded image URLs are deduplicated into immutable content-addressed sidecars,
scoped to each persisted session. Legacy inline session JSON remains readable.
Loading reconstructs the exact image URL, ordering and content before provider
projection. Base64 adds roughly one third over compressed image size; sessions
can still consume substantial disk and request memory. Resource failures preserve
the existing committed file and never silently delete historical images.
The sessions menu's existing deletion action removes the session file and
marks it deleted and removes its media sidecars; this is not secure erasure or deletion from provider systems.

Reopening preserves encoded history without re-encoding it. Historical images
follow the existing checkpoint/compaction policy; the stored transcript is not
rewritten on each execution. Remote providers receive images and any relevant
image history, subject to their retention policies. Ordinary statistics do not
include raw image contents.

Changes to settings for future attachments do not invalidate an otherwise
reusable inherited prefix. Newly attached images use current settings; existing
images retain their exact bytes, labels and order. Stable encoding is structural prefix stability,
**not measured provider KV-cache improvement**. Node-output caching and
provider KV caching remain separate mechanisms.
