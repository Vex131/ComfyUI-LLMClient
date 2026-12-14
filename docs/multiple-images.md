# Multiple images

Generate uses its optional **IMAGE** socket. Connect a ComfyUI IMAGE
batch, not a list of numbered sockets. All images are sent in batch order in
one user message for **joint analysis**, not independent batch execution.
Single-image messages retain their previous prompt/image formatting.

For example: “Use Image 1 as the character reference and Image 2 as the style
reference.” The client never creates a contact sheet, silently truncates the
batch, or retries a rejected batch with fewer images.

## Settings

**LLM Generate** exposes `image_labels` (true by default) when its IMAGE input is connected. Labels are inserted only for multi-image batches. Images are sent at their supplied resolution; resize upstream with ComfyUI image nodes when necessary. Images are PNG-encoded deterministically using the existing float-to-uint8 convention. Encoding does not mutate the input; only the current image is transferred to CPU.

The input contract is nonempty `[batch, height, width, channels]` floating-point
data with finite values in `[0,1]`. Supported channel counts are 1, 3 and 4.
Malformed input fails before inference.

## Safety limits

These limits are checked separately from context capacity:

* 32 images per current batch;
* 128 MiB serialized outbound request, including history and other attachments;
* 128 MiB serialized session storage.

When VIDEO is also connected, reference images and sampled frames share the
32-current-attachment limit (four reference images leave at most 28 frames).
Reliable complete-request provider limits also account for the outgoing
historical image representation. Video's transmitted-edge/source/decode limits
are separate from ordinary IMAGE encoding; see [Sampled-frame video](video-support.md).

There is no fixed pixel-dimension or megapixel ceiling. The aggregate encoded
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

Vision is automatic: known text-only models reject connected images; unknown capabilities allow the provider to decide. The internal 32-image safety limit applies to the current batch. When reliable provider `max_images` metadata is
available, it is checked against the complete prepared outgoing history plus
current attachments—not only the current batch. If that count cannot be
preflighted, it remains unavailable so ordinary old-history compaction can
proceed; it does not authorize dropping images. Final generation never silently
truncates the history or current batch. Without reliable metadata, the
provider's global multi-image limit remains unknown. Select a compatible
model/provider if the server rejects multiple images.

The existing context estimator accumulates a visual allowance for **each**
image using transmitted PNG dimensions, without treating base64 as text.
This allowance is advisory and is not a universal model vision-token formula.
Native counting is used only when the adapter can represent the actual
multimodal request. Text-only native counters are unavailable for these
requests; a successful text count must not be presented as an exact image count.

Provider usage remains aggregate: per-image token consumption is not invented.
Statistics show the current attachment count, original/transmitted dimensions,
and aggregate encoded bytes. Repeated Agent iterations reuse the same user
message, not additional copies within each request.

Current images and direct documents remain protected during compaction and
overflow recovery. If confirmed model capacity is insufficient, reduce image
count/dimensions or document context, or choose a larger supported model
context. Transport bytes and visual context tokens are different resources.

## Memory, privacy and caching

Encoded image URLs are stored inline in memory-enabled session JSON files,
including every image in order. Base64 adds roughly one third over compressed
PNG size, before JSON overhead. Sessions can therefore grow substantially.
The storage cap fails explicitly and preserves the existing file; it never
silently deletes historical images. Choose a new session when a cap is reached.
The sessions menu's existing deletion action removes the session file and
marks it deleted; it is not secure erasure or deletion from provider systems.

Reopening preserves encoded history without re-encoding it. Historical images
follow the existing checkpoint/compaction policy; the stored transcript is not
rewritten on each execution. Remote providers receive images and any relevant
image history, subject to their retention policies. Ordinary statistics do not
include raw image contents.

Image/configuration changes legitimately change ComfyUI execution inputs and
the provider request prefix. Stable encoding is structural prefix stability,
**not measured provider KV-cache improvement**. Node-output caching and
provider KV caching remain separate mechanisms.
