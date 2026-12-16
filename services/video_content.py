"""Execution-local sampled-frame content and pre-decode request budgeting."""

import base64
import json

from . import images
from .video_config import resolve_video_config


def image_count(messages):
    """Count image parts in an already projected outgoing message sequence."""
    return sum(
        1 for message in messages if isinstance(message, dict)
        for part in (message.get("content") if isinstance(message.get("content"), list) else ())
        if isinstance(part, dict) and part.get("type") == "image_url"
    )


def allowances(settings, reference_count, projected_messages, request_without_video,
               provider_limit=None):
    """Compute conservative attachment and serialized-byte capacity before decode.

    The caller must supply the actual outgoing history projection and all known
    request components, including the already encoded current references.
    """
    max_images = images._integer(settings, "max_images", images.MAX_IMAGES, 1, images.MAX_IMAGES)
    video = resolve_video_config(settings.get("video_config"))
    if video.mode == "native":
        raise ValueError("Native video is not supported; select sampled_frames or auto.")
    ceilings = [("video max_frames", video.max_frames),
                ("32-image attachment ceiling", images.MAX_IMAGES - reference_count),
                ("max_images setting", max_images - reference_count)]
    if (type(provider_limit) is int and 1 <= provider_limit <= 1_000_000):
        ceilings.append(("provider per-request image limit",
                         provider_limit - image_count(projected_messages) - reference_count))
    frames = min(value for _, value in ceilings)
    if frames <= 0:
        limiting = ", ".join(name for name, value in ceilings if value == frames)
        raise ValueError("No video frame allowance remains ({}) after current references and "
                         "projected conversation images. Reduce connected reference images, increase "
                         "the applicable configured limit, select a model with a higher image limit, "
                         "or start a new conversation.".format(limiting))
    # Encoder defaults match the final provider size gate. Reserve space for
    # the video summary, payload additions, and the frame parts themselves
    # (the preparation service also charges each frame's wire overhead).
    used = sum(len(chunk.encode("utf-8")) for chunk in json.JSONEncoder().iterencode(request_without_video))
    remaining = images.MAX_REQUEST_BYTES - used - 65536
    if remaining <= 0:
        raise ValueError("No video byte allowance remains; reduce request content or images.")
    return video, frames, remaining


def content(prompt, reference_parts, prepared):
    """Build canonical OpenAI-compatible parts and image statistics."""
    parts = [{"type": "text", "text": prompt}]
    if reference_parts:
        parts.append({"type": "text", "text": "Reference images:"})
        parts.extend(reference_parts)
    parts.append({
        "type": "text",
        "text": ("Sampled video segment {:.17g}–{:.17g} seconds: {} selected frames only, "
                 "not continuous observation; "
                 "strategy {}; requested {:.6f} fps, effective {:.6f} fps; "
                 "frame budget reduced: {}.").format(
                     prepared.segment_start, prepared.segment_end, prepared.frame_count,
                     prepared.sampling, prepared.requested_fps, prepared.effective_fps,
                     "yes" if prepared.budget_reduced else "no"),
    })
    metadata = []
    for frame in prepared.frames:
        if prepared.frame_timestamps:
            parts.append({"type": "text", "text": "Video frame at {:.17g} seconds".format(frame.timestamp)})
        encoded = base64.b64encode(frame.png_bytes).decode("ascii")
        parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}})
        item = {"original": list(frame.original_dimensions),
                "transmitted": list(frame.transmitted_dimensions),
                "encoded_bytes": frame.base64_bytes, "media_kind": "video_frame"}
        if not metadata:
            item["video_summary"] = {
                key: getattr(prepared, key) for key in
                ("sampling", "effective_fps", "budget_reduced",
                 "duplicate_reductions")
                if hasattr(prepared, key)
            }
        metadata.append(item)
    return parts, metadata


def prepare(source, settings, prompt, reference_parts, projected_messages,
            request_without_video, provider_limit=None, interrupt=None):
    """Prepare once after callers have constructed the known outgoing request."""
    from .video import prepare_video

    reference_count = sum(1 for part in reference_parts
                          if isinstance(part, dict) and part.get("type") == "image_url")
    video, frames, remaining = allowances(settings, reference_count, projected_messages,
                                          request_without_video, provider_limit)
    prepared = prepare_video(source, video, available_frames=frames,
                             available_bytes=remaining, interrupt=interrupt)
    return content(prompt, reference_parts, prepared)
