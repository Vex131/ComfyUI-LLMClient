"""Execution-local sampled-frame content and pre-decode request budgeting."""

import base64
import hashlib
import io
import json
import os
from fractions import Fraction

from . import images
from .media_resources import available_memory, check_payload, check_allocation
from .video_config import resolve_video_config


def source_identity(source, settings, interrupt=None):
    """Hash built-in sources without decoding files or retaining tensor storage."""
    from comfy_api.latest._input_impl.video_types import VideoFromFile, VideoFromComponents, VideoFromList

    def check():
        if interrupt:
            interrupt()

    def tensor(value):
        if value is None:
            return None
        shape = tuple(value.shape)
        digest = hashlib.sha256()
        for frame in value:
            check()
            check_allocation(frame.numel() * max(4, frame.element_size()), "video reuse fingerprint", copies=3)
            import torch
            array = frame.detach().to(device="cpu", dtype=torch.float32).numpy()
            digest.update(array.tobytes(order="C"))
        return shape, str(value.dtype), digest.hexdigest()

    def file(value):
        digest = hashlib.sha256()
        if isinstance(value, io.BytesIO):
            with value.getbuffer() as view:
                for start in range(0, len(view), 1024 * 1024):
                    check()
                    digest.update(view[start:start + 1024 * 1024])
            return digest.hexdigest()
        path = os.fspath(value)
        with open(path, "rb") as handle:
            before = os.fstat(handle.fileno())
            remaining = before.st_size
            while remaining:
                check()
                block = handle.read(min(remaining, 1024 * 1024))
                if not block:
                    raise ValueError("Video changed during fingerprinting")
                remaining -= len(block)
                digest.update(block)
            after = os.fstat(handle.fileno())
            if handle.read(1) or (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                    after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise ValueError("Video changed during fingerprinting")
        return digest.hexdigest()

    def chunk(value):
        check()
        if type(value) is VideoFromComponents:
            components = value._VideoFromComponents__components
            return ("tensor", str(Fraction(components.frame_rate)), value._VideoFromComponents__color_space,
                    tensor(components.images), tensor(components.alpha))
        if type(value) is VideoFromFile:
            return ("file", file(value._VideoFromFile__file),
                    str(value._VideoFromFile__start_time), str(value._VideoFromFile__duration),
                    value._VideoFromFile__crop)
        raise ValueError("Unknown video source")

    try:
        video_settings = resolve_video_config(settings.get("video_config")).as_dict()
        chunks = source.videos if type(source) is VideoFromList else [source]
        if type(chunks) is not list or not chunks:
            return None
        identity = [video_settings, [chunk(value) for value in chunks]]
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
    except (AttributeError, TypeError, ValueError, RuntimeError, OSError, OverflowError):
        return None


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
    video = resolve_video_config(settings.get("video_config"))
    if video.mode == "native":
        raise ValueError("Native video is not supported; select sampled_frames or auto.")
    ceilings = []
    if type(provider_limit) is int and provider_limit > 0:
        ceilings.append(("provider per-request image limit",
                         provider_limit - image_count(projected_messages) - reference_count))
    frames = min((value for _, value in ceilings), default=None)
    if frames is not None and frames <= 0:
        limiting = ", ".join(name for name, value in ceilings if value == frames)
        raise ValueError("No video frame allowance remains ({}) after current references and "
                         "projected conversation images. Reduce connected reference images, increase "
                         "the applicable configured limit, select a model with a higher image limit, "
                         "or start a new conversation.".format(limiting))
    # Encoder defaults match the final provider size gate. Reserve space for
    # the video summary, payload additions, and the frame parts themselves
    # (the preparation service also charges each frame's wire overhead).
    used = sum(len(chunk.encode("utf-8")) for chunk in json.JSONEncoder().iterencode(request_without_video))
    check_payload(used, "existing request")
    # This is current host headroom, not a total source-size/wire-content cap.
    free = available_memory()
    capacity = free // 6 if free is not None else None
    remaining = capacity - used - 65536 if capacity is not None else None
    if remaining is not None and remaining <= 0:
        raise ValueError("No video byte allowance remains; reduce request content or images.")
    return video, frames, remaining


def content(prompt, reference_parts, prepared):
    """Build canonical OpenAI-compatible parts and image statistics."""
    parts = [{"type": "text", "text": prompt}]
    if reference_parts:
        parts.append({"type": "text", "text": "Reference images:"})
        parts.extend(reference_parts)
    summary = video_summary(prepared)
    parts.append({"type": "text", "text": video_description(prepared, summary)})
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
            item["video_summary"] = summary
        metadata.append(item)
    if metadata:
        summary = metadata[0]["video_summary"]
        if "estimated_tokens" in summary:
            summary["estimated_visual_tokens"] = summary["estimated_tokens"]
        if "adjustments" in summary:
            summary["overflow_adjustments"] = summary["adjustments"]
    return parts, metadata


def video_summary(prepared):
    """Publish applicable facts only; hidden controls are not video observations."""
    common = ("sampling", "effective_fps", "budget_reduced", "duplicate_reductions",
              "frame_count", "selected_count", "analyzed_count", "source_count",
              "submitted_count", "adjustments", "estimated_tokens", "available_tokens",
              "preparation_seconds", "segment_duration")
    method = prepared.sampling
    applicable = {
        "fixed_fps": ("requested_fps", "requested_interval"),
        "uniform_count": ("requested_target_count",),
    }.get(method, ())
    if method != "all_frames":
        applicable += ("duplicate_removals",)
    summary = {key: getattr(prepared, key) for key in common + applicable
               if getattr(prepared, key, None) is not None}
    frames = getattr(prepared, "frames", ())
    if frames:
        summary["coverage_start"] = frames[0].timestamp
        summary["coverage_end"] = frames[-1].timestamp
    if method == "all_frames":
        source_count = summary.get("source_count")
        duration = getattr(prepared, "segment_duration", None)
        if type(source_count) is int and type(duration) in (int, float) and duration > 0:
            summary["eligible_source_fps"] = source_count / duration
    return summary


def video_description(prepared, summary):
    """Compact LLM-visible sampling provenance, not fabricated scene semantics."""
    method = prepared.sampling
    details = [f"strategy {method}"]
    if method == "fixed_fps" and "requested_fps" in summary:
        details.append(f"requested {summary['requested_fps']:.6g} fps")
    elif method == "fixed_fps" and "requested_interval" in summary:
        details.append(f"requested interval {summary['requested_interval']:.6g} seconds")
    elif method == "uniform_count":
        details.append(f"requested target {summary['requested_target_count']} frames")
    elif method == "all_frames" and "source_count" in summary:
        details.append(f"{summary['source_count']} eligible source frames")
        if "eligible_source_fps" in summary:
            details.append(f"eligible source density {summary['eligible_source_fps']:.6g} fps")
    details.append(f"effective submitted density {prepared.effective_fps:.6g} fps")
    if "coverage_start" in summary and "coverage_end" in summary:
        details.append("submitted timestamp span {:.6g}–{:.6g} seconds".format(
            summary["coverage_start"], summary["coverage_end"]))
    details.append("frame budget reduced: " + ("yes" if prepared.budget_reduced else "no"))
    if summary.get("adjustments"):
        details.append("adjustments: " + ", ".join(summary["adjustments"]))
    return ("Sampled video segment {:.17g}–{:.17g} seconds: {} submitted frames only, "
            "not continuous observation; {}.").format(
                prepared.segment_start, prepared.segment_end, prepared.frame_count,
                 "; ".join(details))


def known_tensor_dimensions(source, video_settings, interrupt=None):
    """Return a stable transmitted shape without decoding tensor-backed video."""
    from comfy_api.latest._input_impl.video_types import VideoFromFile, VideoFromComponents, VideoFromList
    from .video import _inspect
    if type(source) is not VideoFromComponents:
        return None
    chunks = _inspect(source, (VideoFromFile, VideoFromComponents, VideoFromList), interrupt)
    width, height = chunks[0]["dimensions"]
    from .video import fit_dimensions
    return fit_dimensions(width, height, video_settings.max_megapixels)


def prepare(source, settings, prompt, reference_parts, projected_messages,
             request_without_video, provider_limit=None, interrupt=None, *,
             available_tokens=None, token_estimator=None, progress=None, calibration_sample=False):
    """Prepare once after callers have constructed the known outgoing request."""
    from .video import prepare_video

    reference_count = sum(1 for part in reference_parts
                          if isinstance(part, dict) and part.get("type") == "image_url")
    video, frames, remaining = allowances(settings, reference_count, projected_messages,
                                           request_without_video, provider_limit)
    if calibration_sample:
        from dataclasses import replace
        video = replace(video, context_overflow="reduce_frames")
        frames = min(frames, 3) if frames is not None else 3
    prepared = prepare_video(source, video, available_frames=frames,
                              available_bytes=remaining, interrupt=interrupt,
                              available_tokens=available_tokens, token_estimator=token_estimator,
                              progress=progress)
    return content(prompt, reference_parts, prepared)
