"""Formatting of current, already encoded media attachment metadata."""
from collections import Counter
import math


def _dimensions(item):
    original, transmitted = item.get("original"), item.get("transmitted")
    if (not isinstance(original, (tuple, list)) or len(original) != 2
            or not isinstance(transmitted, (tuple, list)) or len(transmitted) != 2):
        return None
    if any(type(value) is not int or value <= 0 for value in (*original, *transmitted)):
        return None
    return tuple(original), tuple(transmitted)


def _attachment_lines(items):
    sizes = [item.get("encoded_bytes") for item in items]
    total = sum(sizes) if all(type(size) is int and size >= 0 for size in sizes) else None
    lines = []
    groups = Counter(dim for item in items if (dim := _dimensions(item)) is not None)
    for index, ((original, transmitted), count) in enumerate(groups.items()):
        value = "{}x{}".format(*original)
        if original != transmitted:
            value += " -> {}x{}".format(*transmitted)
        value += " ({})".format(count)
        lines.append(("Resolution:    " if index == 0 else "               ") + value)
    if total is not None:
        # Keep decimal MB consistently, without turning small nonzero payloads
        # into a reported zero.
        payload = (format(total / 1_000_000, ".3g") if 0 < total < 10_000
                   else format(total / 1_000_000, ".2f"))
        lines.append("Payload:       {} MB".format(payload))
    return lines


def media_lines(items):
    """Return media-only suffix lines; unmarked entries are ordinary images."""
    images = [item for item in items if item.get("media_kind") != "video_frame"]
    frames = [item for item in items if item.get("media_kind") == "video_frame"]
    lines = []
    if images:
        lines.extend(["", "Images:        {}".format(len(images))])
        lines.extend(_attachment_lines(images))
    if frames:
        lines.extend(["", "Video Frames:  {}".format(len(frames))])
        summary = next((item.get("video_summary") for item in frames
                        if isinstance(item.get("video_summary"), dict)), {})
        details = []
        sampling = summary.get("sampling")
        method = ({"uniform": "Uniform", "fixed_fps": "Fixed FPS",
                   "all_frames": "All Frames", "fixed_interval": "Fixed Interval",
                   "uniform_count": "Uniform Count", "scene_detection": "Scene Detection",
                   "adaptive_motion": "Adaptive Motion", "smart_adaptive": "Smart Adaptive"}.get(sampling)
                  if isinstance(sampling, str) else None)
        if method:
            details.append(method)
        rate = summary.get("effective_fps")
        if method and type(rate) in (int, float) and math.isfinite(rate) and rate >= 0:
            details.append("{:.3g} frames/s".format(rate))
        if summary.get("budget_reduced") is True:
            details.append("frame budget reduced")
        duplicates = summary.get("duplicate_reductions")
        if type(duplicates) is int and duplicates > 0:
            details.append("{} duplicate selection{} removed".format(
                duplicates, "" if duplicates == 1 else "s"))
        if details:
            lines.append("Sampling:      " + ", ".join(details))
        requested = summary.get("requested_fps")
        interval = summary.get("requested_interval")
        target = summary.get("requested_target_count")
        if sampling == "fixed_fps" and type(requested) in (int, float) and math.isfinite(requested):
            lines.append("Requested:     {:.3g} frames/s".format(requested))
        elif sampling == "fixed_interval" and type(interval) in (int, float) and math.isfinite(interval):
            lines.append("Requested:     every {:.3g} s".format(interval))
        elif sampling == "uniform_count" and type(target) is int:
            lines.append("Requested:     {} frames".format(target))
        source_rate = summary.get("eligible_source_fps")
        if sampling == "all_frames" and type(source_rate) in (int, float) and math.isfinite(source_rate):
            lines.append("Source density: {:.3g} frames/s".format(source_rate))
        if sampling in ("scene_detection", "adaptive_motion", "smart_adaptive"):
            low, high = summary.get("requested_minimum_fps"), summary.get("requested_maximum_fps")
            if all(type(value) in (int, float) and math.isfinite(value) for value in (low, high)):
                lines.append("Density range: {:.3g}–{:.3g} frames/s".format(low, high))
        counts = [(label, summary[key]) for key, label in (
            ("source_count", "source"), ("analyzed_count", "analyzed"),
            ("selected_count", "selected"), ("submitted_count", "submitted"))
                  if type(summary.get(key)) is int and summary[key] >= 0]
        if counts:
            lines.append("Frames:        " + ", ".join("{} {}".format(value, label) for label, value in counts))
        if sampling in ("scene_detection", "smart_adaptive"):
            represented, omitted = summary.get("represented_scenes"), summary.get("omitted_scenes")
            if type(represented) is int:
                value = "{} represented".format(represented)
                if type(omitted) is int:
                    value += ", {} omitted".format(omitted)
                lines.append("Visual scenes: " + value)
        if sampling in ("adaptive_motion", "smart_adaptive") and type(summary.get("motion_selected_count")) is int:
            lines.append("Motion frames: {}".format(summary["motion_selected_count"]))
        visual_duplicates = summary.get("duplicate_removals")
        if sampling != "all_frames" and type(visual_duplicates) is int and visual_duplicates > 0:
            lines.append("Visual dedup:  {} frames removed".format(visual_duplicates))
        for key, label in (("estimated_visual_tokens", "Visual tokens: "),
                           ("available_tokens", "Video budget:  ")):
            value = summary.get(key)
            if type(value) is int and value >= 0:
                lines.append(label + "~{:,} (estimated)".format(value))
        adjustments = summary.get("overflow_adjustments")
        if isinstance(adjustments, (tuple, list)) and adjustments:
            lines.append("Adjustments:   " + "; ".join(str(value) for value in adjustments))
        lines.extend(_attachment_lines(frames))
    return lines
