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
        method = ({"uniform": "Uniform", "fixed_fps": "Fixed FPS"}.get(sampling)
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
        lines.extend(_attachment_lines(frames))
    return lines
