"""Generate deterministic sampling comparisons under ignored artifacts/."""

import json
import os
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw

from services import video
from services.video_config import DEFAULT_SETTINGS
from tests.video_correction_fixtures import (file_source, illumination_frames,
                                             isoluminant_scene_frames, motion_frames,
                                             tensor_source, visual_frames)


def main():
    destination = Path("artifacts/video-correction/sampling")
    destination.mkdir(parents=True, exist_ok=True)
    pixels = visual_frames()
    source = tensor_source(pixels)
    base = DEFAULT_SETTINGS.as_dict()
    runs = {}
    def capture(label, result, elapsed, event):
        runs[label] = {
            "duration_seconds": elapsed,
            "source_duration_seconds": result.source_duration,
            "timestamps": [frame.timestamp for frame in result.frames],
            "event_frames": sum(event[0] <= frame.timestamp < event[1] for frame in result.frames),
            "decoded_frames": result.decoded_frames,
            "decoded_pixels": result.decoded_pixels,
            "analyzed_frames": result.analyzed_count,
            "max_retained_raw_frames": result.max_retained_raw_frames,
            "max_retained_raw_bytes": result.max_retained_raw_bytes,
            "selected_frames": result.selected_count,
            "submitted_frames": result.submitted_count,
            "scene_candidates": result.scene_candidates,
            "represented_scenes": result.represented_scenes,
            "omitted_scenes": result.omitted_scenes,
        }
        sheet = Image.new("RGB", (288, 88), "white")
        draw = ImageDraw.Draw(sheet)
        for i, frame in enumerate(result.frames):
            from io import BytesIO
            image = Image.open(BytesIO(frame.png_bytes)).convert("RGB")
            image.thumbnail((96, 64))
            sheet.paste(image, (96 * i, 0))
            draw.text((96 * i + 2, 68), f"{frame.timestamp:.2f}s", fill="black")
        sheet.save(destination / f"{label}.png")

    for method in ("uniform_count", "scene_detection", "adaptive_motion", "smart_adaptive"):
        settings = dict(base, sampling=method, target_frames=3)
        started = perf_counter()
        result = video.prepare_video(source, settings, available_frames=3)
        capture(method, result, perf_counter() - started, (4.6, 5.1))
    movement = tensor_source(motion_frames())
    for method in ("uniform_count", "adaptive_motion", "smart_adaptive"):
        started = perf_counter()
        result = video.prepare_video(movement, dict(base, sampling=method, target_frames=3),
                                     available_frames=3)
        capture(f"motion_{method}", result, perf_counter() - started, (3.5, 5.1))
    color = tensor_source(isoluminant_scene_frames())
    for method in ("uniform_count", "scene_detection", "smart_adaptive"):
        started = perf_counter()
        result = video.prepare_video(color, dict(base, sampling=method, target_frames=3),
                                     available_frames=3)
        capture(f"color_{method}", result, perf_counter() - started, (4.6, 5.1))
    started = perf_counter()
    flash = video.prepare_video(tensor_source(illumination_frames()),
                                dict(base, sampling="adaptive_motion"), available_frames=3)
    capture("exposure_adaptive_motion", flash, perf_counter() - started, (3.5, 5.1))
    runs["exposure_adaptive_motion"]["motion_selected_count"] = flash.motion_selected_count
    file = file_source(pixels)
    settings = dict(base, sampling="uniform_count", target_frames=4)
    for label, fallback in (("sparse", False), ("sequential", True)):
        started = perf_counter()
        if fallback:
            with patch.object(video, "_iter_sparse", side_effect=video._SparseSeekUnsupported):
                result = video.prepare_video(file, settings)
        else:
            result = video.prepare_video(file, settings)
        runs[label] = {
            "duration_seconds": perf_counter() - started,
            "timestamps": [frame.timestamp for frame in result.frames],
            "decoded_frames": result.decoded_frames,
            "decoded_pixels": result.decoded_pixels,
            "analyzed_frames": result.analyzed_count,
            "source_count": result.source_count,
            "max_retained_raw_frames": result.max_retained_raw_frames,
            "max_retained_raw_bytes": result.max_retained_raw_bytes,
            "submitted_frames": result.submitted_count,
        }
    names = [name for name in runs if "event_frames" in runs[name]]
    chart = Image.new("RGB", (840, 30 * len(names) + 30), "white")
    draw = ImageDraw.Draw(chart)
    for row, name in enumerate(names):
        y = 20 + 30 * row
        draw.text((4, y - 6), name, fill="black")
        draw.line((200, y, 800, y), fill="gray", width=2)
        event = (3.5, 5.1) if name.startswith(("motion_", "exposure_")) else (4.6, 5.1)
        draw.rectangle((200 + int(event[0] * 50), y - 6,
                        200 + int(event[1] * 50), y + 6), fill=(255, 225, 150))
        for timestamp in runs[name]["timestamps"]:
            x = 200 + int(timestamp * 50)
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(25, 70, 160))
    chart.save(destination / "timelines.png")
    (destination / "timeline-and-performance.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
