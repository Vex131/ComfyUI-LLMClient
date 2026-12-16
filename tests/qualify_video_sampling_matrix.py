"""Offline drawn-scene matrix and streamed physical-file sparse benchmark."""
import io
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import av
import numpy as np
from PIL import Image, ImageDraw
from comfy_api.latest._input_impl.video_types import VideoFromFile
from services import video
from services.video_config import DEFAULT_SETTINGS
from tests.video_correction_fixtures import mixed_frames, tensor_source

OUT = Path("artifacts/video-correction/sampling-matrix")
METHODS = ("all_frames", "fixed_fps", "fixed_interval", "uniform_count",
           "scene_detection", "adaptive_motion", "smart_adaptive")
LABELS = {"street": (0, 5), "room_wide": (5, 8), "room_close_slow": (8, 11.5),
          "camera_pan": (12, 15), "combined_pan_reversal": (15, 18),
          "repeated_room": (18, 22.5), "short_insert": (22.5, 23),
          "fade": (4.6, 5)}


def metrics(result, elapsed):
    times = [f.timestamp for f in result.frames]
    previews = [np.asarray(Image.open(io.BytesIO(f.png_bytes)).convert("RGB").resize((32, 32)),
                           dtype=np.int16) for f in result.frames]
    distances = [float(np.abs(b-a).mean()) / 255 for a, b in zip(previews, previews[1:])]
    return {"seconds": elapsed, "timestamps": times, "frames": len(times),
            "interval_hits": {name: sum(a <= t < b for t in times)
                              for name, (a, b) in LABELS.items()},
            "max_gap": max((b-a for a, b in zip(times, times[1:])), default=0),
            "adjacent_preview_mean_difference": distances,
            "adjacent_near_duplicates_below_0015": sum(d <= .015 for d in distances),
            "slow_progress_span_seconds": max((t for t in times if 8 <= t < 11.5), default=0) -
                                          min((t for t in times if 8 <= t < 11.5), default=0),
            "decoded": result.decoded_frames, "analyzed": result.analyzed_count,
            "retained_raw_bytes": result.max_retained_raw_bytes,
            "scene_candidates": result.scene_candidates,
            "represented_scenes": result.represented_scenes,
            "omitted_scenes": result.omitted_scenes,
            "duplicates_removed": result.duplicate_removals,
            "motion_selected": result.motion_selected_count}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "--reconstruct-prior" in sys.argv:
        # The earlier metrics file predates the Smart allocator change. Rebuild
        # visualizations from its recorded timestamps and the deterministic
        # source pixels; these are reconstructions, not original contact sheets.
        old = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
        prior = OUT / "intermediate-pre-smart"
        prior.mkdir(exist_ok=True)
        (prior / "metrics.json").write_text(json.dumps(old, indent=2), encoding="utf-8")
        source = mixed_frames(combined_camera=True)
        sheet = Image.new("RGB", (8 * 144, len(METHODS) * 110), "white")
        chart = Image.new("RGB", (1100, 50 + len(METHODS) * 32), "white")
        sd, td = ImageDraw.Draw(sheet), ImageDraw.Draw(chart)
        for name, (a, b) in LABELS.items():
            x0, x1 = 180 + int(a * 36), 180 + int(b * 36)
            td.rectangle((x0, 15, x1, 30), fill=(240, 220, 165))
            td.text((x0, 0), name, fill="black")
        for row, method in enumerate(METHODS):
            sd.text((0, row * 110 + 82), method, fill="black")
            y = 48 + row * 32
            td.text((0, y - 5), method, fill="black")
            td.line((180, y, 1044, y), fill="gray")
            for i, timestamp in enumerate(old["mixed_drawn_24s_10fps_budget_8"][method]["timestamps"]):
                sheet.paste(Image.fromarray(source[round(timestamp * 10)]), (i * 144, row * 110))
                sd.text((i * 144 + 2, row * 110 + 96), f"{timestamp:.2f}", fill="black")
                x = 180 + int(timestamp * 36)
                td.ellipse((x-3, y-3, x+3, y+3), fill=(20, 70, 170))
        sheet.save(prior / "mixed-contact-reconstructed.png")
        chart.save(prior / "mixed-timeline-reconstructed.png")
        return
    base = DEFAULT_SETTINGS.as_dict()
    source = tensor_source(mixed_frames(combined_camera=True))
    results = {}
    sheets = Image.new("RGB", (8 * 144, len(METHODS) * 110), "white")
    draw = ImageDraw.Draw(sheets)
    timeline = Image.new("RGB", (1100, 50 + len(METHODS) * 32), "white")
    td = ImageDraw.Draw(timeline)
    for name, (a, b) in LABELS.items():
        x0, x1 = 180 + int(a * 36), 180 + int(b * 36)
        td.rectangle((x0, 15, x1, 30), fill=(240, 220, 165))
        td.text((x0, 0), name, fill="black")
    for row, method in enumerate(METHODS):
        config = dict(base, sampling=method, target_frames=8,
                      sample_fps=1/3, interval_seconds=3, max_resolution=144)
        start = perf_counter()
        result = video.prepare_video(source, config, available_frames=8)
        results[method] = metrics(result, perf_counter()-start)
        draw.text((0, row*110+82), method, fill="black")
        y = 48 + row*32
        td.text((0, y-5), method, fill="black")
        td.line((180, y, 1044, y), fill="gray")
        for i, frame in enumerate(result.frames):
            image = Image.open(io.BytesIO(frame.png_bytes)).convert("RGB")
            image.thumbnail((144, 80))
            sheets.paste(image, (i*144, row*110))
            draw.text((i*144+2, row*110+96), f"{frame.timestamp:.2f}", fill="black")
            x = 180 + int(frame.timestamp*36)
            td.ellipse((x-3, y-3, x+3, y+3), fill=(20, 70, 170))
    sheets.save(OUT / "mixed-contact.png")
    timeline.save(OUT / "mixed-timeline.png")

    if "--skip-long" in sys.argv:
        (OUT / "mixed-metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        return

    # Stream a ten-minute physical file; no 18,000-frame tensor is constructed.
    path = OUT / "long-10min-30fps-ffv1.mkv"
    started = perf_counter()
    with av.open(str(path), "w", format="matroska") as container:
        stream = container.add_stream("ffv1", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "bgr0"
        for n in range(18000):
            pixels = np.zeros((48, 64, 3), dtype=np.uint8)
            pixels[:, :, 0] = (n // 30) % 256
            pixels[8:24, (n // 10) % 48:(n // 10) % 48 + 16, 1] = 180
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    generation = perf_counter()-started
    config = dict(base, sampling="fixed_interval", interval_seconds=30, max_resolution=64)
    physical = VideoFromFile(str(path.resolve()))
    runs = {}
    for label, fallback in (("sparse", False), ("sequential", True)):
        start = perf_counter()
        if fallback:
            with patch.object(video, "_iter_sparse", side_effect=video._SparseSeekUnsupported):
                result = video.prepare_video(physical, config)
        else:
            result = video.prepare_video(physical, config)
        runs[label] = (result, metrics(result, perf_counter()-start))
    runs["sparse"][1]["matches_sequential_timestamps"] = (
        [f.timestamp for f in runs["sparse"][0].frames] ==
        [f.timestamp for f in runs["sequential"][0].frames])
    runs["sparse"][1]["matches_sequential_png"] = (
        [f.png_bytes for f in runs["sparse"][0].frames] ==
        [f.png_bytes for f in runs["sequential"][0].frames])
    output = {"mixed_drawn_24s_10fps_budget_8": results,
              "long": {"frames": 18000, "fps": 30, "size": [64, 48],
                       "codec": "ffv1", "physical_bytes": path.stat().st_size,
                       "generation_seconds": generation,
                       **{key: value[1] for key, value in runs.items()}}}
    (OUT / "metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
