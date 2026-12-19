"""Opt-in direct sampled-frame qualification; never runs provider inference.

Use the ComfyUI interpreter and pass --source and a frozen --annotations JSON.
Artifacts are explicit and must be outside tracked documentation directories.
"""
import argparse
import dataclasses
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))

from PIL import Image, ImageDraw
from comfy_api.latest._input_impl.video_types import VideoFromFile
from services.video import prepare_video
from services.video_config import DEFAULT_SETTINGS


def qualify(source, annotations, output, budgets, methods):
    output.mkdir(parents=True, exist_ok=True)
    annotation_bytes = annotations.read_bytes()
    events = json.loads(annotation_bytes)["events"]
    report = {
        "kind": "uncached complete preparation, single repetition, not isolated",
        "annotation_sha256": hashlib.sha256(annotation_bytes).hexdigest(),
        "limitations": [
            "Timestamp hits are observation opportunities, not event recognition.",
            "Environment counts are annotated-window opportunities, not semantic scene recall.",
            "Contact sheets require visual adjudication; no automatic action-progression score.",
            "No provider inference or KV reuse is measured by this runner."
        ],
        "cases": []
    }
    for budget in budgets:
        for method in methods:
            settings = dict(DEFAULT_SETTINGS.as_dict(), sampling=method,
                            sample_fps=2.0, target_frames=budget, remove_duplicates=False)
            start = time.perf_counter()
            prepared = prepare_video(VideoFromFile(str(source)), settings,
                                     available_frames=budget)
            elapsed = time.perf_counter() - start
            rows = [{"timestamp": f.timestamp, "source_identity": f.source_identity,
                     "sha256": hashlib.sha256(f.png_bytes).hexdigest(),
                     "dimensions": f.transmitted_dimensions}
                    for f in prepared.frames]
            timestamps = [row["timestamp"] for row in rows]
            hit = [e for e in events if any(e["start"] <= t < e["end"] for t in timestamps)]
            metadata = {f.name: getattr(prepared, f.name) for f in dataclasses.fields(prepared)
                        if f.name not in ("frames", "chunks", "target_timestamps")}
            case = {
                "method": method, "budget": budget, "wall_seconds": elapsed,
                "metadata": metadata, "frames": rows,
                "event_opportunities": len(hit),
                "short_opportunities": sum("short" in e["tags"] for e in hit),
                "environment_window_opportunities": len({e["environment"] for e in hit}),
                "max_gap_seconds": max((b-a for a, b in zip(timestamps, timestamps[1:])), default=0),
                "unobserved_beginning": timestamps[0] - prepared.segment_start,
                "unobserved_end": prepared.segment_end - timestamps[-1],
                "event_ids": [e["id"] for e in hit],
            }
            # Same representative windows for all methods; do not select favorable
            # windows independently after seeing each sampler's result.
            windows = ((35, 60), (315, 335), (465, 475), (545, 580), (688, 715))
            selected = [f for f in prepared.frames if any(a <= f.timestamp < b for a, b in windows)]
            tiles = []
            for frame in selected:
                image = Image.open(io.BytesIO(frame.png_bytes)).convert("RGB")
                image.thumbnail((192, 82))
                tile = Image.new("RGB", (192, 106), "white")
                tile.paste(image)
                ImageDraw.Draw(tile).text((2, 85), f"{frame.timestamp:.3f}s", fill="black")
                tiles.append(tile)
            if tiles:
                sheet = Image.new("RGB", (6 * 192, ((len(tiles) + 5) // 6) * 106), "#ddd")
                for i, tile in enumerate(tiles):
                    sheet.paste(tile, ((i % 6) * 192, (i // 6) * 106))
                sheet.save(output / f"{method}-{budget}-windows.jpg", quality=85)
            report["cases"].append(case)
            (output / "sampling-comparison.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8")
            print(f"{method}/{budget}: {prepared.frame_count} frames, "
                  f"{prepared.decoded_frames} decoded, {elapsed:.3f}s", flush=True)
            del prepared, selected, tiles
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budgets", nargs="+", type=int, default=[60, 180, 270])
    parser.add_argument("--methods", nargs="+", choices=["all_frames", "fixed_fps", "uniform_count"],
                        default=["all_frames", "fixed_fps", "uniform_count"])
    args = parser.parse_args()
    qualify(args.source, args.annotations, args.output, args.budgets, args.methods)
