"""Equal-budget controlled drawn-motion study; output goes to ignored artifacts."""
import io
import json
import os
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw
from services import video
from services.video_config import DEFAULT_SETTINGS
from tests.video_correction_fixtures import movement_study_frames, tensor_source

METHODS = ("all_frames", "fixed_fps", "fixed_interval", "uniform_count",
           "scene_detection", "adaptive_motion", "smart_adaptive")


def main():
    output = Path("artifacts/video-correction/movement-study")
    output.mkdir(parents=True, exist_ok=True)
    data = {}
    for kind in ("slow", "choreography", "camera", "subject", "combined"):
        source = tensor_source(movement_study_frames(kind))
        image = Image.new("RGB", (640, len(METHODS) * 110), "white")
        draw = ImageDraw.Draw(image)
        timeline = Image.new("RGB", (760, len(METHODS) * 30 + 30), "white")
        td = ImageDraw.Draw(timeline)
        data[kind] = {}
        for row, method in enumerate(METHODS):
            settings = dict(DEFAULT_SETTINGS.as_dict(), sampling=method, target_frames=5,
                            sample_fps=1/2.4, interval_seconds=2.4, max_resolution=128)
            started = perf_counter()
            result = video.prepare_video(source, settings, available_frames=5)
            elapsed = perf_counter() - started
            times = [f.timestamp for f in result.frames]
            images = [Image.open(io.BytesIO(f.png_bytes)).convert("RGB") for f in result.frames]
            previews = [np.asarray(im.resize((32, 32)), dtype=np.int16) for im in images]
            differences = [float(np.abs(b-a).mean()) / 255 for a, b in zip(previews, previews[1:])]
            data[kind][method] = {
                "timestamps": times, "seconds": elapsed, "selected": len(times),
                "max_gap": max((b-a for a, b in zip(times, times[1:])), default=0),
                "motion_selected": result.motion_selected_count,
                "adjacent_difference": differences,
                "near_duplicate_pairs": sum(d <= .015 for d in differences),
                "retained_raw_bytes": result.max_retained_raw_bytes,
                "scene_candidates": result.scene_candidates,
            }
            draw.text((0, row * 110 + 82), method, fill="black")
            td.text((0, row * 30 + 20), method, fill="black")
            td.line((150, row * 30 + 25, 750, row * 30 + 25), fill="gray")
            for index, (frame, time) in enumerate(zip(images, times)):
                image.paste(frame, (index * 128, row * 110))
                draw.text((index * 128, row * 110 + 96), f"{time:.1f}", fill="black")
                x = 150 + int(time * 50)
                td.ellipse((x-3, row*30+22, x+3, row*30+28), fill=(20, 70, 170))
        image.save(output / f"{kind}-contact.png")
        timeline.save(output / f"{kind}-timeline.png")
    (output / "metrics.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
