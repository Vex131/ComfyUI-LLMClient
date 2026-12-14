"""Reusable, content-controlled visual fixtures for focused live qualification.

No facts about the shapes are included in inference prompts. The answer key is
separate qualification metadata. Media is generated only into a chosen local
test directory; permanent evidence retains hashes rather than raw payloads.
"""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw


def picture(index):
    image = Image.new("RGB", (320, 240), "white")
    draw = ImageDraw.Draw(image)
    if index == 0:
        draw.ellipse((90, 50, 230, 190), fill=(230, 20, 20))
    elif index == 1:
        draw.rectangle((90, 50, 230, 190), fill=(20, 40, 230))
    else:
        draw.polygon(((160, 40), (70, 200), (250, 200)), fill=(20, 170, 40))
    return image


def clip(path, duration=6, fps=2):
    """Lossless CFR fixture; chronological thirds contain distinct shapes."""
    count = duration * fps
    with av.open(str(path), "w", format="matroska") as container:
        stream = container.add_stream("ffv1", rate=Fraction(fps))
        stream.width, stream.height, stream.pix_fmt = 320, 240, "bgr0"
        for index in range(count):
            image = picture(min(2, index * 3 // count))
            frame = av.VideoFrame.from_ndarray(np.asarray(image), format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, fps)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return {"duration_seconds": duration, "fps": fps, "source_frames": count,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def generate(directory):
    directory.mkdir(parents=True, exist_ok=True)
    short = directory / "llm-phase02-short.mkv"
    longer = directory / "llm-phase02-longer.mkv"
    reference = directory / "llm-phase02-reference.png"
    picture(1).save(reference, format="PNG")
    result = {
        "short": {"name": short.name, **clip(short)},
        "longer": {"name": longer.name, **clip(longer, duration=90, fps=1)},
        "reference": {"name": reference.name, "sha256": hashlib.sha256(reference.read_bytes()).hexdigest()},
        "answer_key": {"sequence": ["red circle", "blue square", "green triangle"],
                       "short_scene_starts_seconds": [0, 2, 4],
                       "longer_scene_starts_seconds": [0, 30, 60],
                       "reference_matches": "middle scene, blue square"},
    }
    (directory / "llm-phase02-fixtures.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(generate(parser.parse_args().directory), indent=2))
