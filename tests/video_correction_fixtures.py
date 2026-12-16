"""Deterministic, locally generated visual scenes for sampling qualification."""

import io
from fractions import Fraction

import av
import numpy as np
from PIL import Image, ImageDraw


def visual_frames(count=120):
    """A textured street, brief indoor insert, and a moving foreground subject."""
    frames = []
    for n in range(count):
        image = Image.new("RGB", (96, 64), (126, 176, 202))
        d = ImageDraw.Draw(image)
        d.rectangle((0, 40, 95, 63), fill=(75, 77, 72))
        for x in range(0, 96, 16):
            d.rectangle((x, 16, x + 11, 39), fill=(145 + x // 4, 119, 102))
            d.rectangle((x + 3, 21, x + 7, 27), fill=(45, 69, 77))
        if 46 <= n < 51:
            d.rectangle((0, 0, 95, 63), fill=(47, 56, 61))
            d.rectangle((15, 8, 80, 55), fill=(207, 182, 130))
            d.rectangle((25, 18, 69, 45), fill=(35, 49, 43))
            d.line((25, 18, 69, 45), fill=(240, 234, 199), width=3)
        elif n >= 65:
            x = 5 + min(72, n - 65)
            d.rectangle((x, 32, x + 12, 49), fill=(220, 40, 35))
            d.ellipse((x + 3, 24, x + 9, 31), fill=(230, 189, 140))
        frames.append(np.asarray(image, dtype=np.uint8))
    return np.stack(frames)


def motion_frames(count=120):
    """A brief moving subject in an otherwise static textured environment."""
    background = visual_frames(1)[0]
    frames = []
    for n in range(count):
        image = Image.fromarray(background.copy())
        if 35 <= n < 51:
            draw = ImageDraw.Draw(image)
            x = 8 + (n - 35) * 4
            draw.rectangle((x, 25, x + 14, 50), fill=(230, 36, 20))
            draw.ellipse((x + 3, 17, x + 11, 24), fill=(235, 190, 140))
        frames.append(np.asarray(image, dtype=np.uint8))
    return np.stack(frames)


def isoluminant_scene_frames(count=120):
    """Identical brightness/color histogram, but swapped spatial color layout."""
    image = np.zeros((64, 96, 3), dtype=np.uint8)
    image[:, :48] = (200, 0, 0)
    image[:, 48:] = (0, 102, 0)
    image[::8, :] = 0
    other = image[:, ::-1].copy()
    return np.stack([other if 46 <= n < 51 else image for n in range(count)])


def illumination_frames(count=120):
    base = visual_frames(1)[0].astype(np.int16)
    rng = np.random.default_rng(64)
    frames = []
    for n in range(count):
        noise = rng.integers(-1, 2, base.shape, dtype=np.int16)
        frames.append(np.clip(base + noise + (12 if 35 <= n < 51 else 0), 0, 255).astype(np.uint8))
    return np.stack(frames)


def mixed_frames(count=240, combined_camera=False):
    """Drawn timeline with manually labeled changes, not semantic ground truth."""
    frames = []
    for n in range(count):
        image = Image.new("RGB", (144, 80), (120, 170, 196))
        d = ImageDraw.Draw(image)
        pan = min(25, max(0, n - 120))
        if combined_camera and 150 <= n < 180:
            pan += (n - 150) // 3  # camera and subject move together
        d.rectangle((0, 52, 143, 79), fill=(76, 78, 74))
        for x in range(-32, 180, 24):
            x -= pan
            d.rectangle((x, 15, x + 19, 51), fill=(159, 120 + (x % 19), 97))
            d.rectangle((x + 5, 22, x + 12, 32), fill=(48, 73, 83))
            d.line((x, 45, x + 19, 45), fill=(210, 194, 160), width=2)
        if 50 <= n < 115 or 180 <= n < 225:
            d.rectangle((0, 0, 143, 79), fill=(89, 79, 69))
            d.rectangle((8, 7, 135, 71), fill=(187, 166, 132))
            for x in range(12, 135, 12):
                d.line((x, 8, x, 70), fill=(170, 150, 122))
            # Alternating wide / close, with a slow moving subject.
            if n < 80 or n >= 180:
                d.ellipse((28, 25, 40, 37), fill=(225, 180, 145))
                d.rectangle((27, 38, 42, 63), fill=(49, 75, 95))
                d.ellipse((100, 25, 112, 37), fill=(200, 152, 120))
                d.rectangle((98, 38, 114, 63), fill=(105, 55, 57))
            else:
                x = 46 + (n - 80) // 3
                d.ellipse((x, 12, x + 35, 46), fill=(225, 180, 145))
                d.rectangle((x - 6, 47, x + 41, 78), fill=(49, 75, 95))
        if 150 <= n < 180:
            x = 10 + (n - 150 if n < 165 else 180 - n) * 5
            d.ellipse((x, 31, x + 10, 41), fill=(231, 190, 147))
            d.rectangle((x - 2, 42, x + 12, 64), fill=(218, 39, 28))
        if 225 <= n < 230:
            d.rectangle((0, 0, 143, 79), fill=(40, 48, 59))
            d.polygon(((20, 65), (70, 8), (125, 65)), fill=(235, 194, 68))
        # Brief fade on the transition into the room.
        if 46 <= n < 50:
            image = Image.blend(image, Image.new("RGB", image.size, (30, 30, 30)),
                                (n - 45) / 6)
        frames.append(np.asarray(image, dtype=np.uint8))
    return np.stack(frames)


def movement_study_frames(kind, count=120):
    """Controlled camera/subject trajectories; labels describe drawn motion only."""
    background = Image.new("RGB", (192, 80), (115, 162, 190))
    d = ImageDraw.Draw(background)
    d.rectangle((0, 52, 191, 79), fill=(72, 78, 75))
    for x in range(0, 192, 16):
        d.rectangle((x, 13 + x % 7, x + 12, 51), fill=(150 + x % 45, 112, 90))
        d.rectangle((x + 3, 23, x + 8, 31), fill=(35, 64, 72))
    frames = []
    for n in range(count):
        camera = min(55, n // 2) if kind in ("camera", "combined") else 0
        image = background.crop((camera, 0, camera + 128, 80))
        draw = ImageDraw.Draw(image)
        if kind != "camera":
            if kind == "slow":
                x = 16 + n // 5
            elif kind == "choreography":
                phase = n % 40
                x = 15 + (phase if phase < 20 else 40 - phase) * 3
            else:
                x = 12 + min(85, n)
            draw.ellipse((x, 29, x + 10, 39), fill=(232, 190, 145))
            draw.rectangle((x - 2, 40, x + 12, 61), fill=(218, 42, 32))
        frames.append(np.asarray(image, dtype=np.uint8))
    return np.stack(frames)


def tensor_source(frames, fps=10):
    import torch
    from comfy_api.latest._input_impl.video_types import VideoFromComponents
    from comfy_api.latest._util import VideoComponents
    return VideoFromComponents(VideoComponents(images=torch.from_numpy(frames.copy()).float() / 255,
                                                frame_rate=Fraction(fps)))


def file_source(frames, fps=10):
    from comfy_api.latest._input_impl.video_types import VideoFromFile
    output = io.BytesIO()
    with av.open(output, "w", format="matroska") as container:
        stream = container.add_stream("ffv1", rate=fps)
        stream.width, stream.height = frames.shape[2], frames.shape[1]
        stream.pix_fmt = "bgr0"
        for pixels in frames:
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return VideoFromFile(io.BytesIO(output.getvalue()))
