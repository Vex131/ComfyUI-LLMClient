"""Small real media fixtures generated with the host's existing PyAV."""

import io
from fractions import Fraction

import av
import numpy as np


def video_bytes(pts=(0, 1, 2, 3), width=32, height=24, rate=Fraction(2), pattern=False, codec="ffv1", static=False):
    output = io.BytesIO()
    with av.open(output, "w", format="matroska") as container:
        stream = container.add_stream(codec, rate=rate)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "bgr0" if codec == "ffv1" else "yuv420p"
        if codec != "ffv1":
            stream.codec_context.gop_size = 12
        for i, position in enumerate(pts):
            pixels = np.full((height, width, 3), (i % 6) * 40 if len(pts) > 5 else i * 50, dtype=np.uint8)
            if static:
                pixels.fill(40)
            if pattern:
                shade = 0 if static else (i * 30) % 256
                pixels[:height // 2, :width // 2] = (220, shade, 10)
                pixels[:height // 2, width // 2:] = (10, 200, shade)
                pixels[height // 2:, :width // 2] = (shade, 10, 180)
                pixels[height // 2:, width // 2:] = (180, 170, shade)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = position
            frame.time_base = 1 / Fraction(rate)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return output.getvalue()
