"""Bounded local media decoding. Callers, not this module, authorize paths."""
import hashlib
import io
import os
import wave
from pathlib import Path

DEFAULT_LIMITS = {
    "source_bytes": 32 * 1024 * 1024,
    "image_pixels": 16_000_000,
    "duration_seconds": 120,
    "video_frames": 16,
    "derivative_bytes": 16 * 1024 * 1024,
    "assets": 100,
    "annotation_bytes": 32768,
    "verification_bytes": 128 * 1024 * 1024,
    "verification_assets": 4096,
}


def source_bytes(path, limit):
    """Read an already-authorized local file, bounded even if it grows."""
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError("Expected an authorized local file.")
    path = Path(path).absolute()
    if any(part.is_symlink() or getattr(part, "is_junction", lambda: False)()
           for part in (path, *path.parents)):
        raise ValueError("Media source links are not permitted.")
    before = path.stat()
    if before.st_size > limit:
        raise ValueError("Media source exceeds the byte limit.")
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        data = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
    signature = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    final = path.stat()
    # Windows path stat and descriptor fstat report different ctime meanings.
    # Compare ctime within each source, not across the two APIs.
    if (signature(before) != signature(opened) or signature(opened) != signature(after)
            or signature(after) != signature(final) or before.st_ctime_ns != final.st_ctime_ns
            or opened.st_ctime_ns != after.st_ctime_ns):
        raise ValueError("Media source changed during reading.")
    if not data or len(data) > limit:
        raise ValueError("Media source is empty or exceeds the byte limit.")
    return data


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def source_signature(path):
    """Metadata identity for a local reference; not proof of content identity."""
    path = Path(path).absolute()
    if any(part.is_symlink() or getattr(part, "is_junction", lambda: False)()
           for part in (path, *path.parents)):
        raise ValueError("Media source links are not permitted.")
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def image(data, limits):
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(data)) as opened:
        width, height = opened.size
        if width < 1 or height < 1 or width * height > limits["image_pixels"]:
            raise ValueError("Image exceeds the pixel limit.")
        if getattr(opened, "n_frames", 1) != 1:
            raise ValueError("Animated images are not supported.")
        result = ImageOps.exif_transpose(opened).convert("RGB")
        result.load()
        return result


def audio(data, limits, target_rate=48000):
    """Decode bounded uncompressed 16-bit PCM WAV to mono float samples."""
    import numpy as np
    try:
        with wave.open(io.BytesIO(data), "rb") as src:
            channels, width, rate, count = (src.getnchannels(), src.getsampwidth(),
                                             src.getframerate(), src.getnframes())
            if (channels not in (1, 2) or width != 2 or rate < 8000 or rate > 192000
                    or count < 1 or count > rate * limits["duration_seconds"]
                    or src.getcomptype() != "NONE"):
                raise ValueError("Unsupported or oversized PCM WAV.")
            raw = src.readframes(count)
            if len(raw) != count * channels * width:
                raise ValueError("Truncated PCM WAV.")
    except (wave.Error, EOFError) as exc:
        raise ValueError("Expected a valid PCM WAV.") from exc
    values = np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(-1, channels).mean(axis=1) / 32768
    if target_rate != rate:
        size = max(1, round(len(values) * target_rate / rate))
        positions = np.arange(size, dtype=np.float64) * rate / target_rate
        values = np.interp(positions, np.arange(len(values)), values).astype(np.float32)
    return values, count / rate


def video(data, limits, *, with_coverage=False):
    """Reuse the host video sampler; every stored frame is explicitly non-temporal."""
    from comfy_api.latest._input_impl.video_types import VideoFromFile, VideoFromComponents, VideoFromList
    from .. import video as sampler
    from ..video_config import VideoSettings
    from .scenes import select_scene_frames

    source = VideoFromFile(io.BytesIO(data))
    chunks = sampler._inspect(source, (VideoFromFile, VideoFromComponents, VideoFromList), None)
    if len(chunks) != 1 or float(chunks[0]["duration"]) > limits["duration_seconds"]:
        raise ValueError("Video exceeds the duration limit.")
    width, height = chunks[0]["dimensions"]
    if width * height > limits["image_pixels"]:
        raise ValueError("Video exceeds the pixel limit.")
    candidate_count = min(limits["video_frames"] * 4, 64)
    settings = VideoSettings(mode="sampled_frames", sampling="uniform_count",
                             target_frames=candidate_count, max_megapixels=0.5)
    prepared = sampler.prepare_video(source, settings, available_frames=candidate_count,
                                     available_bytes=limits["derivative_bytes"])
    if not prepared.frames or sum(len(f.png_bytes) for f in prepared.frames) > limits["derivative_bytes"]:
        raise ValueError("Video frame budget exceeded.")
    frames, coverage = select_scene_frames(
        [(f.timestamp, f.png_bytes) for f in prepared.frames], limits["video_frames"])
    result = (frames, float(prepared.source_duration))
    return (*result, coverage) if with_coverage else result
