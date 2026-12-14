"""Execution-local, bounded preparation of ComfyUI VIDEO inputs.

Only the host's exact concrete source types are supported. No generic VIDEO
method is called: several host fallbacks materialize or re-encode all media.
"""

import io
import math
import os
import time
from dataclasses import dataclass
from fractions import Fraction

import av
import numpy as np
from PIL import Image

from .video_config import resolve_video_config
from .video_sampling import select_nearest, target_grid

MAX_SOURCE_EDGE = 8192
MAX_SOURCE_PIXELS = 16_777_216
MAX_RAW_FRAME_BYTES = 128 * 1024 * 1024
MAX_DECODED_FRAMES = 32768
MAX_DECODED_PIXELS = 64_000_000_000
MAX_DEMUX_PACKETS = 131072
MAX_SOURCE_READ_BYTES = 2 * 1024 * 1024 * 1024
READ_CHUNK_BYTES = 1024 * 1024
MAX_CHUNKS = 1024
MAX_WIRE_BYTES = 128 * 1024 * 1024
# Includes JSON/image URL fields and a conservative timestamp text part.
FRAME_WIRE_OVERHEAD = 256


@dataclass(frozen=True)
class PreparedFrame:
    timestamp: float
    target_timestamp: float
    source_identity: tuple
    original_dimensions: tuple
    transmitted_dimensions: tuple
    png_bytes: bytes
    encoded_bytes: int
    base64_bytes: int
    wire_bytes: int
    source_dimensions: tuple
    rotation_degrees: int
    crop: tuple | None


@dataclass(frozen=True)
class VideoChunkMetadata:
    index: int
    kind: str
    logical_start: float
    duration: float
    source_dimensions: tuple
    display_dimensions: tuple | None
    rotated_dimensions: tuple | None
    frame_rate: float | None
    active_trim_window: tuple
    crop: tuple | None
    rotation_degrees: int | None
    container_format: str | None


@dataclass(frozen=True)
class PreparedVideo:
    source_kind: str
    source_dimensions: tuple
    source_duration: float
    source_frame_rate: float | None
    active_trim_window: tuple
    container_format: str | None
    segment_start: float
    segment_end: float
    requested_mode: str
    effective_mode: str
    sampling: str
    target_timestamps: tuple
    frames: tuple
    frame_count: int
    duplicate_reductions: int
    effective_fps: float
    frame_allowance: int
    budget_reduced: bool
    encoded_bytes: int
    base64_bytes: int
    wire_bytes: int
    decoded_frames: int
    decoded_pixels: int
    preparation_seconds: float
    frame_timestamps: bool
    requested_fps: float
    requested_target_count: int
    segment_duration: float
    chunks: tuple
    metadata_seconds: float
    decode_seconds: float
    resize_encode_seconds: float
    probe_frames: int
    probe_seconds: float
    max_retained_raw_frames: int
    max_retained_raw_bytes: int


class _MemoryCursor(io.RawIOBase):
    """Independent read cursor over a pinned BytesIO buffer without copying it."""

    def __init__(self, source, interrupt):
        self._view = source.getbuffer()
        self._pos = 0
        self._interrupt = interrupt
        self._read_bytes = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=0):
        _check(self._interrupt)
        if whence == 0:
            pos = offset
        elif whence == 1:
            pos = self._pos + offset
        elif whence == 2:
            pos = len(self._view) + offset
        else:
            raise ValueError("Invalid seek")
        if pos < 0:
            raise ValueError("Negative seek")
        self._pos = pos
        return pos

    def read(self, size=-1):
        _check(self._interrupt)
        if size is None or size < 0:
            size = READ_CHUNK_BYTES
        size = min(size, READ_CHUNK_BYTES)
        end = max(self._pos, min(len(self._view), self._pos + size))
        self._read_bytes += max(0, end - self._pos)
        if self._read_bytes > MAX_SOURCE_READ_BYTES:
            raise ValueError("Video source exceeds the bounded input-read limit")
        result = bytes(self._view[self._pos:end])
        self._pos = end
        return result

    def close(self):
        if not self.closed:
            self._view.release()
        super().close()


def _check(interrupt):
    if interrupt:
        interrupt()


def _dimensions(width, height):
    if (width < 1 or height < 1 or width > MAX_SOURCE_EDGE or height > MAX_SOURCE_EDGE
            or width * height > MAX_SOURCE_PIXELS or width * height * 8 > MAX_RAW_FRAME_BYTES):
        raise ValueError("Video source dimensions exceed the safe decoding limits")


class _FileCursor:
    def __init__(self, source, interrupt):
        self._file = open(source, "rb")
        self._interrupt = interrupt
        self._read_bytes = 0

    def read(self, size=-1):
        _check(self._interrupt)
        size = READ_CHUNK_BYTES if size is None or size < 0 else min(size, READ_CHUNK_BYTES)
        data = self._file.read(size)
        self._read_bytes += len(data)
        if self._read_bytes > MAX_SOURCE_READ_BYTES:
            raise ValueError("Video source exceeds the bounded input-read limit")
        return data

    def seek(self, *args):
        _check(self._interrupt)
        return self._file.seek(*args)

    def tell(self):
        return self._file.tell()

    def close(self):
        self._file.close()


def _source_handle(source, interrupt):
    if type(source) is io.BytesIO:
        return _MemoryCursor(source, interrupt)
    if isinstance(source, (str, os.PathLike)):
        return _FileCursor(os.fspath(source), interrupt)
    raise ValueError("Video file source must be a path or BytesIO")


def _open(source, interrupt):
    handle = _source_handle(source, interrupt)
    try:
        container = av.open(handle, mode="r", options={"threads": "1"})
    except BaseException:
        handle.close()
        raise
    return container, handle


def _close(container, handle):
    try:
        container.close()
    finally:
        handle.close()


def _inspect(video, classes, interrupt):
    """Inspect only metadata and references; return private chunk descriptors."""
    File, Components, List = classes
    _check(interrupt)
    if type(video) is List:
        chunks = video.videos
        if type(chunks) is not list or not 0 < len(chunks) <= MAX_CHUNKS:
            raise ValueError("Invalid or oversized composed video")
        result = []
        for chunk in chunks:
            _check(interrupt)
            if type(chunk) not in (File, Components):
                raise ValueError("Unsupported composed video chunk")
            result.extend(_inspect(chunk, classes, interrupt))
        return result
    if type(video) is Components:
        if video._VideoFromComponents__color_space != "sRGB":
            raise ValueError("HDR video components require an explicit supported color transform")
        components = video._VideoFromComponents__components
        images = components.images
        shape = getattr(images, "shape", ())
        if len(shape) != 4:
            raise ValueError("Video tensor must have BHWC shape")
        count, height, width, channels = map(int, shape)
        _dimensions(width, height)
        if count < 1 or channels not in (1, 3, 4):
            raise ValueError("Video tensor must contain grayscale, RGB, or RGBA frames")
        itemsize = (images.element_size() if hasattr(images, "element_size")
                    else getattr(getattr(images, "dtype", None), "itemsize", 0))
        if not itemsize or width * height * channels * max(4, itemsize) > MAX_RAW_FRAME_BYTES:
            raise ValueError("Video tensor frame exceeds the safe raw-byte limit")
        if isinstance(components.frame_rate, bool):
            raise ValueError("Video tensor frame rate must be positive")
        try:
            rate = Fraction(components.frame_rate)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError) as error:
            raise ValueError("Video tensor frame rate must be finite and positive") from error
        if rate <= 0:
            raise ValueError("Video tensor frame rate must be positive")
        alpha = components.alpha
        if alpha is not None:
            ashape = tuple(alpha.shape)
            if channels == 4 or ashape not in ((count, height, width), (count, height, width, 1)):
                raise ValueError("Separate alpha must match the video tensor and cannot accompany RGBA")
        dtype = getattr(images, "dtype", None)
        if not (getattr(dtype, "is_floating_point", False) or getattr(dtype, "kind", None) == "f"):
            raise ValueError("Video tensor must use a floating-point dtype")
        return [dict(kind="tensor", images=images, alpha=alpha, duration=Fraction(count, 1) / rate,
                     rate=rate, dimensions=(width, height), trim=(0., 0.), format=None,
                     display_dimensions=(width, height), rotated_dimensions=(width, height),
                     rotation=0, crop=None)]
    if type(video) is not File:
        raise ValueError("Unsupported VIDEO implementation; use a built-in file, components, or composed video")
    source = video._VideoFromFile__file
    start = Fraction(str(video._VideoFromFile__start_time))
    trim_duration = Fraction(str(video._VideoFromFile__duration))
    crop = video._VideoFromFile__crop
    if trim_duration < 0:
        raise ValueError("Video trim duration cannot be negative")
    container, handle = _open(source, interrupt)
    try:
        _check(interrupt)
        if not container.streams.video:
            raise ValueError("Video source has no video stream")
        stream = container.streams.video[0]
        width, height = int(stream.width), int(stream.height)
        _dimensions(width, height)
        tb = stream.time_base
        if tb is None or tb <= 0:
            raise ValueError("Video has no usable presentation time base")
        if stream.duration is not None and stream.duration > 0:
            duration = Fraction(stream.duration) * tb
        elif container.duration is not None and container.duration > 0:
            if len(container.streams) != 1:
                raise ValueError("Video stream duration is unknown in a multi-stream container; re-encode with video duration metadata")
            duration = Fraction(container.duration, av.time_base)
            # Matroska's duration element is an end timestamp. FFmpeg exposes
            # it as container duration even when the first PTS is nonzero.
            if ("matroska" in container.format.name.split(",")
                    and container.start_time is not None and container.start_time > 0):
                duration -= Fraction(container.start_time, av.time_base)
        else:
            raise ValueError("Video duration is unknown; re-encode with duration metadata")
        origin = Fraction(stream.start_time or 0) * tb
        start = max(Fraction(0), duration + start) if start < 0 else start
        remaining = duration - start
        if trim_duration:
            remaining = min(remaining, trim_duration)
        if remaining <= 0:
            raise ValueError("Video trim has an empty timeline")
        rate = Fraction(stream.average_rate) if stream.average_rate else None
        return [dict(kind="file", source=source, duration=remaining, rate=rate,
                     dimensions=(width, height), trim=(float(start), float(trim_duration)),
                     format=container.format.name, origin=origin, start=start, crop=crop,
                     display_dimensions=None, rotated_dimensions=None, rotation=None)]
    finally:
        _close(container, handle)


def _iter_frames(chunks, start, end, stats, interrupt):
    offset = Fraction(0)
    for chunk_index, chunk in enumerate(chunks):
        _check(interrupt)
        chunk_end = offset + chunk["duration"]
        if chunk_end <= start:
            offset = chunk_end
            continue
        if offset >= end:
            break
        local_start = max(Fraction(0), start - offset)
        local_end = min(chunk["duration"], end - offset)
        if chunk["kind"] == "tensor":
            rate = chunk["rate"]
            first = max(0, math.ceil(local_start * rate))
            last = min(chunk["images"].shape[0], math.ceil(local_end * rate))
            for index in range(first, last):
                _check(interrupt)
                stats[0] += 1
                stats[1] += math.prod(chunk["dimensions"])
                if stats[0] > MAX_DECODED_FRAMES or stats[1] > MAX_DECODED_PIXELS:
                    raise ValueError("Video exceeds the bounded frame scan work limit")
                yield offset + Fraction(index, 1) / rate, (chunk_index, index), (chunk, index)
        else:
            container, handle = _open(chunk["source"], interrupt)
            try:
                _check(interrupt)
                if not container.streams.video:
                    raise ValueError("Video source has no video stream")
                stream = container.streams.video[0]
                stream.codec_context.thread_count = 1
                absolute_start = chunk["origin"] + chunk["start"] + local_start
                if absolute_start > chunk["origin"]:
                    container.seek(int(absolute_start / stream.time_base), stream=stream, backward=True)
                previous = None
                done = False
                for packet_index, packet in enumerate(container.demux(stream)):
                    _check(interrupt)
                    if packet_index >= MAX_DEMUX_PACKETS:
                        raise ValueError("Video exceeds the bounded packet scan work limit")
                    decoded = packet.decode()
                    if len(decoded) > 1:
                        decoded.clear()
                        raise ValueError("Video packet produced multiple frames and exceeds candidate retention policy")
                    frame = decoded.pop() if decoded else None
                    del decoded
                    if frame is not None:
                        try:
                            if hasattr(stats, "observe"):
                                stats.observe(frame)
                            _check(interrupt)
                            _dimensions(frame.width, frame.height)
                            stats[0] += 1
                            stats[1] += frame.width * frame.height
                            if stats[0] > MAX_DECODED_FRAMES or stats[1] > MAX_DECODED_PIXELS:
                                raise ValueError("Video exceeds the bounded decode work limit")
                            if frame.pts is None or frame.time_base is None:
                                raise ValueError("Video frame has no presentation timestamp; re-encode the source")
                            rotation = int(round(frame.rotation // 90)) % 4 if frame.rotation else 0
                            chunk["rotation"] = rotation * 90
                            rotated = ((frame.height, frame.width) if rotation % 2
                                       else (frame.width, frame.height))
                            chunk["rotated_dimensions"] = rotated
                            chunk["display_dimensions"] = rotated
                            if chunk["crop"] is not None:
                                from comfy_api.latest._util import normalize_crop_rect
                                rect = normalize_crop_rect(*chunk["crop"], *rotated)
                                if rect is not None:
                                    chunk["display_dimensions"] = rect[2:]
                            absolute = Fraction(frame.pts) * frame.time_base
                            if previous is not None and absolute <= previous:
                                raise ValueError("Video presentation timestamps are not strictly increasing; re-encode the source")
                            previous = absolute
                            local = absolute - chunk["origin"] - chunk["start"]
                            if local < local_start:
                                continue
                            if local >= local_end:
                                done = True
                                break
                            yield offset + local, (chunk_index, frame.pts, frame.time_base.numerator,
                                                   frame.time_base.denominator), (chunk, frame)
                        finally:
                            frame = None
                    if done:
                        break
            finally:
                _close(container, handle)
        offset = chunk_end


def _tensor_array(value):
    if hasattr(value, "detach"):
        value = value.detach().to(device="cpu", dtype=__import__("torch").float32)
    array = value.numpy() if hasattr(value, "numpy") else np.asarray(value)
    if array.dtype.kind != "f" or not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise ValueError("Video tensor values must be finite floats in [0, 1]")
    return (array * 255).astype("uint8")


def _encode(candidate, edge, interrupt):
    chunk, frame = candidate
    try:
        _check(interrupt)
        if chunk["kind"] == "tensor":
            _check(interrupt)
            array = _tensor_array(chunk["images"][frame])
            _check(interrupt)
            alpha = chunk["alpha"]
            if alpha is not None:
                _check(interrupt)
                a = _tensor_array(alpha[frame])
                _check(interrupt)
                if a.ndim == 2:
                    a = a[..., None]
                if array.shape[-1] == 1:
                    array = np.repeat(array, 3, axis=-1)
                array = np.concatenate((array, a), axis=-1)
            if array.shape[-1] == 1:
                array = array[..., 0]
            picture = Image.fromarray(array)
        else:
            from comfy_api.latest._util import normalize_crop_rect
            from av.video.reformatter import ColorTrc
            if ("f16" in frame.format.name or "f32" in frame.format.name
                    or frame.color_trc in (ColorTrc.ARIB_STD_B67, ColorTrc.SMPTE2084)):
                raise ValueError("HDR or floating-point video color requires an explicit supported color transform")
            has_alpha = (frame.format.name == "pal8"
                         or any(component.is_alpha for component in frame.format.components))
            rotation = int(round(frame.rotation // 90)) % 4 if frame.rotation else 0
            original = (frame.height, frame.width) if rotation % 2 else (frame.width, frame.height)
            fmt = "rgba" if has_alpha else "rgb24"
            if not rotation and chunk["crop"] is None and max(original) > edge:
                scale = edge / max(original)
                _check(interrupt)
                frame = frame.reformat(width=max(1, round(original[0] * scale)),
                                       height=max(1, round(original[1] * scale)),
                                       format=fmt, threads=1)
                _check(interrupt)
            array = frame.to_ndarray(format=fmt)
            _check(interrupt)
            if rotation:
                array = np.rot90(array, k=rotation, axes=(0, 1))
            if chunk["crop"] is not None:
                rect = normalize_crop_rect(*chunk["crop"], array.shape[1], array.shape[0])
                if rect:
                    x, y, w, h = rect
                    array = array[y:y + h, x:x + w]
            picture = Image.fromarray(array)
        if chunk["kind"] == "tensor" or rotation or chunk["crop"] is not None:
            original = picture.size
        if max(original) > edge:
            scale = edge / max(original)
            size = (max(1, round(original[0] * scale)), max(1, round(original[1] * scale)))
            if picture.size != size:
                _check(interrupt)
                picture = picture.resize(size, Image.Resampling.LANCZOS)
                _check(interrupt)
        _check(interrupt)
        output = io.BytesIO()
        picture.save(output, format="PNG")
        _check(interrupt)
        return original, picture.size, output.getvalue()
    finally:
        candidate = frame = None


def prepare_video(video, video_config=None, *, available_frames=None, available_bytes=None, interrupt=None):
    """Inspect and sample a VIDEO without retaining source handles or tensors."""
    started = time.perf_counter()
    settings = resolve_video_config(video_config)
    if settings.mode == "native":
        raise ValueError("Native video preparation is not qualified; select sampled_frames or auto")
    for name, value in (("available_frames", available_frames), ("available_bytes", available_bytes)):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"{name} must be a nonnegative integer")
    allowance = min(settings.max_frames, 32, available_frames if available_frames is not None else 32)
    if allowance == 0:
        raise ValueError("No video frame allowance remains")
    wire_limit = min(MAX_WIRE_BYTES, available_bytes if available_bytes is not None else MAX_WIRE_BYTES)
    if wire_limit == 0:
        raise ValueError("No video wire-byte allowance remains")
    from comfy_api.latest._input_impl.video_types import VideoFromFile, VideoFromComponents, VideoFromList
    classes = (VideoFromFile, VideoFromComponents, VideoFromList)
    metadata_start = time.perf_counter()
    chunks = _inspect(video, classes, interrupt)
    metadata_seconds = time.perf_counter() - metadata_start
    duration = sum((c["duration"] for c in chunks), Fraction(0))
    start = Fraction(str(settings.start_time))
    end = duration if settings.end_time == -1 else Fraction(str(settings.end_time))
    if end > duration:
        raise ValueError("Video end_time exceeds the logical source duration; select an earlier end")
    if start >= end:
        raise ValueError("Selected video segment is empty or starts beyond the source duration")
    targets = target_grid(start, end, settings.sample_fps, settings.sampling, allowance)
    class DecodeStats(list):
        def __init__(self):
            super().__init__([0, 0])
            self.candidates = {}
            self.maximum = [0, 0]

        def record(self, candidates):
            try:
                self.candidates = {id(candidate[1]): sum(p.buffer_size for p in candidate[1].planes)
                                   for candidate in candidates
                                   if candidate is not None and candidate[0]["kind"] == "file"}
                self.check(self.candidates)
            finally:
                candidates = None

        def observe(self, frame):
            try:
                sizes = dict(self.candidates)
                sizes[id(frame)] = sum(plane.buffer_size for plane in frame.planes)
                self.check(sizes)
            finally:
                frame = None

        def check(self, sizes):
            count, size = len(sizes), sum(sizes.values())
            self.maximum[0] = max(self.maximum[0], count)
            self.maximum[1] = max(self.maximum[1], size)
            if count > 2 or size > MAX_RAW_FRAME_BYTES:
                raise ValueError("Video retained raw frame candidates exceed the safe byte limit")

    stats = DecodeStats()
    frames = []
    wire = encoded = base64_bytes = 0
    iterator = _iter_frames(chunks, start, end, stats, interrupt)
    decode_seconds = [0.]
    encode_seconds = 0.
    def timed_frames():
        item = None
        try:
            while True:
                mark = time.perf_counter()
                try:
                    item = next(iterator)
                except StopIteration:
                    decode_seconds[0] += time.perf_counter() - mark
                    return
                except BaseException:
                    decode_seconds[0] += time.perf_counter() - mark
                    raise
                decode_seconds[0] += time.perf_counter() - mark
                yield item
                del item
        finally:
            item = None
            iterator.close()

    def retained(first, second):
        try:
            stats.record((first, second))
        finally:
            first = second = None

    timed = timed_frames()
    selection = select_nearest(timed, targets, start, end, interrupt, retained)
    candidate = None
    try:
        for index, target, timestamp, identity, candidate in selection:
            _check(interrupt)
            mark = time.perf_counter()
            original, transmitted, png = _encode(candidate, settings.max_resolution, interrupt)
            encode_seconds += time.perf_counter() - mark
            b64 = 4 * ((len(png) + 2) // 3)
            frame_wire = b64 + FRAME_WIRE_OVERHEAD
            wire += frame_wire
            if wire > wire_limit:
                raise ValueError("Encoded video exceeds the available wire-byte budget; reduce frames or resolution")
            encoded += len(png)
            base64_bytes += b64
            chunk = candidate[0]
            source_dimensions = (chunk["dimensions"] if chunk["kind"] == "tensor"
                                 else (candidate[1].width, candidate[1].height))
            rotation = (0 if chunk["kind"] == "tensor" else
                        (int(round(candidate[1].rotation // 90)) % 4 * 90 if candidate[1].rotation else 0))
            frames.append(PreparedFrame(float(timestamp), float(target), identity, original, transmitted,
                                         png, len(png), b64, frame_wire, source_dimensions, rotation,
                                         tuple(chunk["crop"]) if chunk["crop"] is not None else None))
            # Release the selected source before advancing the decoder. The
            # sampler owns only its preceding/following candidates.
            del candidate
    finally:
        candidate = None
        try:
            selection.close()
        finally:
            try:
                timed.close()
            finally:
                iterator.close()
    if not frames:
        raise ValueError("No video frames exist in the selected segment")
    first = chunks[0]
    desired = math.ceil((end - start) * Fraction(str(settings.sample_fps)))
    offset = Fraction(0)
    chunk_metadata = []
    for i, chunk in enumerate(chunks):
        chunk_metadata.append(VideoChunkMetadata(
            i, chunk["kind"], float(offset), float(chunk["duration"]), chunk["dimensions"],
            chunk["display_dimensions"], chunk["rotated_dimensions"],
            float(chunk["rate"]) if chunk["rate"] else None,
            chunk["trim"], tuple(chunk["crop"]) if chunk["crop"] is not None else None,
            chunk["rotation"], chunk["format"]))
        offset += chunk["duration"]
    dimensions = first["dimensions"] if all(c["dimensions"] == first["dimensions"] for c in chunks) else None
    rate = first["rate"] if all(c["rate"] == first["rate"] for c in chunks) else None
    _check(interrupt)
    return PreparedVideo(
        "composed" if type(video) is VideoFromList else first["kind"], dimensions,
        float(duration), float(rate) if rate else None, first["trim"] if len(chunks) == 1 else None,
        first["format"] if len(chunks) == 1 else None, float(start), float(end),
        settings.mode, "sampled_frames", settings.sampling, tuple(map(float, targets)), tuple(frames),
        len(frames), len(targets) - len(frames), len(frames) / float(end - start), allowance,
        settings.sampling == "uniform" and desired > allowance, encoded, base64_bytes, wire,
        *stats, time.perf_counter() - started, settings.frame_timestamps,
        settings.sample_fps, desired, float(end - start), tuple(chunk_metadata),
        metadata_seconds, decode_seconds[0], encode_seconds, 0, metadata_seconds,
        *stats.maximum)
