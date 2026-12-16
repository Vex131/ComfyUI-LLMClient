"""Execution-local, bounded preparation of ComfyUI VIDEO inputs.

Only the host's exact concrete source types are supported. No generic VIDEO
method is called: several host fallbacks materialize or re-encode all media.
"""

import io
import bisect
import math
import os
import sqlite3
import time
from dataclasses import dataclass, replace
from fractions import Fraction

import av
import numpy as np
from PIL import Image

from .media_resources import check_allocation, check_payload
from .video_config import resolve_video_config
from .video_analysis import VisualAnalyzer
from .video_sampling import select_nearest

READ_CHUNK_BYTES = 1024 * 1024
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
    requested_fps: float | None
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
    requested_count: int = 0
    selected_count: int = 0
    submitted_count: int = 0
    analyzed_count: int = 0
    source_count: int | None = 0
    duplicate_removals: int = 0
    scene_candidates: int = 0
    adjustments: tuple = ()
    estimated_tokens: int | None = None
    available_tokens: int | None = None
    requested_interval: float | None = None
    requested_minimum_fps: float | None = None
    requested_maximum_fps: float | None = None
    represented_scenes: int | None = None
    omitted_scenes: int | None = None
    motion_selected_count: int | None = None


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
    if width < 1 or height < 1:
        raise ValueError("Video source dimensions exceed the safe decoding limits")
    check_allocation(width * height * 8, "video frame")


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
        if type(chunks) is not list or not chunks:
            raise ValueError("Invalid or oversized composed video")
        result = []
        for chunk_index, chunk in enumerate(chunks):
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
        if not itemsize:
            raise ValueError("Video tensor frame has an unsupported dtype")
        check_allocation(width * height * channels * max(4, itemsize), "video tensor frame")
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


def _iter_frames(chunks, start, end, stats, interrupt, seek_hint=None):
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
                if seek_hint is not None:
                    absolute_start = max(absolute_start, chunk["origin"] + chunk["start"] +
                                         max(Fraction(0), seek_hint - offset))
                if absolute_start > chunk["origin"]:
                    container.seek(int(absolute_start / stream.time_base), stream=stream, backward=True)
                previous = None
                done = False
                for packet_index, packet in enumerate(container.demux(stream)):
                    _check(interrupt)
                    decoded = packet.decode()
                    try:
                        packet_sizes = {id(frame): sum(p.buffer_size for p in frame.planes)
                                        for frame in decoded}
                        packet_sizes.update(getattr(stats, "candidates", {}))
                        if hasattr(stats, "observe_packet"):
                            stats.observe_packet(packet_sizes)
                        check_allocation(sum(packet_sizes.values()), "decoded packet frames")
                        decoded.reverse()
                        while decoded:
                            frame = decoded.pop()
                            try:
                                if hasattr(stats, "observe"):
                                    stats.observe(frame)
                                _check(interrupt)
                                _dimensions(frame.width, frame.height)
                                stats[0] += 1
                                stats[1] += frame.width * frame.height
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
                    finally:
                        decoded.clear()
                    if done:
                        break
            finally:
                _close(container, handle)
        offset = chunk_end


class _SparseSeekUnsupported(Exception):
    """A seek did not provide the predecessor needed for exact nearest PTS."""


def _iter_sparse(chunks, targets, start, end, stats, interrupt):
    """Seek backward to each target and verify an eligible predecessor.

    A failed/ambiguous seek falls back to the ordinary sequential index.
    The existing decoder owns all packet/frame cleanup and safety checks.
    """
    previous = None
    for target in targets:
        iterator = _iter_frames(chunks, start, end, stats, interrupt, seek_hint=target)
        selected = None
        try:
            try:
                first = next(iterator, None)
            except (OSError, av.error.FFmpegError) as error:
                raise _SparseSeekUnsupported() from error
            if first is None or (first[0] > target and target > start):
                raise _SparseSeekUnsupported()

            def entries():
                nonlocal first
                yield first
                first = None
                yield from iterator

            chooser = select_nearest(entries(), (target,), start, end, interrupt,
                                     getattr(stats, "record", None))
            try:
                try:
                    selected = next(chooser, None)
                except (OSError, av.error.FFmpegError) as error:
                    raise _SparseSeekUnsupported() from error
                if selected is None:
                    raise _SparseSeekUnsupported()
                _, _, timestamp, identity, candidate = selected
                if timestamp != previous:
                    yield timestamp, identity, candidate
                    previous = timestamp
            finally:
                selected = None
                candidate = None
                first = None
                chooser.close()
        finally:
            first = None
            iterator.close()
            if hasattr(stats, "record"):
                stats.record(None, None)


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
            if edge and not rotation and chunk["crop"] is None and max(original) > edge:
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
        if edge and max(original) > edge:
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


def _spread(items, count):
    """Evenly retain both ends without truncating temporal coverage."""
    if count >= len(items):
        return list(items)
    if count <= 0:
        return []
    if count == 1:
        return [items[len(items) // 2]]
    return [items[(i * (len(items) - 1)) // (count - 1)] for i in range(count)]


def _preview(candidate, interrupt):
    try:
        return _preview_impl(candidate, interrupt)
    finally:
        candidate = None


def _preview_impl(candidate, interrupt):
    chunk, frame = candidate
    try:
        if chunk["kind"] == "tensor":
            height, width = chunk["dimensions"][1], chunk["dimensions"][0]
            stride = max(1, math.ceil(max(width, height) / 64))
            _check(interrupt)
            array = _tensor_array(chunk["images"][frame, ::stride, ::stride])
            if array.shape[-1] == 1:
                array = array[..., 0]
            picture = Image.fromarray(array)
            return np.asarray(picture.convert("RGB").resize((32, 32)), dtype=np.int16)
        from comfy_api.latest._util import normalize_crop_rect
        from av.video.reformatter import ColorTrc
        if ("f16" in frame.format.name or "f32" in frame.format.name
                or frame.color_trc in (ColorTrc.ARIB_STD_B67, ColorTrc.SMPTE2084)):
            raise ValueError("HDR or floating-point video color requires an explicit supported color transform")
        rotation = int(round(frame.rotation // 90)) % 4 if frame.rotation else 0
        rotated = (frame.height, frame.width) if rotation % 2 else (frame.width, frame.height)
        rect = normalize_crop_rect(*chunk["crop"], *rotated) if chunk["crop"] is not None else None
        if max(frame.width, frame.height) > 64:
            scale = 64 / max(frame.width, frame.height)
            frame = frame.reformat(width=max(1, round(frame.width * scale)),
                                   height=max(1, round(frame.height * scale)),
                                   format="rgb24", threads=1)
        _check(interrupt)
        array = frame.to_ndarray(format="rgb24")
        if rotation:
            array = np.rot90(array, k=rotation, axes=(0, 1))
        if rect:
            x, y, width, height = rect
            sx, sy = array.shape[1] / rotated[0], array.shape[0] / rotated[1]
            x0, y0 = int(x * sx), int(y * sy)
            x1 = max(x0 + 1, round((x + width) * sx))
            y1 = max(y0 + 1, round((y + height) * sy))
            array = array[y0:y1, x0:x1]
        return np.asarray(Image.fromarray(array).convert("RGB").resize((32, 32)), dtype=np.int16)
    finally:
        candidate = frame = None


class _FrameIndex:
    """Disk-backed compact index; never retains decoded source frames."""
    def __init__(self):
        self.db = sqlite3.connect("")
        self.db.execute("PRAGMA cache_size=-1024")
        self.db.execute("CREATE TABLE frames (n TEXT, d TEXT, scene REAL, motion REAL, preview BLOB, quality REAL)")
        self.db.execute("CREATE TABLE dimensions (width INTEGER, height INTEGER, PRIMARY KEY(width,height))")
        self.count = 0

    def append(self, item):
        timestamp, _identity, scene, motion, preview, quality = item
        self.db.execute("INSERT INTO frames VALUES (?, ?, ?, ?, ?, ?)",
                         (str(timestamp.numerator), str(timestamp.denominator), float(scene),
                          float(motion), preview, float(quality)))
        self.count += 1
        if self.count % 1024 == 0:
            self.db.commit()

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if index < 0:
            index += self.count
        if index < 0 or index >= self.count:
            raise IndexError(index)
        row = self.db.execute("SELECT n, d, scene, motion, preview, quality FROM frames WHERE rowid=?",
                              (index + 1,)).fetchone()
        return Fraction(int(row[0]), int(row[1])), None, row[2], row[3], row[4], row[5]

    def close(self):
        self.db.close()

    def observe_dimensions(self, dimensions):
        self.db.execute("INSERT OR IGNORE INTO dimensions VALUES (?, ?)", tuple(dimensions))

    def dimensions(self):
        yield from self.db.execute("SELECT width, height FROM dimensions")


class _IndexTimes:
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index][0]


class _DecodeStats(list):
    def __init__(self):
        super().__init__([0, 0])
        self.candidates = {}
        self.maximum = [0, 0]

    def check(self, sizes):
        size = sum(sizes.values())
        self.maximum[0] = max(self.maximum[0], len(sizes))
        self.maximum[1] = max(self.maximum[1], size)
        if len(sizes) > 2:
            raise ValueError("Video retained raw frame candidates exceed the safe count limit")
        check_allocation(size, "retained raw video frames")

    def observe(self, frame):
        sizes = dict(self.candidates)
        sizes[id(frame)] = sum(plane.buffer_size for plane in frame.planes)
        self.check(sizes)

    def observe_packet(self, sizes):
        # Packet decoding can materialize several frames at once. Record that
        # real peak independently of the two-candidate selection limit.
        self.maximum[0] = max(self.maximum[0], len(sizes))
        self.maximum[1] = max(self.maximum[1], sum(sizes.values()))

    def record(self, first, second):
        try:
            self.candidates = {id(c[1]): sum(p.buffer_size for p in c[1].planes)
                               for c in (first, second)
                               if c is not None and c[0]["kind"] == "file"}
            self.check(self.candidates)
        finally:
            first = second = None


class _TensorFrameIndex:
    """Arithmetic random access to tensor PTS, without scanning tensor frames."""
    def __init__(self, chunks, start, end):
        self.ranges = []
        self.count = 0
        offset = Fraction(0)
        for chunk_index, chunk in enumerate(chunks):
            chunk_end = offset + chunk["duration"]
            first = max(0, math.ceil((start - offset) * chunk["rate"]))
            last = min(chunk["images"].shape[0], math.ceil((end - offset) * chunk["rate"]))
            if last > first:
                self.ranges.append((self.count, self.count + last - first, offset, first,
                                    chunk["rate"], chunk_index, chunk))
                self.count += last - first
            offset = chunk_end

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if index < 0:
            index += self.count
        if index < 0 or index >= self.count:
            raise IndexError(index)
        for begin, end, offset, first, rate, _, _chunk in self.ranges:
            if begin <= index < end:
                return offset + Fraction(first + index - begin, 1) / rate, None, 0., 0., None
        raise IndexError(index)

    def candidate(self, index):
        for begin, end, offset, first, rate, chunk_index, chunk in self.ranges:
            if begin <= index < end:
                frame = first + index - begin
                return offset + Fraction(frame, 1) / rate, (chunk_index, frame), (chunk, frame)
        raise IndexError(index)


def _prepare_video_v2(video, settings, available_frames, available_bytes, interrupt,
                      available_tokens, token_estimator, started, progress):
    failed_frames = failed_pixels = 0
    failed_maximum = [0, 0]
    for sparse_allowed in (True, False):
        records = _FrameIndex()
        attempt_counts = []
        try:
            result = _prepare_video_v2_indexed(video, settings, available_frames, available_bytes,
                                               interrupt, available_tokens, token_estimator, started,
                                               progress, records, sparse_allowed, attempt_counts)
            if failed_frames:
                result = replace(result, decoded_frames=result.decoded_frames + failed_frames,
                                 decoded_pixels=result.decoded_pixels + failed_pixels,
                                 max_retained_raw_frames=max(result.max_retained_raw_frames, failed_maximum[0]),
                                 max_retained_raw_bytes=max(result.max_retained_raw_bytes, failed_maximum[1]))
            return result
        except _SparseSeekUnsupported:
            failed_frames += sum(item[0] for item in attempt_counts)
            failed_pixels += sum(item[1] for item in attempt_counts)
            for item in attempt_counts:
                failed_maximum[0] = max(failed_maximum[0], item.maximum[0])
                failed_maximum[1] = max(failed_maximum[1], item.maximum[1])
            if not sparse_allowed:
                raise
        finally:
            records.close()


def _prepare_video_v2_indexed(video, settings, available_frames, available_bytes, interrupt,
                              available_tokens, token_estimator, started, progress, records,
                              sparse_allowed=True, attempt_counts=None):
    for name, value in (("available_frames", available_frames), ("available_bytes", available_bytes),
                        ("available_tokens", available_tokens)):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"{name} must be a nonnegative integer")
    if available_frames == 0:
        raise ValueError("No video frame allowance remains")
    if available_bytes == 0:
        raise ValueError("No video wire-byte allowance remains")
    if available_tokens is not None and not callable(token_estimator):
        raise ValueError("A visual token estimator is required for a video context budget")
    from comfy_api.latest._input_impl.video_types import VideoFromFile, VideoFromComponents, VideoFromList
    metadata_start = time.perf_counter()
    chunks = _inspect(video, (VideoFromFile, VideoFromComponents, VideoFromList), interrupt)
    duration = sum((c["duration"] for c in chunks), Fraction(0))
    start = Fraction(str(settings.start_time))
    end = duration if settings.end_time == -1 else Fraction(str(settings.end_time))
    if end > duration or start >= end:
        raise ValueError("Selected video segment is empty or exceeds the source duration")
    metadata_seconds = time.perf_counter() - metadata_start
    method = settings.sampling
    adaptive = method in ("scene_detection", "adaptive_motion", "smart_adaptive")
    preview_required = adaptive or (settings.remove_duplicates and method != "all_frames")
    sparse_targets = None
    if (sparse_allowed and not preview_required and len(chunks) == 1 and
            chunks[0]["kind"] == "file" and "source" in chunks[0] and chunks[0]["rate"] and
            method in ("fixed_fps", "fixed_interval", "uniform_count")):
        fps = (Fraction(str(settings.sample_fps)) if method == "fixed_fps" else
               1 / Fraction(str(settings.interval_seconds)) if method == "fixed_interval" else None)
        demand = (end - start) * fps if fps else None
        grid_count = settings.target_frames if fps is None else -(-demand.numerator // demand.denominator)
        # This only chooses an optimization; all other requests use the exact
        # sequential path and retain their existing, uncapped semantics.
        if 0 < grid_count <= 4096 and grid_count * 8 < (end - start) * chunks[0]["rate"]:
            sparse_targets = tuple(
                ((start + end) / 2 if grid_count == 1 else
                 start + (end - start) * i / (grid_count - 1))
                if fps is None else start + Fraction(i, 1) / fps
                for i in range(grid_count))

    def frame_cost(dimensions, edge):
        if token_estimator is None:
            return None
        width, height = dimensions
        if edge and max(width, height) > edge:
            scale = edge / max(width, height)
            width, height = max(1, round(width * scale)), max(1, round(height * scale))
        cost = token_estimator(width, height)
        if type(cost) is not int or cost < 0:
            raise ValueError("Video token estimator must return a nonnegative integer")
        return cost

    def reject_overflow(n, tokens):
        if ((available_frames is not None and n > available_frames) or
                (available_tokens is not None and tokens is not None and tokens > available_tokens)):
            raise ValueError(f"Video requested at least {n} frames, estimated {tokens} tokens at resolution "
                             f"{settings.max_resolution or 'original'}; available {available_tokens}, "
                              f"provider allowance is {available_frames}.")

    # A nonempty valid representation always needs at least one source frame.
    # Detect a provably impossible budget before any source decoding, for every
    # sampling method and compromise policy.
    reject_overflow(1, frame_cost((1, 1), 0))
    dimension_index = records

    tensor_index = (_TensorFrameIndex(chunks, start, end)
                    if not preview_required and all(c["kind"] == "tensor" for c in chunks) else None)
    if settings.context_overflow == "error" and method == "all_frames" and tensor_index is not None:
        costs = [((last - first), frame_cost(chunk["display_dimensions"] or chunk["dimensions"],
                                              settings.max_resolution))
                 for first, last, _, _, _, _, chunk in tensor_index.ranges]
        total = sum(n * cost for n, cost in costs) if token_estimator is not None else None
        reject_overflow(len(tensor_index), total)
    stats = _DecodeStats()
    if attempt_counts is not None:
        attempt_counts.append(stats)
    analyzer = (VisualAnalyzer(settings.scene_sensitivity, settings.motion_sensitivity,
                               method in ("scene_detection", "smart_adaptive"),
                               method in ("adaptive_motion", "smart_adaptive"))
                if adaptive else None)
    scene_count = 0
    preview_seconds = 0.0
    maximum_dimensions = [0, 0]
    observed_tokens = 0
    scan_start = time.perf_counter()
    last_progress = scan_start
    if tensor_index is not None:
        records = tensor_index
    else:
        iterator = (_iter_sparse(chunks, sparse_targets, start, end, stats, interrupt)
                    if sparse_targets is not None else _iter_frames(chunks, start, end, stats, interrupt))
        try:
            for timestamp, identity, candidate in iterator:
                _check(interrupt)
                dimensions = candidate[0].get("display_dimensions") or candidate[0]["dimensions"]
                dimension_index.observe_dimensions(dimensions)
                maximum_dimensions[0] = max(maximum_dimensions[0], dimensions[0])
                maximum_dimensions[1] = max(maximum_dimensions[1], dimensions[1])
                scene = motion = quality = 0.0
                if preview_required:
                    mark = time.perf_counter()
                    preview = _preview(candidate, interrupt)
                    if adaptive:
                        scene, motion, quality = analyzer.observe(preview)
                        scene_count += bool(scene)
                    preview_seconds += time.perf_counter() - mark
                records.append((timestamp, identity, scene, motion,
                                 preview.astype(np.uint8).tobytes() if preview_required else None, quality))
                if settings.context_overflow == "error" and method == "all_frames":
                    cost = frame_cost(dimensions, settings.max_resolution)
                    if cost is not None:
                        observed_tokens += cost
                    reject_overflow(len(records), observed_tokens if cost is not None else None)
                now = time.perf_counter()
                if progress is not None and now - last_progress >= .5:
                    progress({"analyzed_count": len(records), "selected_count": 0,
                              "timestamp": float(timestamp)})
                    last_progress = now
                del candidate
        finally:
            candidate = None
            iterator.close()
    scan_seconds = time.perf_counter() - scan_start
    if not maximum_dimensions[0]:
        for chunk in chunks:
            dimensions = chunk["display_dimensions"] or chunk["dimensions"]
            dimension_index.observe_dimensions(dimensions)
            maximum_dimensions[0] = max(maximum_dimensions[0], dimensions[0])
            maximum_dimensions[1] = max(maximum_dimensions[1], dimensions[1])
    if not records:
        raise ValueError("No video frames exist in the selected segment")
    times = _IndexTimes(records)
    count = len(records)
    if method == "all_frames":
        indices = range(count)
        requested = count
    elif method in ("fixed_fps", "fixed_interval", "uniform_count"):
        if method == "uniform_count":
            requested = settings.target_frames
            grid_count = requested
        else:
            fps = (Fraction(str(settings.sample_fps)) if method == "fixed_fps"
                   else 1 / Fraction(str(settings.interval_seconds)))
            demand = (end - start) * fps
            requested = -(-demand.numerator // demand.denominator)
            grid_count = requested
        indices = []
        if grid_count > count * 2:
            step = ((end - start) / (grid_count - 1) if method == "uniform_count"
                    else 1 / fps)
            for pos in range(count):
                _check(interrupt)
                lower = start if pos == 0 else (times[pos - 1] + times[pos]) / 2
                upper = end if pos == count - 1 else (times[pos] + times[pos + 1]) / 2
                ratio = (lower - start) / step
                first_target = math.ceil(ratio)
                if pos and ratio.denominator == 1:
                    first_target += 1  # midpoint ties belong to the earlier frame
                last_target = min(grid_count - 1, math.floor((upper - start) / step))
                if first_target <= last_target:
                    indices.append(pos)
        else:
            for i in range(grid_count):
                if method == "uniform_count":
                    target = ((start + end) / 2 if grid_count == 1 else
                              start + (end - start) * i / (grid_count - 1))
                else:
                    target = start + Fraction(i, 1) / fps
                pos = bisect.bisect_left(times, target)
                if pos == count:
                    pos -= 1
                elif pos and target - times[pos - 1] <= times[pos] - target:
                    pos -= 1
                if not indices or indices[-1] != pos:
                    indices.append(pos)
    else:
        baseline = Fraction(1, 1) / Fraction(str(settings.minimum_fps))
        spacing = Fraction(1, 1) / Fraction(str(settings.maximum_fps))
        # Always retain timeline coverage, independently of source frame rate.
        protected = {0, count - 1}
        representative_scores = {}
        representative_spans = {}
        last_coverage = times[0]
        for i in range(1, count - 1):
            if times[i] - last_coverage >= baseline:
                protected.add(i)
                last_coverage = times[i]
        scene_ranges = []
        if method in ("scene_detection", "smart_adaptive"):
            first = 0
            for i in range(1, count):
                if records[i][2] > 0:
                    scene_ranges.append((first, i))
                    first = i
            scene_ranges.append((first, count))
            for first, stop in scene_ranges:
                midpoint = (times[first] + times[stop - 1]) / 2
                span = max(float(times[stop - 1] - times[first]), 1e-9)
                # Temporal centrality avoids selecting transitional boundary
                # frames; visual structure/exposure breaks ties.
                representative = max(range(first, stop), key=lambda i: (
                    records[i][5] - .12 * abs(float(times[i] - midpoint)) / span, -i))
                protected.add(representative)
                representative_scores[representative] = records[first][2] if first else 0.0
                representative_spans[representative] = (first, stop)
        selected = set(protected)
        motion_selected = set()
        motion_strength = {}
        if method in ("adaptive_motion", "smart_adaptive"):
            motion_sum = 0.0
            last = times[0]
            last_preview = np.frombuffer(records[0][4], dtype=np.uint8).astype(np.int16)
            best = None
            for i in range(1, count):
                item = records[i]
                motion_sum += item[3]
                current = np.frombuffer(item[4], dtype=np.uint8).astype(np.int16)
                novelty = float(np.abs(current - last_preview).mean()) / 255.0
                if method == "adaptive_motion":
                    score = item[3]
                    ready = motion_sum >= .11
                else:
                    # A single weighted utility, not independent OR triggers:
                    # progress, novelty, visual quality and time since previous
                    # selection all contribute to the decision.
                    elapsed = min(1.0, float((times[i] - last) / baseline))
                    score = .45 * min(1.0, item[3] * 5) + .30 * novelty + .10 * item[5] + .15 * elapsed
                    readiness = (.45 * min(1.0, motion_sum * 3) + .30 * novelty +
                                 .10 * item[5] + .15 * elapsed)
                    ready = readiness >= .17
                if times[i] - last >= spacing and (best is None or score > best[0]):
                    best = (score, i, current)
                if times[i] - last >= spacing:
                    if ready:
                        selected.add(best[1])
                        motion_selected.add(best[1])
                        motion_strength[best[1]] = motion_sum
                        last = times[best[1]]
                        last_preview = best[2]
                        motion_sum = 0.0
                        best = None
        # Resolve collisions globally, including scene cuts and coverage points.
        # The first frame wins, then scene representatives, motion and coverage.
        # A close final endpoint is not guaranteed.
        spaced = []
        def admit(i):
            position = bisect.bisect_left(spaced, i)
            if position and times[i] - times[spaced[position - 1]] < spacing:
                return
            if position < len(spaced) and times[spaced[position]] - times[i] < spacing:
                return
            spaced.insert(position, i)
        admit(0)
        for i in sorted(representative_scores):
            admit(i)
        for i in sorted(motion_selected):
            admit(i)
        for i in sorted(protected):
            admit(i)
        for i in sorted(selected - protected):
            admit(i)
        indices = spaced
        protected.intersection_update(indices)
        requested = len(indices)
    before_dedup = len(indices)
    if preview_required and settings.remove_duplicates and indices:
        if not adaptive:
            protected = {indices[0], indices[-1]}
        unique = [indices[0]]
        for i in indices[1:]:
            previous_preview = np.frombuffer(records[unique[-1]][4], dtype=np.uint8).astype(np.int16)
            current_preview = np.frombuffer(records[i][4], dtype=np.uint8).astype(np.int16)
            difference = float(np.abs(current_preview - previous_preview).mean()) / 255.0
            progressive_motion = (adaptive and i in motion_selected and
                                  motion_strength.get(i, 0.0) >=
                                  (.04 if method == "smart_adaptive" else .11) and difference > .005)
            if i in protected or difference > .015 or progressive_motion:
                unique.append(i)
        indices = unique
    selected_count = len(indices)
    adjustments = []
    edge = settings.max_resolution

    def reduce_indices(values, limit):
        if limit >= len(values):
            return values
        if limit <= 0:
            return []
        if method in ("scene_detection", "smart_adaptive") and limit <= 2:
            def short_scene(i):
                first, stop = representative_spans[i]
                return (stop - first >= 2 and times[stop - 1] - times[first] <
                        (times[-1] - times[0]) / 10)
            representatives = [i for i in values if i in representative_scores and i != values[0]
                               and short_scene(i)]
            if representatives:
                first_preview = np.frombuffer(records[values[0]][4], dtype=np.uint8).astype(np.int16)
                def distinct_scene(i):
                    image = np.frombuffer(records[i][4], dtype=np.uint8).astype(np.int16)
                    difference = float(np.abs(image - first_preview).mean()) / 255.0
                    return (difference, representative_scores[i], -i)
                best = max(representatives, key=distinct_scene)
                if distinct_scene(best)[0] > .015:
                    return [best] if limit == 1 else sorted([values[0], best])
        if limit == 1:
            target = (times[values[0]] + times[values[-1]]) / 2
            return [min(values, key=lambda i: abs(times[i] - target))]
        if method == "smart_adaptive" and limit >= 4:
            # Reserve explicit slots for distinct scenes and motion before
            # filling temporal gaps. Independent bucket ranking can otherwise
            # discard a short scene or event just because another candidate is
            # closer to the same bucket center.
            result = [values[0], values[-1]]
            candidates = set(values) - set(result)
            def preview(i):
                return np.frombuffer(records[i][4], dtype=np.uint8).astype(np.int16)
            def novelty(i):
                return min(float(np.abs(preview(i) - preview(j)).mean()) / 255.0 for j in result)
            scene_slots = min(limit - len(result), max(1, (limit - 2) // 2))
            for _ in range(scene_slots):
                choices = [i for i in candidates if i in representative_scores]
                if not choices:
                    break
                chosen = max(choices, key=lambda i: (novelty(i), representative_scores[i], -i))
                if novelty(chosen) <= .015:
                    break
                result.append(chosen)
                candidates.remove(chosen)
            motion_slots = min(limit - len(result), max(1, (limit - len(result)) // 2))
            for _ in range(motion_slots):
                choices = [i for i in candidates if i in motion_selected]
                if not choices:
                    break
                chosen = max(choices, key=lambda i: (
                    min(1.0, novelty(i) * 10) *
                    max(records[i][3], motion_strength.get(i, 0.0)),
                    min(abs(times[i] - times[j]) for j in result), -i))
                result.append(chosen)
                candidates.remove(chosen)
            while len(result) < limit and candidates:
                distinct = [i for i in candidates if novelty(i) > .015]
                chosen = max(distinct or candidates, key=lambda i: (
                    min(abs(times[i] - times[j]) for j in result), novelty(i), -i))
                result.append(chosen)
                candidates.remove(chosen)
            return sorted(result)
        result = [values[0]]
        for bucket in range(limit - 2):
            target = times[values[0]] + (times[values[-1]] - times[values[0]]) * (bucket + 1) / (limit - 1)
            lo = bisect.bisect_left(times, target)
            pos = bisect.bisect_left(values, lo)
            pos = max(bisect.bisect_right(values, result[-1]), min(pos, len(values) - (limit - len(result))))
            choices = [pos]
            if pos > bisect.bisect_right(values, result[-1]):
                choices.append(pos - 1)
            if adaptive:
                step = (times[values[-1]] - times[values[0]]) / (limit - 1)
                first = max(bisect.bisect_right(values, result[-1]),
                            bisect.bisect_left(values, bisect.bisect_left(times, target - step / 2)))
                last = min(len(values) - (limit - len(result)),
                           bisect.bisect_left(values, bisect.bisect_left(times, target + step / 2)) - 1)
                if first <= last:
                    choices = range(first, last + 1)
                if method == "smart_adaptive":
                    prior = np.frombuffer(records[result[-1]][4], dtype=np.uint8).astype(np.int16)
                    def utility(p):
                        item = records[values[p]]
                        image = np.frombuffer(item[4], dtype=np.uint8).astype(np.int16)
                        novelty = float(np.abs(image - prior).mean()) / 255.0
                        # A cut back to the already represented composition
                        # should not outrank intervening visible progression.
                        scene = representative_scores.get(values[p], 0.0) * min(1.0, novelty * 10)
                        temporal = 1.0 - min(1.0, abs(float(times[values[p]] - target)) /
                                             max(float(step / 2), 1e-9))
                        motion = max(item[3], motion_strength.get(values[p], 0.0)) * min(1.0, novelty * 10)
                        return (.45 * min(1.0, scene * 3) + .20 * min(1.0, motion * 4) +
                                .45 * min(1.0, novelty * 10) + .10 * item[5] + .10 * temporal, -p)
                    chosen = max(choices, key=utility)
                else:
                    chosen = max(choices, key=lambda p: (representative_scores.get(values[p], 0.0),
                                                         records[values[p]][2],
                                                         records[values[p]][3],
                                                         -abs(times[values[p]] - target), -p))
            else:
                chosen = min(choices, key=lambda p: (abs(times[values[p]] - target), p))
            result.append(values[chosen])
        result.append(values[-1])
        return result

    def estimate(current_edge, n):
        if token_estimator is None:
            return None
        # A component-wise envelope changes aspect ratio and can underestimate
        # square/portrait frames after longest-edge resizing. Evaluate each
        # distinct observed shape at this exact proposed edge instead.
        return max(frame_cost(dimensions, current_edge)
                   for dimensions in dimension_index.dimensions()) * n

    policy = settings.context_overflow
    tokens = estimate(edge, len(indices))
    if available_frames is not None and len(indices) > available_frames:
        if policy in ("error", "reduce_resolution"):
            raise ValueError(f"Video requested {len(indices)} frames, estimated {tokens} tokens at resolution "
                             f"{edge or 'original'}; available {available_tokens}, "
                             f"provider allowance is {available_frames}.")
        indices = reduce_indices(indices, available_frames)
        adjustments.append("provider_frame_limit")
    tokens = estimate(edge, len(indices))
    if available_tokens is not None and tokens > available_tokens:
        if policy == "error":
            raise ValueError(f"Video requested {len(indices)} frames, estimated {tokens} tokens at resolution "
                             f"{edge or 'original'}; available {available_tokens}, provider allowance {available_frames}.")
        if policy in ("reduce_resolution", "balanced"):
            largest = max(maximum_dimensions)
            current = min(edge, largest) if edge else largest
            floor = min(current, settings.min_resolution)
            # Balanced spends at most one quarter of the linear resolution before
            # reducing frames, rather than immediately collapsing to the floor.
            target_floor = max(floor, int(current * .75)) if policy == "balanced" else floor
            while tokens > available_tokens and current > target_floor:
                current = max(target_floor, int(current * .9))
                edge = current
                tokens = estimate(edge, len(indices))
            if edge != settings.max_resolution:
                adjustments.append("reduced_resolution")
        if tokens > available_tokens and policy in ("reduce_frames", "balanced"):
            per_frame = estimate(edge, 1)
            permitted = len(indices) if not per_frame else available_tokens // per_frame
            if policy == "balanced" and permitted < 1:
                # Temporal reduction alone cannot produce a valid representation.
                # Now spend remaining permitted spatial detail, without having
                # collapsed to the floor before considering temporal coverage.
                while per_frame > available_tokens and current > floor:
                    current = max(floor, int(current * .9))
                    edge = current
                    per_frame = estimate(edge, 1)
                permitted = len(indices) if not per_frame else available_tokens // per_frame
                if edge != settings.max_resolution and "reduced_resolution" not in adjustments:
                    adjustments.append("reduced_resolution")
            indices = reduce_indices(indices, min(len(indices), permitted))
            adjustments.append("reduced_frames")
            tokens = estimate(edge, len(indices))
        if tokens > available_tokens or not indices:
            raise ValueError(f"Video cannot fit {len(indices)} frames at minimum resolution; "
                             f"estimated {tokens} tokens, available {available_tokens}.")
    if not indices:
        raise ValueError("No video frame allowance remains")
    if progress is not None:
        progress({"analyzed_count": count, "selected_count": len(indices),
                  "timestamp": float(times[indices[-1]])})
    targets = tuple(times[i] for i in indices)
    frames = []
    encoded = b64_total = wire = 0
    second_stats = _DecodeStats()
    if attempt_counts is not None:
        attempt_counts.append(second_stats)
    decode_start = time.perf_counter()
    if isinstance(records, _TensorFrameIndex):
        def selected_tensor_frames():
            for i in indices:
                _check(interrupt)
                item = records.candidate(i)
                second_stats[0] += 1
                second_stats[1] += math.prod(item[2][0]["dimensions"])
                yield item
        stream = selected_tensor_frames()
    elif sparse_targets is not None:
        stream = _iter_sparse(chunks, targets, start, end, second_stats, interrupt)
    else:
        stream = _iter_frames(chunks, start, end, second_stats, interrupt)
    if sparse_targets is not None:
        def sparse_selection():
            emitted = 0
            for i, item in enumerate(stream):
                if i >= len(targets) or item[0] != targets[i]:
                    raise _SparseSeekUnsupported()
                yield i, targets[i], *item
                emitted += 1
                del item
            if emitted != len(targets):
                raise _SparseSeekUnsupported()
        selection = sparse_selection()
    else:
        selection = select_nearest(stream, targets, start, end, interrupt, second_stats.record)
    try:
        for _, target, timestamp, identity, candidate in selection:
            original, transmitted, png = _encode(candidate, edge, interrupt)
            b64 = 4 * ((len(png) + 2) // 3)
            frame_wire = b64 + FRAME_WIRE_OVERHEAD
            encoded += len(png)
            b64_total += b64
            wire += frame_wire
            check_payload(wire, "video payload")
            if available_bytes is not None and wire > available_bytes:
                raise ValueError("Host resource exhaustion: video exceeds available wire-byte headroom")
            chunk = candidate[0]
            source_dimensions = (chunk["dimensions"] if chunk["kind"] == "tensor"
                                 else (candidate[1].width, candidate[1].height))
            rotation = (0 if chunk["kind"] == "tensor" else
                        (int(round(candidate[1].rotation // 90)) % 4 * 90 if candidate[1].rotation else 0))
            frames.append(PreparedFrame(float(timestamp), float(target), identity, original, transmitted,
                                        png, len(png), b64, frame_wire, source_dimensions, rotation,
                                        tuple(chunk["crop"]) if chunk["crop"] is not None else None))
            del candidate
    finally:
        candidate = None
        selection.close()
        stream.close()
    decode_seconds = time.perf_counter() - decode_start
    first = chunks[0]
    offset = Fraction(0)
    chunk_metadata = []
    for i, chunk in enumerate(chunks):
        chunk_metadata.append(VideoChunkMetadata(
            i, chunk["kind"], float(offset), float(chunk["duration"]), chunk["dimensions"],
            chunk["display_dimensions"], chunk["rotated_dimensions"],
            float(chunk["rate"]) if chunk["rate"] else None, chunk["trim"],
            tuple(chunk["crop"]) if chunk["crop"] is not None else None,
            chunk["rotation"], chunk["format"]))
        offset += chunk["duration"]
    dimensions = first["dimensions"] if all(c["dimensions"] == first["dimensions"] for c in chunks) else None
    rate = first["rate"] if all(c["rate"] == first["rate"] for c in chunks) else None
    return PreparedVideo(
        "composed" if type(video) is VideoFromList else first["kind"], dimensions, float(duration),
        float(rate) if rate else None, first["trim"] if len(chunks) == 1 else None,
        first["format"] if len(chunks) == 1 else None, float(start), float(end),
        settings.mode, "sampled_frames", method, tuple(map(float, targets)), tuple(frames),
        len(frames), requested - selected_count, len(frames) / float(end - start),
        available_frames if available_frames is not None else selected_count,
        bool(adjustments), encoded, b64_total, wire, stats[0] + second_stats[0],
        stats[1] + second_stats[1], time.perf_counter() - started, settings.frame_timestamps,
        settings.sample_fps if method == "fixed_fps" else None,
        requested, float(end - start), tuple(chunk_metadata),
        metadata_seconds, scan_seconds + decode_seconds, 0.0, stats[0], preview_seconds,
        max(stats.maximum[0], second_stats.maximum[0]),
        max(stats.maximum[1], second_stats.maximum[1]),
        requested, selected_count, len(frames), stats[0], None if sparse_targets is not None else count,
        before_dedup - selected_count,
        scene_count, tuple(adjustments), tokens, available_tokens,
        requested_interval=settings.interval_seconds if method == "fixed_interval" else None,
        requested_minimum_fps=settings.minimum_fps if adaptive else None,
        requested_maximum_fps=settings.maximum_fps if adaptive else None,
        represented_scenes=(sum(bisect.bisect_left(indices, first) < bisect.bisect_left(indices, stop)
                                for first, stop in scene_ranges)
                            if method in ("scene_detection", "smart_adaptive") else None),
        omitted_scenes=(sum(bisect.bisect_left(indices, first) == bisect.bisect_left(indices, stop)
                            for first, stop in scene_ranges)
                        if method in ("scene_detection", "smart_adaptive") else None),
        motion_selected_count=(len(motion_selected.intersection(indices))
                               if method in ("adaptive_motion", "smart_adaptive") else None))


def prepare_video(video, video_config=None, *, available_frames=None, available_bytes=None,
                  interrupt=None, available_tokens=None, token_estimator=None, progress=None):
    """Inspect and sample a VIDEO without retaining source handles or tensors."""
    started = time.perf_counter()
    settings = resolve_video_config(video_config)
    if settings.mode == "native":
        raise ValueError("Native video preparation is not qualified; select sampled_frames or auto")
    return _prepare_video_v2(video, settings, available_frames, available_bytes,
                             interrupt, available_tokens, token_estimator, started, progress)
