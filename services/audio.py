"""Bounded, execution-local audio preparation; callers authorize the source."""
from dataclasses import dataclass
import io
import math
import os
from pathlib import Path
import wave

from .media_resources import check_allocation


@dataclass(frozen=True)
class AudioSegment:
    """Mono float32 samples and their actual source-relative coverage."""
    start: float
    end: float
    sample_rate: int
    samples: object


def _cancel(cancel):
    if cancel is not None and (cancel.is_set() if hasattr(cancel, "is_set") else cancel()):
        raise RuntimeError("Audio preparation cancelled.")


def _number(value, name, low, high, *, inclusive_low=True):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value > high
            or (value < low if inclusive_low else value <= low)):
        raise ValueError("Invalid audio {}.".format(name))
    return float(value)


def native_limits():
    from .retrieval.settings import load_settings
    from .retrieval.media import DEFAULT_LIMITS
    return {**DEFAULT_LIMITS, **load_settings()["media"]}


def native_sources(value, settings=None, *, max_source_bytes=256 * 1024 * 1024,
                   max_items=16, interrupt=None):
    """Validate native AUDIO and encode bounded indexing WAVs, never provider payloads.

    The original sample rate is retained. PCM16 conversion is solely the shared
    retrieval decoder interchange; source_revision hashes the original float32
    samples before channel mixing or quantization.
    """
    import hashlib
    import numpy as np
    import torch
    from .audio_config import resolve_audio_config

    policy = resolve_audio_config(settings)
    if not isinstance(value, dict) or not {"waveform", "sample_rate"} <= set(value):
        raise ValueError("Native AUDIO requires waveform and sample_rate.")
    waveform, rate = value["waveform"], value["sample_rate"]
    if type(rate) is not int or not 8000 <= rate <= 192000:
        raise ValueError("Native audio sample_rate must be an integer between 8000 and 192000.")
    if (not isinstance(waveform, torch.Tensor) or waveform.ndim != 3
            or not waveform.dtype.is_floating_point or waveform.layout != torch.strided):
        raise ValueError("Native audio waveform must be a floating tensor [batch, channels, samples].")
    batch, channels, count = waveform.shape
    if not 1 <= batch <= max_items or not 1 <= channels <= 8 or count < 1:
        raise ValueError("Native audio waveform is empty or exceeds batch/channel limits.")
    if count > rate * policy.max_duration:
        raise ValueError("Native audio duration exceeds the configured limit.")
    if batch * channels * count * 4 > max_source_bytes:
        raise ValueError("Native audio exceeds the configured source byte limit.")
    check_allocation(batch * channels * count * 4, "native audio preparation", copies=3)
    result = []
    for index in range(batch):
        if interrupt:
            interrupt()
        digest = hashlib.sha256(f"native-audio:{rate}:{channels}:{count}:".encode("ascii"))
        output = io.BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1 if policy.channels == "mono" else channels)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            for start in range(0, count, 65536):
                if interrupt:
                    interrupt()
                samples = waveform[index, :, start:start + 65536].detach().to(
                    device="cpu", dtype=torch.float32).numpy()
                if not np.isfinite(samples).all() or np.any(np.abs(samples) > 1):
                    raise ValueError("Native audio samples must be finite and normalized to [-1, 1].")
                digest.update(samples.T.copy().tobytes())
                if policy.channels == "mono":
                    samples = samples.mean(axis=0, keepdims=True)
                pcm = np.round(np.clip(samples.T, -1, 1) * 32767).astype("<i2")
                wav.writeframesraw(pcm.tobytes())
        revision = digest.hexdigest()
        result.append({"kind": "audio", "data": output.getvalue(),
                       "name": "native-audio-" + revision + ".wav",
                       "source_revision": revision, "start": 0.0,
                       "end": count / rate, "extraction_method": "native_pcm"})
    if interrupt:
        interrupt()
    return result


class _Source:
    """Guard every decoder read against source replacement or modification."""

    def __init__(self, source, limit, cancel):
        self.cancel = cancel
        self.path = None
        self.initial = None
        if isinstance(source, bytes):
            if not source or len(source) > limit:
                raise ValueError("Audio source exceeds the byte limit or is empty.")
            self.handle = io.BytesIO(source)
        elif isinstance(source, (str, os.PathLike)):
            self.path = Path(source).absolute()
            if any(p.is_symlink() or getattr(p, "is_junction", lambda: False)()
                   for p in (self.path, *self.path.parents)):
                raise ValueError("Audio source links are not permitted.")
            before = self.path.stat()
            if before.st_size < 1 or before.st_size > limit:
                raise ValueError("Audio source exceeds the byte limit or is empty.")
            self.handle = self.path.open("rb")
            opened = os.fstat(self.handle.fileno())
            self.initial = (before, opened)
            try:
                self.check()
            except BaseException:
                self.handle.close()
                raise
        else:
            raise ValueError("Audio source must be authorized bytes or a local path.")

    @staticmethod
    def _signature(stat):
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    def check(self):
        _cancel(self.cancel)
        if self.path is not None:
            try:
                before, opened = self.initial
                current = self.path.stat()
                descriptor = os.fstat(self.handle.fileno())
                if (self._signature(before) != self._signature(current)
                        or self._signature(opened) != self._signature(descriptor)
                        or self._signature(before) != self._signature(opened)
                        or before.st_ctime_ns != current.st_ctime_ns
                        or opened.st_ctime_ns != descriptor.st_ctime_ns):
                    raise ValueError("Audio source changed during preparation.")
            except OSError as exc:
                raise ValueError("Audio source changed during preparation.") from exc

    def read(self, size=-1):
        self.check()
        data = self.handle.read(1024 * 1024 if size < 0 else min(size, 1024 * 1024))
        self.check()
        return data

    def seek(self, *args):
        self.check()
        return self.handle.seek(*args)

    def tell(self):
        return self.handle.tell()

    def seekable(self):
        return True

    def readable(self):
        return True

    def close(self):
        self.handle.close()


def _wav_frames(source, rate, max_duration, cancel):
    import numpy as np

    try:
        with wave.open(source, "rb") as wav:
            channels, width, source_rate, count = (wav.getnchannels(), wav.getsampwidth(),
                                                    wav.getframerate(), wav.getnframes())
            if (channels not in (1, 2) or width != 2 or not 8000 <= source_rate <= 192000
                    or count < 1 or wav.getcomptype() != "NONE"):
                raise ValueError("Expected uncompressed 16-bit mono or stereo PCM WAV.")
            if count > max_duration * source_rate:
                raise ValueError("Audio duration exceeds the configured limit.")
            previous = None
            consumed = output = 0
            while consumed < count:
                _cancel(cancel)
                size = min(4096, count - consumed)
                data = wav.readframes(size)
                if len(data) != size * channels * width:
                    raise ValueError("Truncated PCM WAV.")
                values = np.frombuffer(data, dtype="<i2").astype(np.float32).reshape(-1, channels).mean(axis=1) / 32768
                left = consumed
                if previous is not None:
                    values = np.concatenate((previous, values))
                    left -= 1
                consumed += size
                last = consumed - 1
                target = count * rate // source_rate if consumed == count else None
                end = target if target is not None else ((last * rate) // source_rate + 1)
                if end > output:
                    positions = np.arange(output, end, dtype=np.float64) * source_rate / rate - left
                    samples = np.interp(positions, np.arange(len(values)), values).astype(np.float32)
                    output = end
                    yield samples, None
                previous = values[-1:]
    except (wave.Error, EOFError) as exc:
        raise ValueError("Invalid PCM WAV.") from exc


def _compressed_frames(source, rate, max_duration, cancel):
    try:
        import av
    except ImportError as exc:
        raise ValueError("Compressed audio requires optional PyAV.") from exc
    import numpy as np

    container = av.open(source, mode="r", options={"threads": "1"})
    try:
        if not container.streams.audio:
            raise ValueError("Audio source contains no audio stream.")
        stream = container.streams.audio[0]
        if stream.duration is not None and stream.time_base is not None:
            if float(stream.duration * stream.time_base) > max_duration:
                raise ValueError("Audio duration exceeds the configured limit.")
        resampler = av.AudioResampler("fltp", "mono", rate)
        origin = expected = None
        count = 0

        def converted(frame):
            nonlocal origin, expected, count
            if frame is None:
                return None
            if frame.pts is None or frame.time_base is None:
                raise ValueError("Compressed audio has no usable timestamps.")
            start = float(frame.pts * frame.time_base)
            if not math.isfinite(start) or start < -1 / rate:
                raise ValueError("Invalid compressed audio timestamps.")
            start = max(0.0, start)
            if expected is not None and abs(start - expected) > 2 / rate:
                raise ValueError("Discontinuous compressed audio timestamps are unsupported.")
            if origin is None:
                origin = start
            expected = start + frame.samples / rate
            count += frame.samples
            if count > max_duration * rate:
                raise ValueError("Audio duration exceeds the configured limit.")
            check_allocation(frame.samples * 4, "decoded audio frame", copies=3)
            values = np.asarray(frame.to_ndarray(), dtype=np.float32).reshape(-1)
            if len(values) != frame.samples or not np.isfinite(values).all():
                raise ValueError("Invalid decoded audio samples.")
            return values, origin

        for frame in container.decode(stream):
            _cancel(cancel)
            if (not frame.sample_rate or frame.samples > frame.sample_rate * 30
                    or len(frame.layout.channels) > 8):
                raise ValueError("Compressed audio frame exceeds resource limits.")
            check_allocation(frame.samples * max(1, len(frame.layout.channels)) * 8,
                             "compressed audio frame", copies=3)
            for item in resampler.resample(frame):
                value = converted(item)
                if value is not None:
                    yield value
        for item in resampler.resample(None):
            value = converted(item)
            if value is not None:
                yield value
    finally:
        container.close()


def iter_segments(source, *, sample_rate=48000, segment_seconds=10, overlap_seconds=0,
                  max_duration=3600, max_source_bytes=256 * 1024 * 1024, cancel=None):
    """Yield bounded mono float32 segments. Paths and bytes must be authorized by the caller.

    Source mutation and timestamp discontinuities fail closed. A partially consumed
    iterator validates only the data read so far; consumers must close it promptly.
    """
    if type(sample_rate) is not int or not 8000 <= sample_rate <= 192000:
        raise ValueError("Invalid audio sample rate.")
    length = _number(segment_seconds, "segment duration", 0, 60, inclusive_low=False)
    overlap = _number(overlap_seconds, "overlap", 0, length)
    duration = _number(max_duration, "duration limit", 0, 86400, inclusive_low=False)
    if overlap >= length or type(max_source_bytes) is not int or not 1 <= max_source_bytes <= 2**31:
        raise ValueError("Invalid audio overlap or source byte limit.")
    size, repeat = round(length * sample_rate), round(overlap * sample_rate)
    if size < 1 or repeat >= size or duration * sample_rate / (size - repeat) > 100000:
        raise ValueError("Audio segmentation exceeds its workload limit.")
    check_allocation(size * 4, "audio segment", copies=5)
    import numpy as np

    stream = _Source(source, max_source_bytes, cancel)
    frames = None
    try:
        magic = stream.read(12)
        stream.seek(0)
        frames = (_wav_frames(stream, sample_rate, duration, cancel)
                  if magic[:4] == b"RIFF" and magic[8:12] == b"WAVE"
                  else _compressed_frames(stream, sample_rate, duration, cancel))
        buffer = np.empty(0, dtype=np.float32)
        offset = last_end = 0
        origin = 0.0
        for samples, frame_origin in frames:
            stream.check()
            if frame_origin is not None:
                origin = frame_origin
            buffer = np.concatenate((buffer, samples))
            cursor = 0
            while len(buffer) - cursor >= size:
                stream.check()
                end = offset + size
                yield AudioSegment(origin + offset / sample_rate, origin + end / sample_rate,
                                   sample_rate, buffer[cursor:cursor + size].copy())
                last_end = end
                step = size - repeat
                cursor += step
                offset += step
            buffer = buffer[cursor:].copy()
        stream.check()
        if last_end == 0 and not len(buffer):
            raise ValueError("Audio source contains no decoded samples.")
        if len(buffer) and offset + len(buffer) > last_end:
            yield AudioSegment(origin + offset / sample_rate, origin + (offset + len(buffer)) / sample_rate,
                               sample_rate, buffer.copy())
    finally:
        try:
            if frames is not None:
                frames.close()
        finally:
            stream.close()


def prepare_audio_evidence(source, start, end, *, sample_rate=48000, max_duration=3600,
                           max_evidence_seconds=30, max_source_bytes=256 * 1024 * 1024,
                           cancel=None):
    """Decode a bounded interval as local samples, not a provider audio capability."""
    start = _number(start, "evidence start", 0, 86400)
    end = _number(end, "evidence end", 0, 86400, inclusive_low=False)
    maximum = _number(max_evidence_seconds, "evidence duration limit", 0, 60, inclusive_low=False)
    if end <= start or end - start > maximum:
        raise ValueError("Invalid or oversized audio evidence interval.")
    import numpy as np
    chunks = []
    actual_start = actual_end = None
    segments = iter_segments(source, sample_rate=sample_rate, segment_seconds=maximum,
                             max_duration=max_duration, max_source_bytes=max_source_bytes, cancel=cancel)
    try:
        for segment in segments:
            if segment.end <= start:
                continue
            if segment.start >= end:
                break
            left = max(0, math.ceil((start - segment.start) * sample_rate - 1e-8))
            right = min(len(segment.samples), math.ceil((end - segment.start) * sample_rate - 1e-8))
            if right > left:
                if actual_start is None:
                    actual_start = segment.start + left / sample_rate
                actual_end = segment.start + right / sample_rate
                chunks.append(segment.samples[left:right].copy())
            if segment.end >= end:
                break
    finally:
        segments.close()
    if not chunks:
        raise ValueError("Audio evidence interval is outside decoded coverage.")
    return AudioSegment(actual_start, actual_end, sample_rate, np.concatenate(chunks))
