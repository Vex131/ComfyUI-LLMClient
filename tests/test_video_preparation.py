import io
import base64
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from fractions import Fraction
from unittest.mock import patch

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))

import numpy as np
import torch
from PIL import Image
from comfy_api.latest._input_impl.video_types import VideoFromFile, VideoFromComponents, VideoFromList
from comfy_api.latest._util import VideoComponents

from services import video
from services.video_config import VideoSettings
from tests.video_fixtures import video_bytes


def tensor_video(count=4, rate=2, channels=3, alpha=None):
    images = torch.stack([torch.full((8, 12, channels), i / max(1, count - 1))
                          for i in range(count)])
    return VideoFromComponents(VideoComponents(images=images, frame_rate=Fraction(rate), alpha=alpha))


def video_settings(**changes):
    return dict(VideoSettings(sampling="fixed_fps", remove_duplicates=False).as_dict(), **changes)


class VideoPreparationTests(unittest.TestCase):
    def test_open_keyboard_interrupt_closes_owned_cursor(self):
        source = io.BytesIO(b"video")
        cursors = []
        def interrupted(handle, **kwargs):
            cursors.append(weakref.ref(handle))
            raise KeyboardInterrupt("open cancelled")
        with patch.object(video.av, "open", new=interrupted), self.assertRaises(KeyboardInterrupt):
            video._open(source, None)
        cursor = cursors[0]()
        self.assertTrue(cursor is None or cursor.closed)
        self.assertFalse(source.closed)
        source.write(b"more")

    @unittest.skipUnless(sys.implementation.name == "cpython", "immediate lifetime observation requires CPython")
    def test_decoder_releases_invalid_frame_before_container_close(self):
        live = weakref.WeakSet()
        at_close = []
        class Plane:
            buffer_size = 40
        class Frame:
            width, height, rotation, time_base, pts = 32, 24, 0, Fraction(1), None
            planes = (Plane(),)
            def __init__(self):
                live.add(self)
        class Packet:
            def decode(self):
                return [Frame()]
        class Stream:
            time_base = Fraction(1)
            codec_context = type("Codec", (), {})()
        class Container:
            streams = type("Streams", (), {"video": [Stream()]})()
            def demux(self, stream):
                yield Packet()
            def close(self):
                at_close.append(len(live))
        chunk = dict(kind="file", source="A", duration=Fraction(1), origin=Fraction(0),
                     start=Fraction(0), dimensions=(32, 24), crop=None)
        with patch.object(video, "_open", return_value=(Container(), io.BytesIO())), \
             self.assertRaisesRegex(ValueError, "timestamp"):
            list(video._iter_frames([chunk], 0, 1, [0, 0], None))
        self.assertEqual(at_close, [0])

    @unittest.skipUnless(sys.implementation.name == "cpython", "immediate lifetime observation requires CPython")
    def test_actual_decoder_chunk_boundary_lifetime(self):
        live = weakref.WeakSet()
        observed = []
        sizes = {}
        class Plane:
            def __init__(self, size):
                self.buffer_size = size
        class Frame:
            width, height, rotation, time_base = 32, 24, 0, Fraction(1)
            def __init__(self, pts, label):
                self.pts = pts
                self.label = label
                self.planes = (Plane(sizes.get(label, 40)),)
                live.add(self)
                observed.append((label, len(live)))
        class Packet:
            def __init__(self, pts, label):
                self.pts, self.label = pts, label
            def decode(self):
                return [Frame(self.pts, self.label)]
        class Stream:
            time_base = Fraction(1)
            codec_context = type("Codec", (), {})()
        class Container:
            def __init__(self, name):
                self.name = name
                self.streams = type("Streams", (), {"video": [Stream()]})()
            def seek(self, *args, **kwargs):
                pass
            def demux(self, stream):
                for pts, label in ([(0, "A0"), (1, "A1")] if self.name == "A"
                                   else [(0, "B0"), (1, "B1"), (2, "B2")]):
                    yield Packet(pts, label)
            def close(self):
                pass
        def chunk(name, start):
            return dict(kind="file", source=name, duration=Fraction(1), origin=Fraction(0),
                        start=Fraction(start), dimensions=(32, 24), crop=None, rate=None,
                        trim=(float(start), 1.), format="fake", rotation=None,
                        display_dimensions=None, rotated_dimensions=None)
        chunks = [chunk("A", 0), chunk("B", 2)]
        with patch.object(video, "_inspect", return_value=chunks), \
             patch.object(video, "_open", side_effect=lambda source, interrupt: (Container(source), io.BytesIO())), \
             patch.object(video, "_encode", new=lambda *_: ((32, 24), (32, 24), b"png")), \
             patch.object(video, "_dimensions"):
            result = video.prepare_video(object(), video_settings(), available_frames=2)
        self.assertEqual(max(count for _, count in observed), 2, observed)
        self.assertEqual(result.max_retained_raw_frames, 2)
        self.assertEqual(result.max_retained_raw_bytes, 80)
        self.assertEqual([frame.timestamp for frame in result.frames], [0., 1.])
        self.assertEqual([frame.source_identity for frame in result.frames],
                         [(0, 0, 1, 1), (1, 2, 1, 1)])
        self.assertEqual(len(live), 0)
        self.assertEqual(observed, [
            ("A0", 1), ("A1", 1), ("B0", 1), ("B1", 1), ("B2", 1),
            ("A0", 1), ("A1", 2), ("B0", 2), ("B1", 2), ("B2", 2)])
        observed.clear()
        sizes.update(A1=10, B0=50)
        def guard(size, purpose, **kwargs):
            if purpose == "retained raw video frames" and size > 80:
                raise ValueError("Host resource exhaustion: retained raw video frames")
        with patch.object(video, "_inspect", return_value=chunks), \
             patch.object(video, "_open", side_effect=lambda source, interrupt: (Container(source), io.BytesIO())), \
             patch.object(video, "_encode", new=lambda *_: ((32, 24), (32, 24), b"png")), \
             patch.object(video, "_dimensions"), \
             patch.object(video, "check_allocation", side_effect=guard), \
             self.assertRaisesRegex(ValueError, "resource exhaustion"):
            video.prepare_video(object(), video_settings(), available_frames=2)
        self.assertEqual(observed, [
            ("A0", 1), ("A1", 1), ("B0", 1), ("B1", 1), ("B2", 1),
            ("A0", 1), ("A1", 2), ("B0", 2)])

    def test_actual_live_decoded_frames_never_exceed_two(self):
        # Track object lifetime, not the retention callback's self-reported count.
        # Sparse targets leave many intervening source frames after a selection.
        live = weakref.WeakSet()
        observed = []

        class Plane:
            buffer_size = 40

        class Frame:
            planes = (Plane(),)
            width, height, rotation = 32, 24, 0

        def decode(chunks, start, end, stats, interrupt):
            for index in range(20):
                frame = Frame()
                live.add(frame)
                observed.append(len(live))
                yield Fraction(index, 10), (0, index), (chunks[0], frame)
                del frame

        source = VideoFromFile(io.BytesIO(video_bytes()))
        with patch.object(video, "_iter_frames", side_effect=decode), \
                patch.object(video, "_encode", new=lambda *_: ((32, 24), (32, 24), b"png")):
            # Metadata dimension checks use their independent source limits.
            with patch.object(video, "_dimensions"):
                result = video.prepare_video(source, video_settings(), available_frames=2)
        self.assertEqual(result.frame_count, 2)
        self.assertEqual(result.max_retained_raw_frames, 2)
        self.assertEqual(result.max_retained_raw_bytes, 80)
        self.assertLessEqual(max(observed), 2)
        self.assertEqual(len(live), 0)

    def test_hdr_tensor_color_rejected_before_transfer(self):
        for color_space in ("HDR", "HDR PQ"):
            source = VideoFromComponents(
                VideoComponents(images=torch.full((2, 8, 12, 3), .5), frame_rate=Fraction(2)),
                color_space=color_space)
            with self.subTest(color_space=color_space), \
                    patch.object(video, "_tensor_array", side_effect=AssertionError("must not transfer")), \
                    self.assertRaisesRegex(ValueError, "HDR.*color transform"):
                video.prepare_video(source)

    def pixel(self, frame):
        return Image.open(io.BytesIO(frame.png_bytes)).getpixel((0, 0))

    def test_components_contents_determinism_immutable_and_alpha(self):
        source = tensor_video(alpha=torch.full((4, 8, 12), .5))
        settings = VideoSettings(sampling="fixed_fps", sample_fps=2)
        result = video.prepare_video(source, settings)
        self.assertEqual([self.pixel(f) for f in result.frames],
                         [(0, 0, 0, 127), (85, 85, 85, 127), (170, 170, 170, 127), (255, 255, 255, 127)])
        self.assertEqual(tuple(f.png_bytes for f in result.frames),
                         tuple(f.png_bytes for f in video.prepare_video(source, settings).frames))
        self.assertEqual(result.effective_mode, "sampled_frames")
        with self.assertRaises(FrozenInstanceError):
            result.frame_count = 1
        self.assertEqual(result.wire_bytes, sum(f.wire_bytes for f in result.frames))

    def test_budget_and_fixed_grid(self):
        source = tensor_video(count=12)
        result = video.prepare_video(source, video_settings(), available_frames=2)
        self.assertEqual(len(result.target_timestamps), 2)
        self.assertEqual([f.timestamp for f in result.frames], [0., 5.5])
        self.assertTrue(result.budget_reduced)
        with self.assertRaisesRegex(ValueError, "allowance|restriction"):
            video.prepare_video(source, video_settings(sampling="fixed_fps", context_overflow="error"), available_frames=2)
        with self.assertRaisesRegex(ValueError, "wire-byte"):
            video.prepare_video(source, available_bytes=1)
        with self.assertRaisesRegex(ValueError, "allowance"):
            video.prepare_video(source, available_frames=0)
        with patch.object(video, "_inspect", side_effect=AssertionError("decoded")):
            for kwargs in ({"available_frames": 0}, {"available_bytes": 0}):
                with self.assertRaisesRegex(ValueError, "allowance"):
                    video.prepare_video(source, **kwargs)
        with self.assertRaisesRegex(ValueError, "Selected video segment is empty or exceeds"):
            video.prepare_video(source, video_settings(end_time=7))
        self.assertEqual(result.base64_bytes, sum(len(base64.b64encode(f.png_bytes)) for f in result.frames))
        with self.assertRaisesRegex(ValueError, "wire-byte"):
            video.prepare_video(source, available_frames=2, available_bytes=result.wire_bytes - 1)

    def test_bytesio_real_media_trim_crop_and_independent_cursor(self):
        data = video_bytes()
        stream = io.BytesIO(data)
        stream.seek(7)
        source = VideoFromFile(stream, start_time=.5, duration=1, crop=(2, 2, 16, 12))
        result = video.prepare_video(source)
        self.assertEqual(stream.tell(), 7)
        self.assertEqual([f.timestamp for f in result.frames], [0., .5])
        self.assertEqual([self.pixel(f)[0] for f in result.frames], [50, 100])
        self.assertEqual(result.frames[0].original_dimensions, (16, 12))
        with ThreadPoolExecutor(max_workers=2) as pool:
            outputs = list(pool.map(lambda _: video.prepare_video(source), range(2)))
        self.assertEqual([f.png_bytes for f in outputs[0].frames],
                         [f.png_bytes for f in outputs[1].frames])
        self.assertFalse(stream.closed)
        self.assertEqual(stream.tell(), 7)

    def test_composed_timeline_and_no_materialization(self):
        source = VideoFromList([VideoFromFile(io.BytesIO(video_bytes())),
                                VideoFromFile(io.BytesIO(video_bytes()))])
        with patch.object(VideoFromList, "get_components", side_effect=AssertionError), \
             patch.object(VideoFromList, "get_stream_source", side_effect=AssertionError):
            result = video.prepare_video(source, VideoSettings(start_time=1.5, end_time=2.5))
        self.assertEqual([f.timestamp for f in result.frames], [1.5, 2.])
        self.assertEqual([self.pixel(f)[0] for f in result.frames], [150, 0])

    def test_file_tensor_chunk_transitions(self):
        classes = (VideoFromFile, VideoFromComponents, VideoFromList)
        file_chunk = video._inspect(VideoFromFile(io.BytesIO(video_bytes())), classes, None)[0]
        tensor_chunk = video._inspect(tensor_video(), classes, None)[0]
        for chunks in ([file_chunk, tensor_chunk], [tensor_chunk, file_chunk]):
            with self.subTest(first=chunks[0]["kind"]), \
                 patch.object(video, "_inspect", return_value=chunks):
                result = video.prepare_video(object(), available_frames=2)
            self.assertEqual([f.timestamp for f in result.frames], [0., 3.5])
            self.assertLessEqual(result.max_retained_raw_frames, 2)
            self.assertGreater(result.max_retained_raw_bytes, 0)

    def test_invalid_sources_cancel_and_native(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            video.prepare_video(object())
        with self.assertRaisesRegex(ValueError, "Native"):
            video.prepare_video(tensor_video(), VideoSettings(mode="native"))
        with self.assertRaises(Exception):
            video.prepare_video(VideoFromFile(io.BytesIO(b"not video")))
        calls = []
        def stop():
            calls.append(1)
            if len(calls) == 3:
                raise RuntimeError("cancel")
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            video.prepare_video(tensor_video(), interrupt=stop)

    def test_unknown_concrete_subclass_never_materializes(self):
        class Untrusted(VideoFromFile):
            def get_components(self):
                raise AssertionError("materialized")
            def get_duration(self):
                raise AssertionError("probed")
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            video.prepare_video(Untrusted(io.BytesIO(video_bytes())))

    def test_cancel_inside_probe_and_discarded_preroll_closes_source(self):
        buffer = io.BytesIO(video_bytes(pts=tuple(range(12)), codec="mpeg4"))
        source = VideoFromFile(buffer, start_time=2., duration=1.)
        inside = [False]
        read = video._MemoryCursor.read
        def wrapped(cursor, size=-1):
            inside[0] = True
            try:
                return read(cursor, size)
            finally:
                inside[0] = False
        def interrupt():
            if inside[0]:
                raise RuntimeError("cancel probe")
        with patch.object(video._MemoryCursor, "read", wrapped), self.assertRaisesRegex(RuntimeError, "cancel probe"):
            video.prepare_video(source, interrupt=interrupt)
        self.assertFalse(buffer.closed)
        calls = [0]
        original = video._dimensions
        def dimension(width, height):
            calls[0] += 1
            original(width, height)
        def cancel_preroll():
            if calls[0] >= 3:
                raise RuntimeError("cancel preroll")
        with patch.object(video, "_dimensions", dimension), self.assertRaisesRegex(RuntimeError, "cancel preroll"):
            video.prepare_video(source, interrupt=cancel_preroll)
        self.assertFalse(buffer.closed)
        self.assertGreater(video.prepare_video(source).frame_count, 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device unavailable to the host Python process")
    def test_small_gpu_tensor_selected_frames(self):
        source = tensor_video()
        components = source._VideoFromComponents__components
        components.images = components.images.to("cuda")
        before = components.images.clone()
        result = video.prepare_video(source)
        self.assertGreater(result.frame_count, 0)
        self.assertTrue(torch.equal(before, components.images))

    def test_real_path_audio_only_and_probe_limits(self):
        with tempfile.NamedTemporaryFile(suffix=".mkv", delete=False) as media:
            media.write(video_bytes())
            path = media.name
        try:
            result = video.prepare_video(VideoFromFile(path))
            self.assertEqual(self.pixel(result.frames[0])[0], 0)
            self.assertGreater(video.prepare_video(VideoFromFile(path)).frame_count, 0)
        finally:
            os.unlink(path)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0\0" * 100)
        with self.assertRaisesRegex(ValueError, "no video stream"):
            video.prepare_video(VideoFromFile(io.BytesIO(buffer.getvalue())))

    def test_tensor_resource_and_invalid_values(self):
        with patch("services.media_resources.available_memory", return_value=10), \
                self.assertRaisesRegex(ValueError, "resource exhaustion"):
            video.prepare_video(tensor_video())
        source = tensor_video()
        source._VideoFromComponents__components.images[0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            video.prepare_video(source)
        with self.assertRaisesRegex(ValueError, "frame rate"):
            video.prepare_video(VideoFromComponents(VideoComponents(
                images=torch.zeros((1, 2, 2, 3)), frame_rate=True)))
        with self.assertRaisesRegex(ValueError, "floating-point"):
            video.prepare_video(VideoFromComponents(VideoComponents(
                images=torch.zeros((1, 2, 2, 3), dtype=torch.uint8), frame_rate=1)))

    def test_per_frame_cpu_transfer_fractional_rate_and_unchanged_source(self):
        source = tensor_video()
        source._VideoFromComponents__components.frame_rate = Fraction(3, 2)
        images = source._VideoFromComponents__components.images
        before = images.clone()
        original = video._tensor_array
        dimensions = []
        def checked(frame):
            dimensions.append(frame.ndim)
            return original(frame)
        with patch.object(video, "_tensor_array", side_effect=checked):
            result = video.prepare_video(source, video_settings())
        self.assertTrue(torch.equal(images, before))
        self.assertTrue(all(d == 3 for d in dimensions))
        self.assertEqual(len(dimensions), result.frame_count)
        self.assertEqual(result.source_frame_rate, 1.5)

    def test_24fps_to_10fps_real_entry_point(self):
        source = tensor_video(count=24, rate=24)
        result = video.prepare_video(source, VideoSettings(sampling="fixed_fps", sample_fps=10))
        self.assertEqual([frame.source_identity[1] for frame in result.frames],
                         [0, 2, 5, 7, 10, 12, 14, 17, 19, 22])

    def test_float_color_rejected_at_preparation_entry(self):
        import av
        source = VideoFromFile(io.BytesIO(video_bytes()))
        frame = av.VideoFrame(32, 24, "gbrpf32le")
        chunk = dict(kind="file", crop=None, dimensions=(32, 24))
        def injected(*args):
            yield Fraction(0), (0, 0), (chunk, frame)
        with patch.object(video, "_iter_frames", injected), self.assertRaisesRegex(ValueError, "floating-point"):
            video.prepare_video(source)

    def test_real_paletted_gif_alpha(self):
        frame = Image.new("P", (8, 8), color=1)
        frame.putpalette([0, 0, 0, 255, 0, 0] + [0, 0, 0] * 254)
        frame.putpixel((0, 0), 0)
        output = io.BytesIO()
        frame.save(output, format="GIF", transparency=0, duration=1000)
        result = video.prepare_video(VideoFromFile(io.BytesIO(output.getvalue())))
        image = Image.open(io.BytesIO(result.frames[0].png_bytes)).convert("RGBA")
        self.assertEqual(image.getpixel((0, 0))[3], 0)
        self.assertEqual(image.getpixel((1, 1)), (255, 0, 0, 255))

    def test_heterogeneous_chunk_metadata(self):
        a = VideoFromFile(io.BytesIO(video_bytes(width=32, height=24)), start_time=.5, duration=1)
        b = VideoFromFile(io.BytesIO(video_bytes(width=40, height=20, rate=Fraction(4))),
                          crop=(2, 2, 20, 10))
        result = video.prepare_video(VideoFromList([a, b]), video_settings())
        self.assertIsNone(result.source_dimensions)
        self.assertIsNone(result.source_frame_rate)
        self.assertEqual([c.source_dimensions for c in result.chunks], [(32, 24), (40, 20)])
        self.assertEqual([c.frame_rate for c in result.chunks], [2., 4.])
        self.assertEqual([c.logical_start for c in result.chunks], [0., 1.])
        self.assertEqual(result.chunks[0].active_trim_window, (.5, 1.))
        self.assertEqual(result.chunks[1].display_dimensions, (20, 10))
        self.assertEqual(result.chunks[1].crop, (2, 2, 20, 10))
        self.assertEqual(result.frames[-1].source_dimensions, (40, 20))
        self.assertEqual(result.segment_duration, 2.)
        self.assertEqual(result.requested_target_count, 4)
        self.assertLessEqual(result.max_retained_raw_frames, 2)
        self.assertGreater(result.max_retained_raw_bytes, 0)

    def test_raw_candidate_limit_and_cleanup(self):
        source = VideoFromFile(io.BytesIO(video_bytes()))
        with patch.object(video, "_dimensions"), \
             patch("services.media_resources.available_memory", return_value=100), \
             self.assertRaisesRegex(ValueError, "resource exhaustion"):
            video.prepare_video(source, video_settings())
        self.assertFalse(source._VideoFromFile__file.closed)
        self.assertGreater(video.prepare_video(source).frame_count, 0)

    def test_decoder_error_closes_container_and_preserves_buffer(self):
        buffer = io.BytesIO(video_bytes())
        source = VideoFromFile(buffer)
        original_open = video._open
        calls = [0]
        closed = []
        class BrokenPacket:
            def decode(self):
                raise RuntimeError("synthetic decoder failure")
        class ContainerProxy:
            def __init__(self, wrapped):
                self.wrapped = wrapped
                self.streams = wrapped.streams
            def demux(self, stream):
                yield BrokenPacket()
            def close(self):
                closed.append(True)
                self.wrapped.close()
        def open_with_failure(*args):
            container, handle = original_open(*args)
            calls[0] += 1
            return (ContainerProxy(container), handle) if calls[0] == 2 else (container, handle)
        with patch.object(video, "_open", side_effect=open_with_failure), \
             self.assertRaisesRegex(RuntimeError, "synthetic decoder failure"):
            video.prepare_video(source)
        self.assertTrue(closed)
        self.assertFalse(buffer.closed)
        self.assertGreater(video.prepare_video(source).frame_count, 0)

    def test_decoder_container_closed_on_encode_base_exception_and_wire_failure(self):
        source = VideoFromFile(io.BytesIO(video_bytes()))
        original_open = video._open
        closed = []
        class Proxy:
            def __init__(self, wrapped):
                self.wrapped = wrapped
                self.streams = wrapped.streams
            def __getattr__(self, name):
                return getattr(self.wrapped, name)
            def close(self):
                closed.append(True)
                self.wrapped.close()
        def opened(*args):
            container, handle = original_open(*args)
            return Proxy(container), handle
        with patch.object(video, "_open", side_effect=opened), \
             patch.object(video, "_encode", side_effect=KeyboardInterrupt), \
             self.assertRaises(KeyboardInterrupt):
            video.prepare_video(source)
        self.assertEqual(len(closed), 3)
        closed.clear()
        with patch.object(video, "_open", side_effect=opened), \
             self.assertRaisesRegex(ValueError, "wire-byte"):
            video.prepare_video(source, available_bytes=1)
        self.assertEqual(len(closed), 3)
        self.assertFalse(source._VideoFromFile__file.closed)

    def test_actual_decoder_empty_multi_and_invalid_pts_packets(self):
        source = VideoFromFile(io.BytesIO(video_bytes()))
        original_open = video._open
        class Plane:
            buffer_size = 40
        class Frame:
            width, height, rotation, time_base = 32, 24, 0, Fraction(1)
            planes = (Plane(),)
            def __init__(self, pts):
                self.pts = pts
        class Packet:
            def __init__(self, values):
                self.values = values
            def decode(self):
                return [Frame(value) for value in self.values]
        class Proxy:
            def __init__(self, wrapped, packets):
                self.wrapped, self.packets = wrapped, packets
                self.streams = wrapped.streams
            def __getattr__(self, name):
                return getattr(self.wrapped, name)
            def demux(self, stream):
                return iter(Packet(values) for values in self.packets)
        for packets, message in (([[]], "No video frames"),
                                 ([[None]], "timestamp"),
                                 ([[0], [0]], "strictly increasing")):
            calls = [0]
            def opened(*args):
                container, handle = original_open(*args)
                calls[0] += 1
                return (Proxy(container, packets) if calls[0] == 2 else container), handle
            with self.subTest(packets=packets), patch.object(video, "_open", side_effect=opened), \
                 patch.object(video, "_encode", new=lambda *_: ((32, 24), (32, 24), b"png")), \
                 self.assertRaisesRegex(ValueError, message):
                video.prepare_video(source, video_settings())
        self.assertFalse(source._VideoFromFile__file.closed)

    def test_vfr_nonzero_pts_and_keyframes(self):
        source = VideoFromFile(io.BytesIO(video_bytes(pts=(4, 5, 8, 10))))
        import av
        with av.open(io.BytesIO(video_bytes(pts=(4, 5, 8, 10)))) as container:
            self.assertEqual((container.start_time, container.duration), (2000000, 5500000))
        self.assertEqual(video.prepare_video(source).source_duration, 3.5)
        result = video.prepare_video(source, VideoSettings(sampling="fixed_fps", sample_fps=1,
                                                            end_time=3))
        self.assertEqual([f.timestamp for f in result.frames], [0., .5, 2.])
        self.assertEqual([self.pixel(f)[0] for f in result.frames], [0, 50, 100])

    def test_single_channel_rgba_and_scan_limit(self):
        for channels in (1, 4):
            result = video.prepare_video(tensor_video(channels=channels, count=1))
            self.assertEqual(result.frame_count, 1)
            self.assertEqual(result.frames[0].original_dimensions, (12, 8))
        self.assertGreater(video.prepare_video(tensor_video()).frame_count, 1)
        alpha = torch.full((1, 8, 12), .5)
        gray = video.prepare_video(tensor_video(count=1, channels=1, alpha=alpha))
        self.assertEqual(self.pixel(gray.frames[0]), (0, 0, 0, 127))

    def test_resize_before_png_and_early_wire_failure(self):
        source = VideoFromFile(io.BytesIO(video_bytes(width=100, height=50)))
        result = video.prepare_video(source, VideoSettings(max_megapixels=.002048))
        self.assertEqual(result.frames[0].original_dimensions, (100, 50))
        self.assertEqual(result.frames[0].transmitted_dimensions, (64, 32))
        self.assertEqual(result.frames[0].source_dimensions, (100, 50))
        self.assertEqual(result.frames[0].transmitted_dimensions,
                         Image.open(io.BytesIO(result.frames[0].png_bytes)).size)

    def test_cancel_between_frames_and_chunks(self):
        source = VideoFromList([VideoFromFile(io.BytesIO(video_bytes())),
                                VideoFromFile(io.BytesIO(video_bytes()))])
        original = video._encode
        calls = [0]
        def encode(*args):
            value = original(*args)
            calls[0] += 1
            return value
        def interrupt():
            if calls[0]:
                raise RuntimeError("between frames")
        with patch.object(video, "_encode", side_effect=encode), \
             self.assertRaisesRegex(RuntimeError, "between frames"):
            video.prepare_video(source, interrupt=interrupt)
        self.assertEqual(calls[0], 1)
        opened = [0]
        original_open = video._open
        def open_chunk(*args):
            opened[0] += 1
            if opened[0] == 4:  # two metadata opens, then second decode open
                raise RuntimeError("between chunks")
            return original_open(*args)
        with patch.object(video, "_open", side_effect=open_chunk), \
             self.assertRaisesRegex(RuntimeError, "between chunks"):
            video.prepare_video(source)
        self.assertGreater(video.prepare_video(source).frame_count, 0)

    def test_real_odd_dimensions(self):
        result = video.prepare_video(VideoFromFile(io.BytesIO(video_bytes(width=33, height=25))))
        self.assertEqual(result.frames[0].original_dimensions, (33, 25))
        self.assertEqual(self.pixel(result.frames[0]), (0, 0, 0))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg CLI unavailable for display matrix fixture")
    def test_real_rotation_crop_and_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "source.mkv")
            wav_path = os.path.join(directory, "audio.wav")
            dest = os.path.join(directory, "rotated.mp4")
            with open(source, "wb") as stream:
                stream.write(video_bytes(pattern=True))
            with wave.open(wav_path, "wb") as wav:
                wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                wav.writeframes(b"\0\0" * 16000)
            subprocess.run([shutil.which("ffmpeg"), "-v", "error", "-display_rotation", "90",
                            "-noautorotate", "-i", source, "-i", wav_path, "-map", "0:v:0",
                            "-map", "1:a:0", "-c:v", "mpeg4", "-q:v", "1", "-c:a", "aac",
                            "-y", dest], check=True, capture_output=True)
            result = video.prepare_video(VideoFromFile(dest, start_time=.5, duration=1,
                                                       crop=(2, 2, 16, 20)))
            self.assertEqual(result.frames[0].original_dimensions, (16, 20))
            self.assertEqual([frame.timestamp for frame in result.frames], [0., .5])
            import av
            with av.open(dest) as container:
                decoded = list(container.decode(video=0))
            expected = np.rot90(decoded[1].to_ndarray(format="rgb24"),
                                k=int(round(decoded[1].rotation // 90)) % 4)[2:22, 2:18]
            np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(result.frames[0].png_bytes))), expected)
            self.assertNotEqual(tuple(expected[0, 0]), tuple(expected[-1, -1]))

    def test_interframe_gop_preroll_and_crop_content(self):
        import av
        raw = video_bytes(pts=tuple(range(12)), pattern=True, codec="mpeg4")
        with av.open(io.BytesIO(raw)) as container:
            decoded = list(container.decode(video=0))
        self.assertTrue(decoded[0].key_frame)
        self.assertTrue(any(not frame.key_frame for frame in decoded[1:]))
        result = video.prepare_video(VideoFromFile(io.BytesIO(raw), start_time=2., duration=1.,
                                                   crop=(2, 2, 16, 12)),
                                     VideoSettings(sampling="fixed_fps", sample_fps=2))
        expected = decoded[4].to_ndarray(format="rgb24")[2:14, 2:18]
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(result.frames[0].png_bytes))), expected)
        self.assertGreater(result.decoded_frames, result.frame_count)


if __name__ == "__main__":
    unittest.main()
