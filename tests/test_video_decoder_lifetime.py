"""CPython lifetime observations at actual decoder and source boundaries."""
import io
import os
import sys
import unittest
import weakref
from contextlib import ExitStack
from fractions import Fraction
from unittest.mock import patch

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))

import numpy as np
from PIL import Image

from services import video
from services.video_config import VideoSettings
from tests.test_video_preparation import video_settings


@unittest.skipUnless(sys.implementation.name == "cpython", "immediate lifetime observation requires CPython")
class DecoderLifetimeTests(unittest.TestCase):
    def fixture(self, specs):
        live = weakref.WeakValueDictionary()
        events = []
        state = {"stage": None}
        chunks = []

        class Plane:
            def __init__(self, size):
                self.buffer_size = size

        class Frame:
            width, height, rotation, time_base = 32, 24, 0, Fraction(1)
            format = type("Format", (), {"name": "rgb24", "components": ()})()
            color_trc = 0

            def __init__(self, label, pts, size):
                self.label, self.pts, self.planes = label, pts, (Plane(size),)
                live[label] = self
                events.append(("decoded", label, tuple(sorted(live))))
                state["stage"] = "decoded:" + label

            def to_ndarray(self, format):
                return np.zeros((24, 32, 3), dtype=np.uint8)

        class Packet:
            def __init__(self, entries):
                self.entries = entries

            def decode(self):
                if self.entries == "error":
                    raise RuntimeError("decoder failure")
                return [Frame(*entry) for entry in self.entries]

        class Stream:
            time_base = Fraction(1)
            codec_context = type("Codec", (), {})()

        class Handle(io.BytesIO):
            def __init__(self, name):
                super().__init__()
                self.name = name

            def close(self):
                events.append(("handle_close", self.name, tuple(sorted(live))))
                super().close()

        class Container:
            def __init__(self, name, packets):
                self.name, self.packets = name, packets
                self.streams = type("Streams", (), {"video": [Stream()]})()

            def seek(self, *args, **kwargs):
                pass

            def demux(self, stream):
                for index, entries in enumerate(self.packets):
                    state["stage"] = f"packet:{self.name}:{index}"
                    events.append(("packet", f"{self.name}:{index}", tuple(sorted(live))))
                    yield Packet(entries)

            def close(self):
                events.append(("close", self.name, tuple(sorted(live))))
                state["stage"] = "closed:" + self.name

        by_name = {}
        for name, start, duration, packets in specs:
            chunks.append(dict(kind="file", source=name, duration=Fraction(duration),
                               origin=Fraction(0), start=Fraction(start), crop=None,
                               dimensions=(32, 24), rate=None, trim=(float(start), float(duration)),
                               format="fake", rotation=None, display_dimensions=None,
                               rotated_dimensions=None))
            by_name[name] = packets

        def opened(name, interrupt):
            return Container(name, by_name[name]), Handle(name)

        return chunks, live, events, state, opened

    def run_fixture(self, specs, *, settings=None, frames=2, byte_limit=None,
                    interrupt=None, png_failure=False):
        chunks, live, events, state, opened = self.fixture(specs)
        with ExitStack() as stack:
            stack.enter_context(patch.object(video, "_inspect", return_value=chunks))
            stack.enter_context(patch.object(video, "_open", side_effect=opened))
            if png_failure:
                stack.enter_context(patch.object(Image.Image, "save", side_effect=RuntimeError("PNG failure")))
            try:
                result = video.prepare_video(
                    object(), settings or video_settings(), available_frames=frames,
                    available_bytes=byte_limit,
                    interrupt=(lambda: interrupt(state)) if interrupt else None)
                return result, live, events, None
            except BaseException as exc:
                # Retain the traceback intentionally when checking source-close lifetime.
                return None, live, events, exc

    def test_one_frame_unique_accounting_and_selection(self):
        result, live, events, error = self.run_fixture(
            [("A", 0, 1, [[("A0", 0, 53)]])], frames=1)
        self.assertIsNone(error)
        self.assertEqual([(f.timestamp, f.source_identity) for f in result.frames],
                         [(0., (0, 0, 1, 1))])
        self.assertEqual((result.max_retained_raw_frames, result.max_retained_raw_bytes), (1, 53))
        self.assertEqual(list(live), [])
        # V2 performs an index pass and an encode pass, each with its own decoder.
        self.assertEqual([e[:2] for e in events if e[0].endswith("close")],
                         [("close", "A"), ("handle_close", "A"),
                          ("close", "A"), ("handle_close", "A")])

    def test_preroll_empty_packet_end_and_exhaustion(self):
        specs = [("A", 2, 2, [[("P0", 0, 10)], [], [("P1", 1, 20)],
                              [("F0", 2, 30)], [("F1", 3, 40)], [("END", 4, 50)]])]
        result, live, events, error = self.run_fixture(specs)
        self.assertIsNone(error)
        self.assertEqual([(f.timestamp, f.source_identity) for f in result.frames],
                         [(0., (0, 2, 1, 1)), (1., (0, 3, 1, 1))])
        # The second pass stops at the selected frame and never decodes the
        # post-segment END packet, so F1 is never retained alongside it.
        self.assertEqual((result.max_retained_raw_frames, result.max_retained_raw_bytes), (2, 70))
        self.assertEqual([e[2] for e in events if e[:2] == ("packet", "A:1")], [(), ()])
        self.assertEqual([e[2] for e in events if e[:2] == ("packet", "A:2")], [(), ()])
        self.assertEqual([e[2] for e in events if e[:2] == ("packet", "A:4")], [(), ("F0",)])
        self.assertEqual([e[2] for e in events if e[:2] == ("packet", "A:5")], [()])
        self.assertEqual([e[2] for e in events if e[:2] == ("close", "A")], [(), ()])
        self.assertEqual(list(live), [])

    def test_early_selection_closes_without_decoding_later_packets(self):
        specs = [("A", 0, 4, [[("F0", 0, 10)], [("F1", 1, 20)],
                              [("F2", 2, 30)], [("F3", 3, 40)]])]
        result, live, events, error = self.run_fixture(specs, frames=1)
        self.assertIsNone(error)
        # Midpoint 1.5 is a tie between 1.0 and 2.0; selection keeps the earlier frame.
        self.assertEqual([(f.timestamp, f.source_identity) for f in result.frames],
                         [(1., (0, 1, 1, 1))])
        # The index pass scans all four frames; the encode pass stops after F1
        # and never decodes the later F2/F3 packets.
        self.assertEqual([e[1] for e in events if e[0] == "decoded"],
                         ["F0", "F1", "F2", "F3", "F0", "F1"])
        self.assertEqual([e[2] for e in events if e[0] == "close"], [(), ()])
        self.assertEqual(list(live), [])

    def test_explicit_decoder_close_releases_current_frame_before_handle_close(self):
        chunks, live, events, _, opened = self.fixture(
            [("A", 0, 1, [[("F0", 0, 17)]])])
        with patch.object(video, "_open", side_effect=opened):
            iterator = video._iter_frames(chunks, 0, 1, [0, 0], None)
            entry = next(iterator)
            self.assertEqual(entry[1], (0, 0, 1, 1))
            del entry
            iterator.close()
        self.assertEqual([e[2] for e in events if e[0].endswith("close")], [(), ()])
        self.assertEqual(list(live), [])

    def test_no_eligible_chunk_and_multiple_preroll_chunks(self):
        specs = [("A", 0, 1, [[("A0", 0, 10)], [("Aend", 1, 20)]]),
                 ("B", 2, 1, [[("B0", 0, 30)], [("B1", 1, 40)]]),
                 ("C", 2, 1, [[("C0", 0, 50)], [("C1", 1, 60)], [("C2", 2, 70)]])]
        result, live, events, error = self.run_fixture(specs)
        self.assertIsNone(error)
        self.assertEqual([(f.timestamp, f.source_identity) for f in result.frames],
                         [(0., (0, 0, 1, 1)), (2., (2, 2, 1, 1))])
        self.assertEqual((result.max_retained_raw_frames, result.max_retained_raw_bytes), (2, 80))
        self.assertEqual([e[2] for e in events if e[:2] == ("close", "B")], [(), ("A0",)])
        self.assertEqual(list(live), [])

    def test_real_raw_limit_includes_discarded_preroll(self):
        ceiling = 128 * 1024 * 1024
        specs = [("A", 0, 1, [[("A0", 0, ceiling // 2)]]),
                 ("B", 2, 1, [[("B0", 0, ceiling // 2 + 1)], [("B2", 2, 1)]])]
        original = video.check_allocation
        def guard(size, purpose, **kwargs):
            if purpose in ("decoded packet frames", "retained raw video frames") and size > ceiling:
                raise ValueError("retained raw frame resources")
            return original(size, purpose, **kwargs)
        with patch.object(video, "check_allocation", side_effect=guard):
            result, live, events, error = self.run_fixture(specs)
        self.assertIsNone(result)
        self.assertIsInstance(error, ValueError)
        self.assertIn("retained raw", str(error))
        self.assertEqual([e[2] for e in events if e[:2] == ("close", "B")], [(), ("A0",)])
        self.assertNotIn("B0", live)
        # B2 is indexed in the first pass; the failing second pass raises while
        # decoding B0 preroll and never reaches the later B2 packet.
        self.assertEqual([e[1] for e in events if e[0] == "decoded"],
                         ["A0", "B0", "B2", "A0", "B0"])

    def test_failure_and_cancellation_close_boundaries(self):
        cases = [
            ("invalid", [("A", 0, 2, [[("bad", None, 10)]])], None, None, False, "bad"),
            ("decoder", [("A", 0, 2, ["error"])], None, None, False, None),
            ("wire", [("A", 0, 2, [[("wire", 0, 10)]])], None, 1, False, "wire"),
            ("png", [("A", 0, 2, [[("png", 0, 10)]])], None, None, True, "png"),
            ("preroll", [("A", 2, 2, [[("pre", 0, 10)]])], "decoded:pre", None, False, "pre"),
            ("between", [("A", 2, 2, [[("pre", 0, 10)], []])], "packet:A:1", None, False, "pre"),
            ("transition", [("A", 0, 1, [[]]), ("B", 0, 1, [[]])], "closed:A", None, False, None),
        ]
        for name, specs, cancel_stage, wire, png, forbidden in cases:
            def interrupt(state):
                if state["stage"] == cancel_stage:
                    raise KeyboardInterrupt("cancel")
            with self.subTest(name=name):
                result, live, events, error = self.run_fixture(
                    specs, byte_limit=wire, png_failure=png,
                    interrupt=interrupt if cancel_stage else None)
                self.assertIsNone(result)
                self.assertIsNotNone(error)
                if cancel_stage:
                    self.assertIsInstance(error, KeyboardInterrupt)
                else:
                    expected = {"invalid": "timestamp",
                                "decoder": "decoder failure", "wire": "wire-byte",
                                "png": "PNG failure"}[name]
                    self.assertIn(expected, str(error))
                closes = [e for e in events if e[0] == "close"]
                handles = [e for e in events if e[0] == "handle_close"]
                self.assertTrue(closes)
                self.assertEqual(len(closes), len(handles))
                if forbidden:
                    self.assertTrue(all(forbidden not in e[2] for e in closes), events)
                    self.assertNotIn(forbidden, live)

    def test_multi_frame_packet_is_released(self):
        result, live, events, error = self.run_fixture(
            [("A", 0, 2, [[("m0", 0, 10), ("m1", 1, 10)]])])
        self.assertIsNone(error)
        self.assertEqual([frame.timestamp for frame in result.frames], [0., 1.])
        # Both frames decoded from the same packet are live simultaneously.
        self.assertEqual((result.max_retained_raw_frames, result.max_retained_raw_bytes), (2, 20))
        self.assertEqual(list(live), [])

    def test_v2_preview_and_encoding_failures_release_frames(self):
        for label, kwargs in (("preview", {"png_failure": True}),
                              ("wire", {"byte_limit": 1})):
            with self.subTest(label=label):
                result, live, events, error = self.run_fixture(
                    [("A", 0, 1, [[(label, 0, 10)]])], settings=VideoSettings(), **kwargs)
                self.assertIsNone(result)
                self.assertIsNotNone(error)
                self.assertNotIn(label, live)
                self.assertTrue(all(label not in event[2] for event in events if event[0] == "close"))
