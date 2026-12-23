"""Offline streaming audio tests using disposable WAV and optional AAC fixtures."""
import io
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from services import audio


def wav_bytes(seconds=3, rate=8000):
    result = io.BytesIO()
    with wave.open(result, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes((b"\x00\x40" * rate) * seconds)
    return result.getvalue()


class AudioPreparationTests(unittest.TestCase):
    def test_pcm_streaming_overlap_resampling_and_partial_tail(self):
        segments = list(audio.iter_segments(wav_bytes(), sample_rate=16000,
                                            segment_seconds=2, overlap_seconds=1))
        self.assertEqual([(s.start, s.end) for s in segments], [(0, 2), (1, 3)])
        self.assertEqual([len(s.samples) for s in segments], [32000, 32000])
        self.assertEqual(segments[0].samples.dtype.name, "float32")
        self.assertAlmostEqual(float(segments[0].samples[100]), 0.5)
        tail = list(audio.iter_segments(wav_bytes(), sample_rate=8000, segment_seconds=2))
        self.assertEqual([(s.start, s.end) for s in tail], [(0, 2), (2, 3)])
        evidence = audio.prepare_audio_evidence(wav_bytes(), 1.5, 2.5, sample_rate=8000,
                                                max_evidence_seconds=2)
        self.assertEqual((evidence.start, evidence.end, len(evidence.samples)), (1.5, 2.5, 8000))

    def test_longer_than_previous_limit_and_duration_rejection(self):
        source = wav_bytes(seconds=125)
        segments = list(audio.iter_segments(source, sample_rate=8000, segment_seconds=30,
                                            max_duration=130))
        self.assertEqual((segments[-1].start, segments[-1].end), (120, 125))
        with self.assertRaisesRegex(ValueError, "duration"):
            list(audio.iter_segments(source, sample_rate=8000, max_duration=120))

    def test_changed_file_and_cancellation_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            path.write_bytes(wav_bytes())
            iterator = audio.iter_segments(path, sample_rate=8000, segment_seconds=1)
            next(iterator)
            with path.open("ab") as out:
                out.write(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                next(iterator)
        calls = iter([False, True])
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            list(audio.iter_segments(wav_bytes(), sample_rate=8000, cancel=lambda: next(calls, True)))

    def test_validation_and_wav_do_not_import_av(self):
        real_import = __import__
        def import_without_av(name, *args, **kwargs):
            if name == "av" or name.startswith("av."):
                raise AssertionError("PCM WAV must not import PyAV")
            return real_import(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=import_without_av):
            self.assertTrue(list(audio.iter_segments(wav_bytes(1), sample_rate=8000)))
        with self.assertRaises(ValueError):
            list(audio.iter_segments(wav_bytes(), segment_seconds=1, overlap_seconds=1))
        with self.assertRaises(ValueError):
            list(audio.iter_segments(wav_bytes(), max_source_bytes=5))
        with self.assertRaises(ValueError):
            audio.prepare_audio_evidence(wav_bytes(), 0, 31)
        with self.assertRaises(ValueError):
            audio.prepare_audio_evidence(wav_bytes(), 4, 5)
        with self.assertRaisesRegex(ValueError, "Truncated"):
            list(audio.iter_segments(wav_bytes()[:-3], sample_rate=8000))

    def test_stereo_downsample_and_event_cancellation(self):
        import threading
        import numpy as np
        raw = io.BytesIO()
        with wave.open(raw, "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes((b"\x00\x40\x00\x00") * 16000)
        result = list(audio.iter_segments(raw.getvalue(), sample_rate=8000, segment_seconds=1))
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0].start, result[0].end), (0, 1))
        np.testing.assert_allclose(result[0].samples, 0.25)
        cancel = threading.Event()
        iterator = audio.iter_segments(wav_bytes(), sample_rate=8000, segment_seconds=1, cancel=cancel)
        next(iterator)
        cancel.set()
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            next(iterator)

    def test_optional_aac_resampled_stream(self):
        try:
            import av
            import numpy as np
        except ImportError:
            self.skipTest("optional PyAV or numpy unavailable")
        output = io.BytesIO()
        try:
            container = av.open(output, mode="w", format="mp4")
            stream = container.add_stream("aac", rate=48000, layout="mono")
            for i in range(50):
                frame = av.AudioFrame.from_ndarray(
                    np.zeros((1, 1024), dtype="f4"), format="fltp", layout="mono")
                frame.sample_rate = 48000
                frame.pts = i * 1024
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
            container.close()
        except (av.FFmpegError, ValueError) as exc:
            self.skipTest("AAC encoder unavailable: {}".format(exc))
        result = list(audio.iter_segments(output.getvalue(), sample_rate=16000,
                                          segment_seconds=0.5, max_duration=5))
        self.assertGreaterEqual(len(result), 2)
        self.assertEqual(result[0].sample_rate, 16000)
        self.assertEqual(result[0].start, 0)
        self.assertAlmostEqual(result[0].end, 0.5)
        self.assertGreater(result[-1].end, 1)
        self.assertTrue(all(np.isfinite(s.samples).all() for s in result))


if __name__ == "__main__":
    unittest.main()
