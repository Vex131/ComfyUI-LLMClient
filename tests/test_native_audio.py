"""Offline native AUDIO contract and shared extraction checks; no model inference."""
import io
import os
import sys
import unittest
import wave
from fractions import Fraction
from unittest.mock import patch

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
import torch
from comfy_api.latest._input_impl.video_types import VideoFromComponents, VideoFromFile, VideoFromList
from comfy_api.latest._util import VideoComponents

from services import audio, video
from services.audio_config import resolve_audio_config
from services.video_config import VideoSettings, resolve_video_config
from tests.test_timeouts import load_nodes
from tests.video_fixtures import video_bytes


def native(batch=1, channels=1, seconds=1, rate=8000):
    return {"waveform": torch.zeros(batch, channels, seconds * rate), "sample_rate": rate}


def components(sound=None):
    return VideoFromComponents(VideoComponents(
        images=torch.zeros(4, 8, 12, 3), frame_rate=Fraction(2), audio=sound))


def audiovisual_bytes():
    import av
    import numpy as np
    output = io.BytesIO()
    with av.open(output, "w", format="mp4") as container:
        visual = container.add_stream("mpeg4", rate=2)
        visual.width, visual.height, visual.pix_fmt = 32, 24, "yuv420p"
        sound = container.add_stream("aac", rate=16000, layout="mono")
        for i in range(4):
            frame = av.VideoFrame.from_ndarray(np.zeros((24, 32, 3), dtype=np.uint8), format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 2)
            for packet in visual.encode(frame):
                container.mux(packet)
        for packet in visual.encode():
            container.mux(packet)
        for i in range(32):
            frame = av.AudioFrame.from_ndarray(np.zeros((1, 1024), dtype="f4"), format="fltp", layout="mono")
            frame.sample_rate, frame.pts, frame.time_base = 16000, i * 1024, Fraction(1, 16000)
            for packet in sound.encode(frame):
                container.mux(packet)
        for packet in sound.encode():
            container.mux(packet)
    return output.getvalue()


class NativeAudioTests(unittest.TestCase):
    def test_native_batch_rate_and_channel_conversion(self):
        value = native(batch=2, channels=4)
        records = audio.native_sources(value, {"max_duration": 2, "channels": "mono"})
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["source_revision"], records[1]["source_revision"])
        with wave.open(io.BytesIO(records[0]["data"])) as wav:
            self.assertEqual((wav.getnchannels(), wav.getframerate(), wav.getnframes()), (1, 8000, 8000))
        self.assertTrue(torch.equal(value["waveform"], torch.zeros(2, 4, 8000)))

    def test_invalid_native_contract_and_budgets(self):
        invalid = [
            {}, {"waveform": torch.zeros(1, 8000), "sample_rate": 8000},
            {"waveform": torch.zeros(1, 1, 0), "sample_rate": 8000},
            {"waveform": torch.zeros(1, 1, 8000), "sample_rate": True},
            {"waveform": torch.zeros(1, 1, 8000, dtype=torch.int16), "sample_rate": 8000},
            {"waveform": torch.full((1, 1, 10), float("nan")), "sample_rate": 8000},
            {"waveform": torch.full((1, 1, 10), 2.0), "sample_rate": 8000},
        ]
        for value in invalid:
            with self.subTest(value=list(value)), self.assertRaises(ValueError):
                audio.native_sources(value)
        with self.assertRaisesRegex(ValueError, "duration"):
            audio.native_sources(native(seconds=2), {"max_duration": 1, "channels": "preserve"})
        with self.assertRaisesRegex(ValueError, "byte limit"):
            audio.native_sources(native(), max_source_bytes=100)
        with self.assertRaisesRegex(RuntimeError, "stop"):
            audio.native_sources(native(), interrupt=lambda: (_ for _ in ()).throw(RuntimeError("stop")))

    def test_identity_is_before_mixing_and_config_copy(self):
        value = native(channels=2)
        keep = audio.native_sources(value)[0]
        mono = audio.native_sources(value, {"max_duration": 3, "channels": "mono"})[0]
        self.assertEqual(keep["source_revision"], mono["source_revision"])
        self.assertNotEqual(keep["data"], mono["data"])
        for value in ({"max_duration": float("nan"), "channels": "mono"},
                      {"max_duration": 1, "channels": "stereo"}):
            with self.assertRaises(ValueError):
                resolve_audio_config(value)

    def test_video_default_and_missing_audio_do_not_decode_audio(self):
        config = VideoSettings().as_dict()
        config.pop("include_audio")
        self.assertFalse(resolve_video_config(config).include_audio)
        with patch.object(audio, "iter_segments", side_effect=AssertionError("unexpected decode")):
            self.assertEqual(video.audio_sources(components(native(seconds=2))), [])
            self.assertEqual(video.audio_sources(
                components(), VideoSettings(include_audio=True).as_dict()), [])
            self.assertEqual(video.audio_sources(
                VideoFromFile(io.BytesIO(video_bytes())),
                VideoSettings(include_audio=True).as_dict()), [])

    def test_component_audio_trim_composition_and_cancel(self):
        source = components(native(seconds=2))
        settings = VideoSettings(include_audio=True, start_time=0.5, end_time=1.5).as_dict()
        records = video.audio_sources(source, settings)
        self.assertEqual(len(records), 1)
        self.assertEqual((records[0]["start"], records[0]["end"]), (0.5, 1.5))
        self.assertTrue(records[0]["original_video_identity"])
        self.assertEqual(records[0]["extraction_method"], "video_component_audio")
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            video.audio_sources(source, settings, interrupt=lambda: (_ for _ in ()).throw(RuntimeError("cancel")))

    def test_real_video_audio_decode_is_bounded_and_preserves_trim(self):
        source = VideoFromFile(io.BytesIO(audiovisual_bytes()), start_time=0.5, duration=1)
        records = video.audio_sources(source, VideoSettings(include_audio=True).as_dict())
        self.assertEqual(len(records), 1)
        self.assertAlmostEqual(records[0]["start"], 0, places=3)
        self.assertAlmostEqual(records[0]["end"], 1, places=3)
        with wave.open(io.BytesIO(records[0]["data"])) as wav:
            self.assertEqual(wav.getnframes(), 48000)
        self.assertEqual(records[0]["extraction_method"], "video_audio_track")

    def test_shared_generation_boundary_and_model_socket(self):
        nodes = load_nodes()
        fields = {item.name: item for item in nodes["generate"].LLMGenerate.define_schema().inputs}
        self.assertTrue(fields["audio"].optional)
        model = nodes["config"].LLMModelConfig.execute(audio_config=resolve_audio_config().as_dict())[0]
        self.assertEqual(model["audio_config"]["channels"], "preserve")
        prepare = nodes["preparation"]
        self.assertEqual(prepare.prepare_audio_inputs(None, None, {}), [])
        with self.assertRaisesRegex(ValueError, "transport is unsupported"):
            prepare.prepare_audio_inputs(native(), None, {})


if __name__ == "__main__":
    unittest.main()
