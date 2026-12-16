"""Integration failure coverage for the public video-generation entry point.

The HTTP provider is an isolated local responder. Preparation failures must
remain actionable and must not create a provider request or persistent turn.
"""

import io
import os
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))

import torch
from comfy_api.latest._input_impl.video_types import VideoFromComponents, VideoFromFile
from comfy_api.latest._util import VideoComponents
from core import memory
from services import video
from services.video_config import DEFAULT_SETTINGS
from tests import test_video_generation


class VideoFinalFailureTests(unittest.IsolatedAsyncioTestCase):
    """Reuse the established local-HTTP LLMGenerate fixture without duplicating tests."""

    async def asyncSetUp(self):
        await test_video_generation.GenerateVideoTests.asyncSetUp(self)

    async def asyncTearDown(self):
        await test_video_generation.GenerateVideoTests.asyncTearDown(self)

    async def assert_preparation_failure(self, *args, message, **kwargs):
        with self.assertRaisesRegex((ValueError, RuntimeError), message):
            await self.nodes["generate"].LLMGenerate.execute(self.model, *args, **kwargs)
        self.assertEqual(self.requests, [], "preparation failure must not POST to provider")

    async def test_unsupported_source_invalid_config_and_corrupt_bytes_fail_before_post(self):
        node = self.nodes["generate"].LLMGenerate
        with self.subTest(case="unsupported source"):
            await self.assert_preparation_failure(video=object(), message="Unsupported")
        with self.subTest(case="invalid config"):
            invalid = dict(DEFAULT_SETTINGS.as_dict(), sampling="mystery")
            await self.assert_preparation_failure(video=VideoFromFile(io.BytesIO(b"not inspected")),
                                                  model_config={"video_config": invalid},
                                                  message="sampling")
        with self.subTest(case="corrupt media bytes"):
            await self.assert_preparation_failure(video=VideoFromFile(io.BytesIO(b"not a video")),
                                                  message="Invalid data")
        self.assertEqual(self.requests, [])

    async def test_unusable_inspected_duration_and_hdr_tensor_fail_before_post(self):
        with self.subTest(case="unusable duration metadata"):
            # Fault injection at metadata inspection; all downstream decode/encode
            # steps remain real and are not reached.
            with patch.object(video, "_inspect", return_value=[]):
                await self.assert_preparation_failure(video=VideoFromFile(io.BytesIO(b"synthetic")),
                                                      message="duration|video")
        with self.subTest(case="HDR tensor"):
            source = VideoFromComponents(
                VideoComponents(images=torch.zeros((2, 8, 12, 3)), frame_rate=Fraction(2)),
                color_space="HDR")
            await self.assert_preparation_failure(video=source, message="HDR.*color transform")
        self.assertEqual(self.requests, [])

    async def test_fixed_fps_frame_allowance_fails_without_provider_request(self):
        from tests.test_video_preparation import tensor_video, video_settings

        settings = {
            "video_config": video_settings(sampling="fixed_fps", context_overflow="error"),
        }
        with patch("providers.capabilities.model_image_limit", return_value=2):
            await self.assert_preparation_failure(
                video=tensor_video(), image=torch.zeros((1, 8, 12, 3)),
                model_config=settings, message="allowance|restriction")
        self.assertEqual(self.requests, [])

    async def test_preparation_failure_does_not_create_persistent_session_turn(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(memory, "session_directory", return_value=Path(directory)):
            identifier = memory.new_session()
            path = memory._session_path("generate", identifier)
            before = path.read_bytes() if path.exists() else None
            await self.assert_preparation_failure(video=object(), memory=True, sessions=identifier,
                                                  message="Unsupported")
            self.assertEqual(path.read_bytes() if path.exists() else None, before)


if __name__ == "__main__":
    unittest.main()
