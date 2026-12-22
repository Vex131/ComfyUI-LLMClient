import base64
import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from services import images
from services.image_config import DEFAULT_SETTINGS
from core import context, stats, memory


class ImageTests(unittest.TestCase):
    def batch(self, count=3, height=8, width=16, channels=3):
        return np.stack([np.full((height, width, channels), i / max(1, count - 1), np.float32)
                         for i in range(count)])

    def pictures(self, parts):
        return [Image.open(io.BytesIO(base64.b64decode(p["image_url"]["url"].split(",")[1])))
                for p in parts if p["type"] == "image_url"]

    def without_metadata(self):
        return {"image_config": dict(DEFAULT_SETTINGS.as_dict(), include_metadata=False)}

    def test_order_labels_prompt_and_determinism(self):
        batch = self.batch()
        before = batch.copy()
        content, meta = images.user_content("compare", batch, {}, "auto", [], "unknown")
        text = [p["text"] for p in content if p["type"] == "text"]
        self.assertEqual([item for item in text if " metadata (" not in item],
                         ["compare", "Image 1", "Image 2", "Image 3"])
        self.assertEqual(len([item for item in text if " metadata (" in item]), 3)
        self.assertEqual([p.getpixel((0, 0))[0] for p in self.pictures(content)], [0, 127, 255])
        self.assertEqual(images.encode_batch(batch), (content[1:], meta))
        np.testing.assert_array_equal(batch, before)
        self.assertEqual(meta[0]["original"], [16, 8])

    def test_single_image_legacy_shape_and_labels_off(self):
        content, _ = images.user_content("describe", self.batch(1), {}, "enabled", [], "m")
        self.assertEqual([p["type"] for p in content], ["text", "text", "image_url"])
        self.assertEqual(content[0]["text"], "describe")
        self.assertIn("Image 1 metadata", content[1]["text"])
        self.assertFalse(any(p.get("text") == "Image 1" for p in content))
        parts, _ = images.encode_batch(self.batch(), {"image_config": {"max_megapixels": 0, "image_labels": False}})
        self.assertEqual(len(parts), 6)
        self.assertFalse(any(p.get("text", "").startswith("Image ") and " metadata (" not in p["text"]
                             for p in parts))
        # The retired Generate-level setting must not override the default.
        default, _ = images.encode_batch(self.batch(), {"image_labels": False})
        self.assertEqual(len([p for p in default if p.get("text", "").startswith("Image ") and
                              " metadata (" not in p["text"]]), 3)
        self.assertEqual(len(default), 9)

    def test_original_dimensions_and_channels(self):
        for channels in (1, 3, 4):
            with self.subTest(channels=channels):
                parts, meta = images.encode_batch(self.batch(1, 40, 80, channels))
                self.assertEqual(self.pictures(parts)[0].size, (80, 40))
                self.assertEqual(meta[0]["transmitted"], [80, 40])

    def test_malformed_shapes_dtype_values(self):
        for batch in ([], np.zeros((0, 2, 2, 3)), np.zeros((1, 0, 2, 3)),
                      np.zeros((1, 2, 2, 2)), np.zeros((1, 2, 2, 3), np.uint8),
                      np.full((1, 2, 2, 3), np.nan), np.full((1, 2, 2, 3), np.inf),
                      np.full((1, 2, 2, 3), -0.1), np.full((1, 2, 2, 3), 1.1)):
            with self.subTest(shape=getattr(batch, "shape", None)):
                with self.assertRaises(ValueError):
                    images.encode_batch(batch)

    def test_count_payload_and_configuration_limits(self):
        self.assertEqual(len(images.encode_batch(self.batch(300))[1]), 300)
        with self.assertRaises(ValueError):
            images.encode_batch(self.batch(), {"image_config": {"max_megapixels": 0, "image_labels": "yes"}})
        with patch("services.media_resources.available_memory", return_value=1):
            with self.assertRaisesRegex(ValueError, "resource exhaustion"):
                images.encode_batch(self.batch())

    def test_large_images_have_no_fixed_pixel_ceiling(self):
        # 40 MP each, 80 MP aggregate; both former limits would reject this.
        batch = np.broadcast_to(np.float32(0.5), (2, 5000, 8000, 1))
        parts, meta = images.encode_batch(batch)
        self.assertEqual([m["transmitted"] for m in meta], [[8000, 5000], [8000, 5000]])
        self.assertEqual(len(parts), 6)

    def test_capability_known_unknown_and_overrides(self):
        batch = self.batch()
        for override in ("disable", "no"):
            with self.assertRaisesRegex(ValueError, "override"):
                images.user_content("", batch, {}, override, [], "m")
        with self.assertRaisesRegex(ValueError, "does not support"):
            images.user_content("", batch, {}, "auto", [{"id": "m", "vision": False}], "m")
        with self.assertRaisesRegex(ValueError, "permits 1.*received 3"):
            images.user_content("", batch, {}, "enabled", [{"id": "m", "max_images": 1}], "m")
        self.assertEqual(len(images.user_content("", batch, {}, "auto", [], "unknown")[1]), 3)

    def test_estimator_accumulates_transmitted_dimensions_not_base64(self):
        small, _ = images.encode_batch(self.batch(1, 20, 40), self.without_metadata())
        large, _ = images.encode_batch(self.batch(1, 1024, 1024), self.without_metadata())
        resized, _ = images.encode_batch(self.batch(1, 20, 40), self.without_metadata())
        self.assertEqual(context.estimate_tokens(small), context.estimate_tokens(resized))
        self.assertGreater(context.estimate_tokens(large), context.estimate_tokens(resized))
        self.assertGreaterEqual(context.estimate_tokens(small * 3), 3 * context.image_tokens(small[0]["image_url"]))

    def test_cancellation_and_cross_execution_isolation(self):
        class Interrupted(BaseException):
            pass
        calls = []
        def interrupt():
            calls.append(1)
            if len(calls) == 2:
                raise Interrupted()
        with self.assertRaises(Interrupted):
            images.encode_batch(self.batch(), interrupt=interrupt)
        self.assertEqual(len(images.encode_batch(self.batch(1))[1]), 1)

    def test_tensor_cpu_and_gpu_when_available(self):
        import torch
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                tensor = torch.ones((2, 4, 8, 3), dtype=dtype, device=device, requires_grad=True)
                before = tensor.detach().clone()
                self.assertEqual(len(images.encode_batch(tensor)[1]), 2)
                self.assertTrue(torch.equal(tensor, before))
        with self.assertRaises(ValueError):
            images.encode_batch(torch.ones((1, 2, 2, 3), dtype=torch.int32))

    def test_stats_no_contents(self):
        run = stats.RunStats()
        _, run.images = images.encode_batch(self.batch())
        result = run.render()
        self.assertIn("Images:        3", result)
        self.assertIn("Resolution:    16x8 (3)", result)
        self.assertNotIn("base64", result)


if __name__ == "__main__":
    unittest.main()
