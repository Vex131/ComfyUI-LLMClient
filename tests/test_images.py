import base64
import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from services import images
from core import context, stats, memory


class ImageTests(unittest.TestCase):
    def batch(self, count=3, height=8, width=16, channels=3):
        return np.stack([np.full((height, width, channels), i / max(1, count - 1), np.float32)
                         for i in range(count)])

    def pictures(self, parts):
        return [Image.open(io.BytesIO(base64.b64decode(p["image_url"]["url"].split(",")[1])))
                for p in parts if p["type"] == "image_url"]

    def test_order_labels_prompt_and_determinism(self):
        batch = self.batch()
        before = batch.copy()
        content, meta = images.user_content("compare", batch, {}, "auto", [], "unknown")
        self.assertEqual([p["text"] for p in content if p["type"] == "text"],
                         ["compare", "Image 1", "Image 2", "Image 3"])
        self.assertEqual([p.getpixel((0, 0))[0] for p in self.pictures(content)], [0, 127, 255])
        self.assertEqual(images.encode_batch(batch), (content[1:], meta))
        np.testing.assert_array_equal(batch, before)
        self.assertEqual(meta[0]["original"], [16, 8])

    def test_single_image_legacy_shape_and_labels_off(self):
        content, _ = images.user_content("describe", self.batch(1), {}, "enabled", [], "m")
        self.assertEqual([p["type"] for p in content], ["text", "image_url"])
        parts, _ = images.encode_batch(self.batch(), {"image_labels": False})
        self.assertEqual(len(parts), 3)

    def test_resize_aspect_no_upscale_and_channels(self):
        for channels in (1, 3, 4):
            with self.subTest(channels=channels):
                parts, meta = images.encode_batch(self.batch(1, 40, 80, channels), {"image_max_size": 20})
                self.assertEqual(self.pictures(parts)[0].size, (20, 10))
                self.assertEqual(meta[0]["transmitted"], [20, 10])
        parts, _ = images.encode_batch(self.batch(1), {"image_max_size": 1024})
        self.assertEqual(self.pictures(parts)[0].size, (16, 8))

    def test_malformed_shapes_dtype_values(self):
        for batch in ([], np.zeros((0, 2, 2, 3)), np.zeros((1, 0, 2, 3)),
                      np.zeros((1, 2, 2, 2)), np.zeros((1, 2, 2, 3), np.uint8),
                      np.full((1, 2, 2, 3), np.nan), np.full((1, 2, 2, 3), np.inf),
                      np.full((1, 2, 2, 3), -0.1), np.full((1, 2, 2, 3), 1.1)):
            with self.subTest(shape=getattr(batch, "shape", None)):
                with self.assertRaises(ValueError):
                    images.encode_batch(batch)

    def test_count_payload_and_configuration_limits(self):
        with self.assertRaisesRegex(ValueError, "3 images.*2"):
            images.encode_batch(self.batch(), {"max_images": 2})
        for key, value in (("max_images", 33), ("max_images", True),
                           ("image_max_size", -1), ("image_labels", "yes")):
            with self.assertRaises(ValueError):
                images.encode_batch(self.batch(), {key: value})
        for name in ("MAX_REQUEST_BYTES",):
            with patch.object(images, name, 1), self.assertRaisesRegex(ValueError, "payload"):
                images.encode_batch(self.batch())

    def test_large_images_have_no_fixed_pixel_ceiling(self):
        # 40 MP each, 80 MP aggregate; both former limits would reject this.
        batch = np.broadcast_to(np.float32(0.5), (2, 5000, 8000, 1))
        parts, meta = images.encode_batch(batch)
        self.assertEqual([m["transmitted"] for m in meta], [[8000, 5000], [8000, 5000]])
        self.assertEqual(len(parts), 4)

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
        small, _ = images.encode_batch(self.batch(1, 20, 40))
        large, _ = images.encode_batch(self.batch(1, 1024, 1024))
        resized, _ = images.encode_batch(self.batch(1, 1024, 1024), {"image_max_size": 40})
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
