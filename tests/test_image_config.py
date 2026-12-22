import base64
import io
import unittest

import numpy as np
from PIL import Image

from core import context
from services import images
from services.image_config import DEFAULT_SETTINGS, resolve_image_config
from services.media_resize import fit_dimensions
from tests.test_timeouts import load_nodes


def settings(**kwargs):
    value = DEFAULT_SETTINGS.as_dict()
    value.update(kwargs)
    return value


def decode(parts):
    item = next(p["image_url"] for p in parts if p["type"] == "image_url")
    return item, Image.open(io.BytesIO(base64.b64decode(item["url"].split(",")[1])))


class ImageConfigTests(unittest.TestCase):
    def test_node_and_model_config(self):
        nodes = load_nodes()
        node = nodes["image_config"].LLMImageConfig
        schema = node.define_schema()
        self.assertEqual(schema.node_id, "LLMImageConfig")
        self.assertEqual([item.name for item in schema.inputs], ["max_megapixels", "image_labels", "include_metadata"])
        self.assertEqual(schema.inputs[0].default, 0.0)
        self.assertEqual(schema.inputs[2].default, True)
        self.assertEqual(node.execute()[0], {"max_megapixels": 0.0, "image_labels": True, "include_metadata": True})
        self.assertFalse(node.execute(include_metadata=False)[0]["include_metadata"])
        self.assertTrue(resolve_image_config({"max_megapixels": 0.0, "image_labels": True}).include_metadata)
        model_schema = nodes["config"].LLMModelConfig.define_schema()
        names = [item.name for item in model_schema.inputs]
        self.assertEqual(names.index("image_config") + 1, names.index("video_config"))
        config = node.execute(max_megapixels=0.5)[0]
        self.assertEqual(nodes["config"].LLMModelConfig.execute(image_config=config)[0]["image_config"], config)

    def test_default_preserves_png_and_alpha(self):
        source = np.zeros((1, 4, 8, 4), dtype=np.float32)
        source[..., 0] = 1
        source[..., 3] = .5
        old, _ = images.encode_batch(source)
        new, _ = images.encode_batch(source, {"image_config": settings()})
        self.assertEqual(old, new)
        _, picture = decode(new)
        self.assertEqual(picture.getpixel((0, 0)), (255, 0, 0, 127))

    def test_resize_and_dimensions(self):
        for channels in (1, 3, 4):
            source = np.ones((1, 10, 20, channels), dtype=np.float32)
            if channels == 4:
                source[..., 3] = .5
            for limit, expected in ((0.000001, (1, 1)), (0.000032, (8, 4)),
                                    (0.000098, (14, 7)), (0.5, (20, 10)),
                                    (1e300, (20, 10)), (0, (20, 10))):
                with self.subTest(channels=channels, limit=limit):
                    config = settings(max_megapixels=limit)
                    parts, meta = images.encode_batch(source, {"image_config": config})
                    item, picture = decode(parts)
                    self.assertEqual(picture.size, expected)
                    self.assertEqual(context.image_dimensions(item), expected)
                    self.assertEqual(meta[0]["mime"], "image/png")
                    self.assertTrue(item["url"].startswith("data:image/png;base64,"))
                    self.assertNotIn("detail", item)
                    if channels == 4:
                        self.assertEqual(picture.mode, "RGBA")
            parts, _ = images.encode_batch(source, {"image_config": settings(max_megapixels=1)})
            self.assertEqual(decode(parts)[1].size, (20, 10))

    def test_source_formats_become_lossless_png_tensors(self):
        pixels = np.arange(4 * 8 * 3, dtype=np.uint8).reshape(4, 8, 3)
        for source_format in ("PNG", "JPEG", "WEBP", "BMP"):
            with self.subTest(source_format=source_format):
                buffer = io.BytesIO()
                Image.fromarray(pixels).save(buffer, format=source_format)
                loaded = np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"))
                tensor = loaded.astype(np.float32)[None] / 255
                parts, _ = images.encode_batch(tensor)
                np.testing.assert_array_equal(np.asarray(decode(parts)[1]), loaded)

    def test_portrait_arbitrary_cap_and_singleton_labels(self):
        source = np.ones((1, 23, 7, 4), dtype=np.float32)
        parts, metadata = images.encode_batch(source, {"image_config": settings(max_megapixels=0.00009, include_metadata=False)})
        self.assertEqual([p["type"] for p in parts], ["image_url"])
        self.assertEqual(decode(parts)[1].size, (5, 17))
        self.assertEqual(metadata[0]["original"], [7, 23])

    def test_validation(self):
        for kwargs in ({"max_megapixels": -1}, {"max_megapixels": True},
                       {"max_megapixels": 1e-7}, {"max_megapixels": float("nan")},
                       {"max_megapixels": float("inf")}, {"max_megapixels": 10**1000},
                       {"max_megapixels": "0.5"}, {"max_megapixels": None},
                       {"max_resolution": 768}, {"image_labels": "yes"}, {"include_metadata": "yes"},
                       {"include_metadata": 1},
                       {"encoding": "png"}, {"quality": 90}, {"webp_lossless": True},
                       {"background_color": "#ffffff"}, {"image_detail": "auto"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                resolve_image_config(settings(**kwargs))
        for value in ({}, [], {"max_resolution": -1}):
            with self.assertRaises(ValueError):
                resolve_image_config(value)

    def test_megapixel_ceiling_landscape_portrait_and_extreme_aspects(self):
        for width, height, limit, expected in (
                (1440, 600, 0.5, (1095, 456)), (600, 1440, 0.5, (456, 1095)),
                (1440, 600, 1, (1440, 600)), (1440, 600, 0, (1440, 600)),
                (6, 5, 0.0000109, (3, 3)),
                (2000, 1, 0.000001, (1, 1)), (1, 2000, 0.000001, (1, 1)),
                (128, 64, 0.008192, (128, 64))):
            with self.subTest(width=width, height=height, limit=limit):
                source = np.zeros((1, height, width, 3), dtype=np.float32)
                parts, metadata = images.encode_batch(source, {"image_config": settings(max_megapixels=limit)})
                self.assertEqual(decode(parts)[1].size, expected)
                self.assertEqual(metadata[0]["transmitted"], list(expected))
                if limit:
                    self.assertLessEqual(expected[0] * expected[1], int(limit * 1_000_000))

    def test_shared_area_fit_invariants(self):
        for width in (1, 2, 31, 32, 600, 1440, 2000):
            for height in (1, 2, 31, 32, 600, 1440, 2000):
                previous = (1, 1)
                for limit in (0.000001, 0.000032, 0.05, 0.5, 1.0, 1e300):
                    with self.subTest(width=width, height=height, megapixels=limit):
                        result = fit_dimensions(width, height, limit)
                        self.assertTrue(1 <= result[0] <= width and 1 <= result[1] <= height)
                        self.assertLessEqual(result[0] * result[1] / 1_000_000, limit)
                        self.assertEqual(fit_dimensions(height, width, limit), result[::-1])
                        self.assertTrue(result[0] >= previous[0] and result[1] >= previous[1])
                        previous = result
                self.assertEqual(fit_dimensions(width, height, 0), (width, height))


if __name__ == "__main__":
    unittest.main()
