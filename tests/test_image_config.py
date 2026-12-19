import base64
import io
import unittest

import numpy as np
from PIL import Image

from core import context
from services import images
from services.image_config import DEFAULT_SETTINGS, resolve_image_config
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
        self.assertEqual([item.name for item in schema.inputs], ["max_resolution", "image_labels"])
        self.assertEqual(schema.inputs[0].default, -1)
        self.assertEqual(node.execute()[0], {"max_resolution": -1, "image_labels": True})
        model_schema = nodes["config"].LLMModelConfig.define_schema()
        names = [item.name for item in model_schema.inputs]
        self.assertEqual(names.index("image_config") + 1, names.index("video_config"))
        config = node.execute(max_resolution=8)[0]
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
            for limit in (1, 7, 8, 13, 100, 10**1000, -1):
                with self.subTest(channels=channels, limit=limit):
                    config = settings(max_resolution=limit)
                    parts, meta = images.encode_batch(source, {"image_config": config})
                    item, picture = decode(parts)
                    expected = (20, 10) if limit == -1 or limit >= 20 else (limit, max(1, (limit + 1) // 2))
                    self.assertEqual(picture.size, expected)
                    self.assertEqual(context.image_dimensions(item), expected)
                    self.assertEqual(meta[0]["mime"], "image/png")
                    self.assertTrue(item["url"].startswith("data:image/png;base64,"))
                    self.assertNotIn("detail", item)
                    if channels == 4:
                        self.assertEqual(picture.mode, "RGBA")
            parts, _ = images.encode_batch(source, {"image_config": settings(max_resolution=100)})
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
        parts, metadata = images.encode_batch(source, {"image_config": settings(max_resolution=17)})
        self.assertEqual([p["type"] for p in parts], ["image_url"])
        self.assertEqual(decode(parts)[1].size, (5, 17))
        self.assertEqual(metadata[0]["original"], [7, 23])

    def test_validation(self):
        for kwargs in ({"max_resolution": 0}, {"max_resolution": -2}, {"max_resolution": True},
                       {"max_resolution": 1.5}, {"image_labels": "yes"},
                       {"encoding": "png"}, {"quality": 90}, {"webp_lossless": True},
                       {"background_color": "#ffffff"}, {"image_detail": "auto"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                resolve_image_config(settings(**kwargs))
        for value in ({}, [], {"max_resolution": -1}):
            with self.assertRaises(ValueError):
                resolve_image_config(value)


if __name__ == "__main__":
    unittest.main()
