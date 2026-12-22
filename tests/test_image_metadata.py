"""Real PNG fixtures and conservative graph/source metadata association."""
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from services import images, image_metadata
from services.image_config import DEFAULT_SETTINGS


class MetadataFixture:
    def __enter__(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.paths = SimpleNamespace(
            annotated_filepath=lambda name: (name, None),
            get_input_directory=lambda: str(self.root),
            get_user_directory=lambda: str(self.root / "user"))
        self.patch = patch.dict("sys.modules", {"folder_paths": self.paths})
        self.patch.start()
        return self

    def __exit__(self, *args):
        self.patch.stop()
        self.temporary.cleanup()

    def png(self, name, fields=None, compressed=False, international=False):
        info = PngInfo()
        for key, value in (fields or {}).items():
            method = info.add_itxt if international else info.add_text
            method(key, value, zip=compressed)
        Image.new("RGB", (4, 2)).save(self.root / name, pnginfo=info)
        return name

    def hidden(self, names):
        graph = {str(i): {"class_type": "LoadImage", "inputs": {"image": name}}
                 for i, name in enumerate(names)}
        previous = ["0", 0]
        for i in range(1, len(names)):
            node_id = "batch" + str(i)
            graph[node_id] = {"class_type": "ImageBatch",
                              "inputs": {"image1": previous, "image2": [str(i), 0]}}
            previous = [node_id, 0]
        graph["generate"] = {"class_type": "LLMGenerate", "inputs": {"image": previous}}
        return SimpleNamespace(prompt=graph, unique_id="generate", dynprompt=None,
                               session_owner="e" * 32,
                               extra_pnginfo={"workflow": {"id": "metadata-test-workflow"}})


class ImageMetadataTests(unittest.TestCase):
    def settings(self, **kwargs):
        value = DEFAULT_SETTINGS.as_dict()
        value.update(kwargs)
        return {"image_config": value}

    def test_real_png_text_variants_exact_seed_and_unicode(self):
        fields = {"prompt": '{"seed":18446744073709551615}',
                  "workflow": '{"nodes":[]}', "parameters": "steps: 30"}
        with MetadataFixture() as fixture:
            for compressed in (False, True):
                for international in (False, True):
                    values = dict(fields, parameters="猫") if international else fields
                    name = fixture.png("source.png", values, compressed, international)
                    records = image_metadata.image_metadata(fixture.hidden([name]), 1)
                    self.assertEqual(records, [{"status": "present", "fields": values}])

    def test_metadata_default_fails_closed_without_disk_access_and_can_be_disabled(self):
        source = np.zeros((1, 2, 4, 3), np.float32)
        with patch.object(image_metadata, "_read_png", side_effect=AssertionError("must not open")):
            parts, _ = images.encode_batch(source)
        self.assertEqual([part["type"] for part in parts], ["text", "image_url"])
        self.assertIn('"status":"unavailable"', parts[0]["text"])
        with patch.object(images, "image_metadata", side_effect=AssertionError("disabled")):
            parts, _ = images.encode_batch(source, self.settings(include_metadata=False))
        self.assertEqual([part["type"] for part in parts], ["image_url"])

    def test_batch_order_labels_toggle_resize_and_single_image(self):
        with MetadataFixture() as fixture:
            names = [fixture.png("a.png", {"prompt": '{"seed":11}'}),
                     fixture.png("b.png", {"prompt": '{"seed":22}'})]
            hidden = fixture.hidden(names)
            source = np.zeros((2, 2, 4, 3), np.float32)
            for labels in (False, True):
                parts, stats = images.encode_batch(source, self.settings(
                    image_labels=labels, max_megapixels=0.000002), hidden=hidden)
                texts = [part["text"] for part in parts if part["type"] == "text"]
                metadata = [text for text in texts if "metadata (" in text]
                self.assertIn('"seed":11', json.loads(metadata[0].split("\n", 1)[1])["fields"]["prompt"])
                self.assertIn('"seed":22', json.loads(metadata[1].split("\n", 1)[1])["fields"]["prompt"])
                self.assertTrue(metadata[0].startswith("Image 1 metadata"))
                self.assertTrue(metadata[1].startswith("Image 2 metadata"))
                self.assertEqual([text for text in texts if text.startswith("Image ") and "\n" not in text],
                                 ["Image 1", "Image 2"] if labels else [])
                self.assertEqual(stats[0]["transmitted"], [2, 1])
                self.assertNotIn("seed", str(stats))
            parts, _ = images.encode_batch(source[:1], self.settings(), hidden=fixture.hidden(names[:1]))
            self.assertEqual([part["type"] for part in parts], ["text", "image_url"])

    def test_absent_unavailable_unrelated_fields_and_dynamic_graph(self):
        with MetadataFixture() as fixture:
            name = fixture.png("none.png", {"private": "do not send"})
            hidden = fixture.hidden([name])
            self.assertEqual(image_metadata.image_metadata(hidden, 1), [{"status": "absent"}])
            hidden.dynprompt = SimpleNamespace(get_node=lambda key: hidden.prompt[key])
            self.assertEqual(image_metadata.image_metadata(hidden, 1), [{"status": "absent"}])
            hidden.prompt["0"]["class_type"] = "ImageScale"
            self.assertEqual(image_metadata.image_metadata(hidden, 1), [{"status": "unavailable"}])
            self.assertEqual(image_metadata.image_metadata(None, 1), [{"status": "unavailable"}])

    def test_unknown_sources_wrong_sockets_cycles_and_count_mismatch_never_guess(self):
        with MetadataFixture() as fixture:
            name = fixture.png("source.png", {"prompt": "private source"})
            for change in ("type", "socket", "cycle", "runtime_filename", "count"):
                hidden = fixture.hidden([name])
                count = 1
                if change == "type":
                    hidden.prompt["0"]["class_type"] = "VAEDecode"
                elif change == "socket":
                    hidden.prompt["generate"]["inputs"]["image"][1] = 1
                elif change == "cycle":
                    hidden.prompt["0"] = {"class_type": "ImageBatch",
                                         "inputs": {"image1": ["0", 0], "image2": ["0", 0]}}
                elif change == "runtime_filename":
                    hidden.prompt["0"]["inputs"]["image"] = ["filename", 0]
                else:
                    count = 2
                with self.subTest(change=change), patch.object(
                        image_metadata, "_read_png", side_effect=AssertionError("must not open")):
                    self.assertEqual(image_metadata.image_metadata(hidden, count),
                                     [{"status": "unavailable"}] * count)

    def test_traversal_absolute_paths_and_symlinks_cannot_open_outside_source_root(self):
        with MetadataFixture() as fixture:
            for name in ("../outside.png", str(fixture.root.parent / "absolute.png")):
                with self.subTest(name=name), patch.object(
                        image_metadata, "_read_png", side_effect=AssertionError("must not open")):
                    self.assertEqual(image_metadata.image_metadata(fixture.hidden([name]), 1),
                                     [{"status": "unavailable"}])
            with tempfile.TemporaryDirectory() as outside:
                try:
                    (fixture.root / "escape").symlink_to(outside, target_is_directory=True)
                except OSError:
                    return  # Windows may disallow unprivileged symlink creation.
                with patch.object(image_metadata, "_read_png", side_effect=AssertionError("must not open")):
                    self.assertEqual(image_metadata.image_metadata(
                        fixture.hidden(["escape/source.png"]), 1), [{"status": "unavailable"}])

    def test_missing_malformed_non_png_oversize_and_compression_bombs_are_unavailable(self):
        with MetadataFixture() as fixture:
            names = ["missing.png"]
            (fixture.root / "bad.png").write_bytes(b"not png")
            names.append("bad.png")
            fixture.png("large.png", {"prompt": "x" * (image_metadata.MAX_METADATA_BYTES + 1)})
            names.append("large.png")
            fixture.png("bomb.png", {"prompt": "x" * (image_metadata.MAX_METADATA_BYTES + 1)}, True)
            names.append("bomb.png")
            fixture.png("duplicate.png", {"prompt": "original"})
            data = (fixture.root / "duplicate.png").read_bytes()
            at = data.index(b"tEXt") - 4
            end = at + struct.unpack(">I", data[at:at + 4])[0] + 12
            (fixture.root / "duplicate.png").write_bytes(data[:end] + data[at:end] + data[end:])
            names.append("duplicate.png")
            (fixture.root / "truncated.png").write_bytes(data[:-15])
            names.append("truncated.png")
            for name in names:
                with self.subTest(name=name):
                    self.assertEqual(image_metadata.image_metadata(fixture.hidden([name]), 1),
                                     [{"status": "unavailable"}])

    def test_animated_png_not_attributed_and_bad_crc_not_accepted(self):
        with MetadataFixture() as fixture:
            name = fixture.png("source.png", {"prompt": "private"})
            data = (fixture.root / name).read_bytes()
            payload = struct.pack(">II", 2, 0)
            chunk = struct.pack(">I", 8) + b"acTL" + payload
            chunk += struct.pack(">I", zlib.crc32(b"acTL" + payload))
            (fixture.root / "animated.png").write_bytes(data[:33] + chunk + data[33:])
            self.assertEqual(image_metadata.image_metadata(fixture.hidden(["animated.png"]), 1),
                             [{"status": "unavailable"}])
            damaged = data.replace(b"private", b"changed")
            (fixture.root / name).write_bytes(damaged)
            self.assertEqual(image_metadata.image_metadata(fixture.hidden([name]), 1),
                             [{"status": "unavailable"}])

    def test_cancel_propagates_and_source_values_are_not_in_stats(self):
        with MetadataFixture() as fixture:
            name = fixture.png("source.png", {"prompt": '{"seed":42}'})
            class Interrupted(BaseException):
                pass
            def interrupt():
                raise Interrupted()
            with self.assertRaises(Interrupted):
                image_metadata.image_metadata(fixture.hidden([name]), 1, interrupt)


if __name__ == "__main__":
    unittest.main()
