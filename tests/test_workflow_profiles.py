import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from providers import workflow_profiles as profiles


class WorkflowProfilesTests(unittest.TestCase):
    def test_shipped_profiles_and_moss_sources(self):
        records = profiles.load_profiles()
        self.assertIn("moss-image", records)
        moss = records["moss-image"]
        self.assertTrue(all(url.startswith("https://") for p in records.values() for url in p["sources"]))
        guidance = " ".join(moss["guidance"])
        for term in ("visible text", "tag sequences", "negative", "Base"):
            self.assertIn(term, guidance)
        self.assertEqual(profiles.match_profile("MOSS-Image SFT")["id"], "moss-image")
        self.assertEqual(profiles.match_profile("MOSS-Image Base")["match"]["kind"], "exact")

    def test_matching_and_ambiguity(self):
        self.assertIsNone(profiles.match_profile("my moss image model"))
        self.assertIsNone(profiles.match_profile("unknown.safetensors", inferred=True))
        self.assertIsNone(profiles.match_profile("flux_1_and_qwen_image.safetensors", inferred=True))
        match = profiles.match_profile(r"models\MOSS-Image-SFT-fp8.safetensors", inferred=True)
        self.assertEqual(match["id"], "moss-image")
        self.assertEqual(match["match"], {"kind": "filename", "confidence": "inferred"})
        self.assertEqual(profiles.match_profile("flux2.safetensors", inferred=True)["id"], "flux-2")
        self.assertEqual(profiles.match_profile("ltx-video-2.safetensors", inferred=True)["id"], "ltx-2")
        self.assertIsNone(profiles.match_profile("FLUX"))
        self.assertIsNone(profiles.match_profile("anything/unknown.safetensors", inferred=True))
        self.assertIsNone(profiles.match_profile(None))

    def test_requested_profiles_and_version_boundaries(self):
        for name, expected in (
            ("SD1.5", "sd-1-5"), ("SDXL", "sdxl"), ("Pony V6", "pony-v6-xl"),
            ("Illustrious", "illustrious-xl-v0-1"), ("Wan2.2", "wan-2-2"),
            ("FLUX.2", "flux-2"), ("Z-Image Turbo", "z-image"),
            ("HunyuanVideo", "hunyuan-video"), ("LTX-2", "ltx-2"),
            ("MiniMax H3", "minimax-h3"),
        ):
            with self.subTest(name=name):
                self.assertEqual(profiles.match_profile(name)["id"], expected)
        self.assertEqual(profiles.match_profile("wan2.1_t2v.safetensors", inferred=True)["id"], "wan-2-1")
        self.assertEqual(profiles.match_profile("wan2.2_t2v.safetensors", inferred=True)["id"], "wan-2-2")
        self.assertIsNone(profiles.match_profile("pony-v7.safetensors", inferred=True))
        self.assertIsNone(profiles.match_profile("hunyuanvideo_1.5.safetensors", inferred=True))
        self.assertIsNone(profiles.match_profile("sdxl_illustrious_xl.safetensors", inferred=True))
        self.assertIn("Turbo", " ".join(profiles.match_profile("Z-Image")["guidance"]))

    def test_architecture_strings_match_families(self):
        # Training metadata names bases in formats no single alias covers.
        for value, expected in (
            ("stable-diffusion-xl-v1-base/lora", "sdxl"),
            ("sdxl_base_v1-0", "sdxl"),
            ("SDXL", "sdxl"),
            ("ponyDiffusionV6XL", "pony-v6-xl"),
            ("illustrious-XL-v2.0", "illustrious-xl-v0-1"),
            ("flux1-dev", "flux-1"),
            ("wan2.1_t2v", "wan-2-1"),
            ("ltx-video-2", "ltx-2"),
        ):
            with self.subTest(value=value):
                self.assertEqual(profiles.match_profile(value, architecture=True)["id"], expected)
        self.assertEqual(profiles.match_profile("SDXL", architecture=True)["match"],
                         {"kind": "architecture", "confidence": "inferred"})
        # Unknown, versionless and ambiguous strings stay unresolved.
        self.assertIsNone(profiles.match_profile("v1-5-pruned-emaonly", architecture=True))
        self.assertIsNone(profiles.match_profile("sdxl pony diffusion v6 xl hybrid", architecture=True))
        self.assertIsNone(profiles.match_profile(None, architecture=True))

    def test_copy_and_revision(self):
        revision = profiles.profiles_revision()
        records = profiles.load_profiles()
        records["moss-image"]["guidance"].append("pollution")
        matched = profiles.match_profile("MOSS-Image")
        matched["sources"].clear()
        self.assertNotIn("pollution", profiles.load_profiles()["moss-image"]["guidance"])
        self.assertTrue(profiles.match_profile("MOSS-Image")["sources"])
        self.assertEqual(revision, profiles.profiles_revision())

    def test_bad_manifest_and_invalid_records_are_ignored(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            with patch.object(profiles, "_MANIFEST", path):
                for data in (b"{", b"x" * (profiles._MAX_BYTES + 1), b"[]", b'{"schema_version": 2, "profiles": []}'):
                    path.write_bytes(data)
                    self.assertEqual(profiles.load_profiles(), {})
                    self.assertIsNone(profiles.match_profile("MOSS-Image"))
                valid = {
                    "id": "test", "name": "Test", "revision": "1",
                    "aliases": ["test"], "filename_markers": ["test"],
                    "guidance": ["Example"], "sources": ["https://example.org/card"]
                }
                invalid = dict(valid, id="bad", sources=["file:///secret"])
                path.write_text(json.dumps({"schema_version": 1, "profiles": [valid, invalid]}), encoding="utf-8")
                self.assertEqual(list(profiles.load_profiles()), ["test"])
                first = profiles.profiles_revision()
                valid["revision"] = "2"
                path.write_text(json.dumps({"schema_version": 1, "profiles": [valid]}), encoding="utf-8")
                self.assertNotEqual(first, profiles.profiles_revision())
                path.write_text(json.dumps({"schema_version": 1, "profiles": [valid, valid]}), encoding="utf-8")
                self.assertEqual(profiles.load_profiles(), {})


if __name__ == "__main__":
    unittest.main()
