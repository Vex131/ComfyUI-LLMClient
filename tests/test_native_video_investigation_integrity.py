"""Source-set integrity regressions for the investigation-only evidence gate."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests import verify_native_video_investigation as verifier


class InvestigationIntegrityTests(unittest.TestCase):
    def fixture(self, directory):
        for name in verifier.REQUIRED:
            (directory / name).write_text("{}", encoding="utf-8")
        gate = {
            "python": {"returncode": 0}, "frontend": {"returncode": 0},
            "source_unchanged_during_checks": True, "source_sha256": {},
        }
        (directory / "regressions.json").write_text(json.dumps(gate), encoding="utf-8")

    def test_refresh_rejects_added_source_before_creating_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.fixture(directory)
            with patch.object(verifier, "EVIDENCE", directory), \
                    patch.object(verifier, "fingerprints", return_value={"new.py": "new hash"}):
                with self.assertRaisesRegex(ValueError, "Source inventory"):
                    verifier.verify(refresh=True)
            self.assertFalse((directory / "integrity.json").exists())

    def test_strict_verification_rejects_added_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.fixture(directory)
            manifest = {"scope": "investigation-only", "status": "blocked-at-investigation",
                        "source_inventory_sha256": {}, "source_sha256": {}, "files": {}}
            (directory / "integrity.json").write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(verifier, "EVIDENCE", directory), \
                    patch.object(verifier, "fingerprints", return_value={"new.py": "new hash"}):
                with self.assertRaisesRegex(ValueError, "Source inventory"):
                    verifier.verify()
