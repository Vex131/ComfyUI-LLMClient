"""Phase 05 export and qualification integrity with isolated Git fixtures."""

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from tests import export_video_review as exporter
from tests import verify_video_final_evidence as verifier
from tests import test_video_review_export
from tests.video_review_sources import fingerprints


class FinalEvidenceTests(unittest.TestCase):
    def fixture(self, root):
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        test_video_review_export.VideoReviewExportTests().investigation_fixture(root)
        directory = root / exporter.EVIDENCE / "phase-05"
        directory.mkdir(parents=True)
        png = (root / next(iter(exporter.PHASE1_PNG))).read_bytes()
        for name in verifier.REQUIRED:
            (directory / name).write_bytes(png if name.endswith(".png") else b"{}")
        (directory / "acceptance.json").write_text('{"status":"partial"}', encoding="utf-8")
        for name in verifier.DOCUMENTS + ("examples/video/sample.json",):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}", encoding="utf-8")
        gate = {"python": {"returncode": 0}, "frontend": {"returncode": 0},
                "source_unchanged_during_checks": True, "source_sha256": fingerprints(root)}
        (directory / "regressions.json").write_text(json.dumps(gate), encoding="utf-8")
        with patch.object(verifier, "ROOT", root), patch.object(verifier, "EVIDENCE", directory):
            verifier.verify(refresh=True)
        return directory

    def test_final_export_historical_manifest_and_receipt_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            destination = root / "review.zip"
            result = exporter.export(root, destination, "phase-05")
            self.assertEqual(result["qualification_status"], "partial")
            self.assertEqual(result["archive_sha256"], hashlib.sha256(destination.read_bytes()).hexdigest())
            self.assertEqual(result["examples"], ["examples/video/sample.json"])
            with zipfile.ZipFile(destination) as archive:
                self.assertEqual(result["member_sha256"], {
                    name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()})
                self.assertEqual(set(result["screenshots"]), {n for n in archive.namelist() if n.endswith(".png")})
                self.assertIn(exporter.EVIDENCE + "/phase-04/integrity.json", archive.namelist())

    def test_missing_final_screenshot_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = self.fixture(root)
            path = directory / "integrity.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["required_screenshots"].remove("browser-final-workflow.png")
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "excluded or Git-ignored|required screenshots"):
                exporter.export(root, root / "review.zip", "phase-05")

    def test_source_addition_preserves_existing_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            destination = root / "review.zip"
            exporter.export(root, destination, "phase-05")
            previous = destination.read_bytes()
            (root / "added.py").write_text("changed = True\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Source inventory"):
                exporter.export(root, destination, "phase-05")
            self.assertEqual(destination.read_bytes(), previous)

    def test_write_failure_preserves_existing_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            destination = root / "review.zip"
            exporter.export(root, destination, "phase-05")
            previous = destination.read_bytes()
            with patch.object(zipfile.ZipFile, "write", side_effect=OSError("write failed")):
                with self.assertRaisesRegex(OSError, "write failed"):
                    exporter.export(root, destination, "phase-05")
            self.assertEqual(destination.read_bytes(), previous)

    def test_verifier_refuses_failed_gate_and_changed_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = self.fixture(root)
            gate_path = directory / "regressions.json"
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
            gate["python"]["returncode"] = 1
            gate_path.write_text(json.dumps(gate), encoding="utf-8")
            with patch.object(verifier, "ROOT", root), patch.object(verifier, "EVIDENCE", directory):
                with self.assertRaisesRegex(ValueError, "Regression gate"):
                    verifier.verify(refresh=True)
                gate["python"]["returncode"] = 0
                gate_path.write_text(json.dumps(gate), encoding="utf-8")
                (root / "added.py").write_text("pass", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Source inventory"):
                    verifier.verify()
