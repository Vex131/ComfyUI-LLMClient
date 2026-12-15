"""Selection regression for the permanent-evidence exporter (no private media)."""

import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from tests.export_video_review import EVIDENCE, PHASE1_PNG, export, manifests, selected


class VideoReviewExportTests(unittest.TestCase):
    def test_root_detached_review_receipts_are_not_source_inputs(self):
        for number in range(2, 6):
            name = f"phase-{number:02d}-review.verification.json"
            self.assertFalse(selected(name, set()))
            self.assertTrue(selected("docs/archive/" + name, set()))
        self.assertTrue(selected("resources/review.verification.json", set()))
        self.assertTrue(selected("phase-05-runtime.json", set()))

    def investigation_fixture(self, root):
        names = self.fixture(root)
        for phase in ("phase-03", "phase-04"):
            prefix = f"{EVIDENCE}/{phase}"
            (root / prefix).mkdir(parents=True)
            manifest = {"files": {}, "source_sha256": {}, "required_screenshots": []}
            if phase == "phase-03":
                name = prefix + "/browser-session-chain.png"
                original = root / next(iter(PHASE1_PNG))
                (root / name).write_bytes(original.read_bytes())
                names.add(name)
                manifest["files"] = {"browser-session-chain.png": {
                    "sha256": hashlib.sha256(original.read_bytes()).hexdigest()}}
                manifest["required_screenshots"] = ["browser-session-chain.png"]
            else:
                manifest.update(scope="investigation-only", status="blocked-at-investigation")
                manifest["source_sha256"] = {
                    "source.py": hashlib.sha256((root / "source.py").read_bytes()).hexdigest()}
                manifest["source_inventory_sha256"] = dict(manifest["source_sha256"])
            name = prefix + "/integrity.json"
            (root / name).write_text(json.dumps(manifest), encoding="utf-8")
            names.add(name)
        return names

    def test_phase4_investigation_receipt_does_not_claim_native_acceptance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            names = self.investigation_fixture(root)
            with patch("tests.export_video_review.subprocess.check_output",
                       return_value=("\0".join(names) + "\0").encode()):
                result = export(root, root / "review.zip", "phase-04")
            self.assertEqual(result["scope"], "investigation-only")
            self.assertEqual(result["qualification_status"], "blocked-at-investigation")
            self.assertEqual(len(result["screenshots"]), 5)

    def test_missing_screenshots_still_fail_for_phase4_acceptance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.investigation_fixture(root)
            path = root / EVIDENCE / "phase-04/integrity.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["status"] = "accepted"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "screenshots have not been qualified"):
                manifests(root, "phase-04")

    def test_new_source_after_phase4_gate_rejects_export_atomically(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            names = self.investigation_fixture(root)
            (root / "new_source.py").write_text("changed = True\n", encoding="utf-8")
            names.add("new_source.py")
            destination = root / "review.zip"
            destination.write_bytes(b"previous archive")
            with patch("tests.export_video_review.subprocess.check_output",
                       return_value=("\0".join(names) + "\0").encode()):
                with self.assertRaisesRegex(ValueError, "Source inventory"):
                    export(root, destination, "phase-04")
            self.assertEqual(destination.read_bytes(), b"previous archive")

    def test_runtime_json_changed_after_phase4_gate_rejects_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            names = self.investigation_fixture(root)
            name = "resources/workflow_profiles/manifest.json"
            resource = root / name
            resource.parent.mkdir(parents=True)
            resource.write_text('{"profiles": []}\n', encoding="utf-8")
            names.add(name)
            path = root / EVIDENCE / "phase-04/integrity.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            digest = hashlib.sha256(resource.read_bytes()).hexdigest()
            manifest["source_inventory_sha256"][name] = digest
            manifest["source_sha256"][name] = digest
            path.write_text(json.dumps(manifest), encoding="utf-8")
            resource.write_text('{"profiles": ["changed"]}\n', encoding="utf-8")
            with patch("tests.export_video_review.subprocess.check_output",
                       return_value=("\0".join(names) + "\0").encode()):
                with self.assertRaisesRegex(ValueError, "Source inventory"):
                    export(root, root / "review.zip", "phase-04")

    def test_exact_screenshot_enrollment_not_directory_wide(self):
        phase2 = "docs/development/video-support/evidence/phase-02/browser-video-input.png"
        allowed = PHASE1_PNG | {phase2}
        for name in allowed:
            self.assertTrue(selected(name, allowed), name)
        for name in (
            "user.png", "user.mp4", "user.JPG", "private.mkv", "private.zip",
            "private.m4a", "private.opus", "private.flv", "private.svg", "private.unknown-media",
            "docs/development/video-support/evidence/phase-02/unrelated.png",
            "docs/development/video-support/evidence/phase-01/private.png",
            ".env", ".env.local", "providers.json", "credentials.json", "secret.key",
            "../outside.py", "C:/private.py",
        ):
            self.assertFalse(selected(name, allowed), name)
        self.assertTrue(selected("core/generation/preparation.py", allowed))
        self.assertTrue(selected("docs/development/video-support/evidence/phase-02/requests.json", allowed))

    def fixture(self, root):
        png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aX1sAAAAASUVORK5CYII=")
        names = set(PHASE1_PNG)
        phase2 = f"{EVIDENCE}/phase-02/browser-video-input.png"
        names.add(phase2)
        names.update({"source.py", "private.mp4", "private.m4a", "private.opus",
                      "private.flv", "private.unknown-media", "unrelated.png"})
        for name in names:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(png if name.endswith(".png") else b"synthetic test data")
        for phase in ("phase-01", "phase-02"):
            prefix = f"{EVIDENCE}/{phase}"
            files = {name[len(prefix) + 1:]: {
                "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest()
            } for name in names if name.startswith(prefix + "/")}
            manifest = {"files": files}
            if phase == "phase-02":
                manifest.update(required_screenshots=["browser-video-input.png"],
                                source_sha256={"source.py": hashlib.sha256((root / "source.py").read_bytes()).hexdigest()})
            manifest_name = prefix + "/integrity.json"
            (root / manifest_name).write_text(json.dumps(manifest), encoding="utf-8")
            names.add(manifest_name)
        return names

    def test_actual_archive_checks_all_enrolled_hashes_and_excludes_unrelated_media(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            names = self.fixture(root)
            with patch("tests.export_video_review.subprocess.check_output",
                       return_value=("\0".join(names) + "\0").encode()):
                result = export(root, root / "review.zip")
            self.assertTrue(result["all_required_hashes_match"])
            with zipfile.ZipFile(root / "review.zip") as archive:
                self.assertEqual(set(result["screenshots"]), {name for name in archive.namelist() if name.endswith(".png")})
                self.assertNotIn("private.mp4", archive.namelist())
                self.assertTrue(all(name not in archive.namelist() for name in
                                    ("private.m4a", "private.opus", "private.flv", "private.unknown-media")))
                self.assertNotIn("unrelated.png", archive.namelist())
                self.assertEqual(archive.read("source.py"), b"synthetic test data")

    def test_failed_integrity_preserves_existing_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            names = self.fixture(root)
            destination = root / "review.zip"
            destination.write_bytes(b"previous archive")
            (root / "source.py").write_bytes(b"changed after regression gate")
            with patch("tests.export_video_review.subprocess.check_output",
                       return_value=("\0".join(names) + "\0").encode()):
                with self.assertRaisesRegex(ValueError, "differs from final manifest"):
                    export(root, destination)
            self.assertEqual(destination.read_bytes(), b"previous archive")

    def test_git_ignored_or_missing_required_evidence_cannot_silently_disappear(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            names = self.fixture(root)
            names.remove(next(iter(PHASE1_PNG)))
            with patch("tests.export_video_review.subprocess.check_output",
                       return_value=("\0".join(names) + "\0").encode()):
                with self.assertRaisesRegex(ValueError, "excluded or Git-ignored"):
                    export(root, root / "review.zip")

    def test_phase3_preserves_historical_evidence_but_validates_current_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            names = self.fixture(root)
            # An intentionally changed current source must not be compared with
            # the historical Phase 2 source digest.
            (root / "source.py").write_bytes(b"phase 3 current source")
            prefix = f"{EVIDENCE}/phase-03"
            screenshot = prefix + "/browser-session-chain.png"
            (root / prefix).mkdir(parents=True)
            original = root / next(iter(PHASE1_PNG))
            (root / screenshot).write_bytes(original.read_bytes())
            manifest = {"files": {"browser-session-chain.png": {
                "sha256": hashlib.sha256(original.read_bytes()).hexdigest()}},
                "required_screenshots": ["browser-session-chain.png"],
                "source_sha256": {"source.py": hashlib.sha256((root / "source.py").read_bytes()).hexdigest()}}
            name = prefix + "/integrity.json"
            (root / name).write_text(json.dumps(manifest), encoding="utf-8")
            names.update({screenshot, name})
            with patch("tests.export_video_review.subprocess.check_output",
                       return_value=("\0".join(names) + "\0").encode()):
                result = export(root, root / "review.zip", "phase-03")
            self.assertEqual(result["phase"], "phase-03")
            self.assertEqual(len(result["screenshots"]), 5)
            with zipfile.ZipFile(root / "review.zip") as archive:
                self.assertEqual(archive.read("source.py"), b"phase 3 current source")
                self.assertIn(f"{EVIDENCE}/phase-02/integrity.json", archive.namelist())


if __name__ == "__main__":
    unittest.main()
