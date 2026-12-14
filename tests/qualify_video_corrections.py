"""Focused Phase 1 correction qualification; installed host, no running server."""

import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
import zipfile
from dataclasses import asdict
from fractions import Fraction
from types import ModuleType
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
sys.path.insert(0, str(ROOT))
EVIDENCE = ROOT / "docs/development/video-support/evidence/phase-01"
CORRECTIONS = EVIDENCE / "corrections"
SCREENSHOTS = ("browser-config-sharing.png", "browser-default-widgets.png", "browser-library.png")


def preserve_history():
    historical = CORRECTIONS / "historical"
    historical.mkdir(exist_ok=True)
    for name in ("integrity.json", "regressions.json", "regression-python.txt", "regression-frontend.txt"):
        destination = historical / name
        if not destination.exists():
            destination.write_bytes((EVIDENCE / name).read_bytes())
    print("Historical regression/integrity evidence preserved without overwriting existing snapshots.")


def screenshots():
    from PIL import Image
    manifest = json.loads((EVIDENCE / "integrity.json").read_text())
    results = {}
    for name in SCREENSHOTS:
        path = EVIDENCE / name
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        assert digest == manifest["files"][name]["sha256"], name
        with Image.open(path) as image:
            assert image.format == "PNG"
            image.verify()
        ignored = subprocess.run(["git", "check-ignore", "--", str(path)], cwd=ROOT,
                                 capture_output=True, text=True)
        assert ignored.returncode == 1, ignored.stdout + ignored.stderr
        results[name] = {"bytes": len(data), "sha256": digest, "readable_png": True,
                         "matches_original_manifest": True, "git_ignored": False}
    (CORRECTIONS / "screenshots.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


def inspect_original_archive():
    path = ROOT / "ComfyUI-LLMClient.zip"
    with zipfile.ZipFile(path) as archive_file:
        names = archive_file.namelist()
        found = {name: [entry for entry in names if entry.endswith("/" + name) or entry == name]
                 for name in SCREENSHOTS}
    exporter = ROOT / "generate-repo-zip.bat"
    script = exporter.read_text()
    report = {"archive": path.name, "bytes": path.stat().st_size,
              "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "screenshots_found": found,
              "exporter": exporter.name,
              "exporter_sha256": hashlib.sha256(exporter.read_bytes()).hexdigest(),
              "explicit_general_png_exclusion": "$rel -like '*.png'" in script,
              "conclusion": "Local exporter explicitly excludes PNG files; originals exist and match the original manifest. Narrow correction export is documented instead of broad removal of image exclusions."}
    (CORRECTIONS / "original-archive-investigation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def preserve_baseline_source():
    """Recover authenticated pre-correction code from the actual review ZIP."""
    destination = CORRECTIONS / "baseline-source"
    destination.mkdir(exist_ok=True)
    gate = json.loads((CORRECTIONS / "historical/regressions.json").read_text())
    recorded = {}
    with zipfile.ZipFile(ROOT / "ComfyUI-LLMClient.zip") as original:
        for name in ("video.py", "video_sampling.py", "video_config.py"):
            relative = "services/" + name
            data = original.read(relative)
            digest = hashlib.sha256(data).hexdigest()
            assert digest == gate["source_sha256"][relative], relative
            path = destination / name
            if path.exists():
                assert path.read_bytes() == data, name
            else:
                path.write_bytes(data)
            recorded[relative] = digest
    (CORRECTIONS / "baseline-source.json").write_text(json.dumps({
        "origin": "Actual original review ZIP; byte hashes match historical final regression gate",
        "source_sha256": recorded,
    }, indent=2))
    print("Authenticated original video/config/sampling source recovered from review archive.")


def archive():
    # Deliberately mirror the existing export's PNG exclusion, except for the
    # three permanent installed-host artifacts. No ignored/private files added.
    files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT
    ).decode().split("\0")
    allowed = {f"docs/development/video-support/evidence/phase-01/{name}" for name in SCREENSHOTS}
    destination = Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode/phase-01-corrections-review.zip"
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for name in sorted(set(files) - {""}):
            path = ROOT / name
            if (not path.is_file() or name in ("generate-repo-zip.bat", "ComfyUI-LLMClient.zip")
                    or (path.suffix.lower() == ".png" and name not in allowed)):
                continue
            output.write(path, name)
    with zipfile.ZipFile(destination) as output:
        assert output.testzip() is None
        for name in allowed:
            assert output.read(name) == (ROOT / name).read_bytes(), name
        manifest = json.loads(output.read("docs/development/video-support/evidence/phase-01/integrity.json"))
        for name, record in manifest["files"].items():
            data = output.read("docs/development/video-support/evidence/phase-01/" + name)
            assert hashlib.sha256(data).hexdigest() == record["sha256"], name
        gate = json.loads(output.read("docs/development/video-support/evidence/phase-01/regressions.json"))
        for name, digest in gate["source_sha256"].items():
            assert hashlib.sha256(output.read(name)).hexdigest() == digest, name
        report = {"archive": str(destination),
                  "all_manifest_entries_match": True,
                  "all_final_regression_source_hashes_match": True,
                  "required_screenshots": sorted(allowed),
                  "missing_screenshots": 0,
                  "policy": "Git-listed working-tree source including untracked nonignored files; original PNG exclusion with exact three permanent evidence exceptions"}
        (CORRECTIONS / "archive-verification.json").write_text(json.dumps(report, indent=2))
        print(f"Archive verified: {destination}; {len(output.namelist())} members; all manifest evidence matches.")


def load_baseline():
    recorded = json.loads((CORRECTIONS / "baseline-source.json").read_text())["source_sha256"]
    for name, digest in recorded.items():
        data = (CORRECTIONS / "baseline-source" / Path(name).name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, name
    package = ModuleType("phase1_correction_baseline")
    package.__path__ = [str(CORRECTIONS / "baseline-source")]
    sys.modules[package.__name__] = package
    return importlib.import_module(package.__name__ + ".video")


def reproduction():
    from tests import test_video_preparation as tests
    baseline = load_baseline()
    results = {}
    for name, implementation in (("before", baseline), ("after", tests.video)):
        stream = io.StringIO()
        suite = unittest.TestSuite([tests.VideoPreparationTests("test_actual_decoder_chunk_boundary_lifetime")])
        with patch.object(tests, "video", implementation):
            result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        log = stream.getvalue()
        (CORRECTIONS / f"actual-decoder-{name}.txt").write_text(log)
        results[name] = {"tests": result.testsRun, "failures": len(result.failures),
                         "errors": len(result.errors), "successful": result.wasSuccessful()}
        if name == "before":
            assert len(result.failures) == 1 and not result.errors, log
            assert "('B0', 3)" in log, log
        else:
            assert result.wasSuccessful(), log
    (CORRECTIONS / "reproduction.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


def determinism():
    from comfy_api.latest._input_impl.video_types import VideoFromFile, VideoFromList
    from services.video import prepare_video
    from services.video_config import VideoSettings
    from tests.qualify_video_determinism import snapshot
    from tests.test_video_preparation import tensor_video
    from tests.video_fixtures import video_bytes
    baseline_prepare = load_baseline().prepare_video
    file = VideoFromFile(io.BytesIO(video_bytes(pattern=True)))
    cases = {
        "file": file,
        "vfr_nonzero_origin": VideoFromFile(io.BytesIO(video_bytes(pts=(4, 5, 8, 10), pattern=True))),
        "trim_crop": VideoFromFile(io.BytesIO(video_bytes(pattern=True)),
                                  start_time=.5, duration=1, crop=(2, 2, 16, 12)),
        "tensor": tensor_video(count=12),
        "composed": VideoFromList([file, VideoFromFile(io.BytesIO(video_bytes(rate=1)))]),
    }
    baseline = json.loads((EVIDENCE / "video-determinism.json").read_text())["results"]
    results = {}
    for name, source in cases.items():
        first = json.loads(json.dumps(snapshot(prepare_video(source, VideoSettings(), available_frames=3))))
        second = json.loads(json.dumps(snapshot(prepare_video(source, VideoSettings(), available_frames=3))))
        original = json.loads(json.dumps(snapshot(baseline_prepare(source, available_frames=3))))
        expected = {k: v for k, v in baseline[name].items() if k not in ("repetitions", "matching")}
        assert first == second == original == expected, name
        results[name] = {"matches_pre_correction_baseline": True, "repetitions_match": True, **first}
    trimmed = VideoFromFile(io.BytesIO(video_bytes(pts=tuple(range(16)), codec="mpeg4")),
                            start_time=1.25, duration=1.5)
    extra = {
        "fixed_fps_file": (file, VideoSettings(sampling="fixed_fps", sample_fps=2), 8),
        "fixed_fps_rational_tensor": (tensor_video(count=24, rate=24),
                                      VideoSettings(sampling="fixed_fps", sample_fps=10), 32),
        "fixed_fps_vfr": (cases["vfr_nonzero_origin"],
                          VideoSettings(sampling="fixed_fps", sample_fps=1), 32),
        "trimmed_composed_preroll": (VideoFromList([trimmed, trimmed]),
                                    VideoSettings(), 3),
        "uniform_source_rate_limit": (tensor_video(count=8, rate=4),
                                      VideoSettings(sample_fps=30), 32),
        "rational_source_rate": (tensor_video(count=24, rate=Fraction(24000, 1001)),
                                 VideoSettings(sampling="fixed_fps", sample_fps=10), 32),
    }
    # Reuse the established rotation/audio fixture command, not private media.
    with tempfile.TemporaryDirectory() as temporary:
        source_path = Path(temporary) / "source.mkv"
        audio_path = Path(temporary) / "audio.wav"
        rotated_path = Path(temporary) / "rotated.mp4"
        source_path.write_bytes(video_bytes(pattern=True))
        with wave.open(str(audio_path), "wb") as audio:
            audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            audio.writeframes(b"\0\0" * 16000)
        subprocess.run([shutil.which("ffmpeg"), "-v", "error", "-display_rotation", "90",
                        "-noautorotate", "-i", str(source_path), "-i", str(audio_path),
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "mpeg4", "-q:v", "1",
                        "-c:a", "aac", "-y", str(rotated_path)], check=True, capture_output=True)
        extra["rotation_crop_audio"] = (
            VideoFromFile(io.BytesIO(rotated_path.read_bytes()), start_time=.5,
                          duration=1, crop=(2, 2, 16, 20)), VideoSettings(), 3)
    for name, (source, settings, allowance) in extra.items():
        config = asdict(settings)
        original = snapshot(baseline_prepare(source, config, available_frames=allowance))
        first = snapshot(prepare_video(source, config, available_frames=allowance))
        second = snapshot(prepare_video(source, config, available_frames=allowance))
        assert first == second == original, name
        results[name] = {"matches_pre_correction_baseline": True, "repetitions_match": True, **first}
    (CORRECTIONS / "determinism.json").write_text(json.dumps(results, indent=2))
    print(f"Determinism: {len(results)} cases match historical content/metadata and fresh repeat.")


def resources():
    cases = ("file-short-720p", "file-90s-720p", "file-300s-720p",
             "file-preroll-720p", "file-composed-preroll-720p", "file-4k")
    results = []
    for case in cases:
        completed = subprocess.run([sys.executable, __file__, "resource-child", case],
                                   check=True, capture_output=True, text=True, cwd=ROOT)
        results.append(json.loads(completed.stdout))
    report = {"method": "Fresh installed-host processes; existing psutil RSS sampling every 2ms",
              "limitations": "Sampled RSS is not a certified memory cap. Native codec/reformat/encoder allocations are outside raw candidate accounting. No running-host backend-load claim or inference.",
              "results": results}
    (CORRECTIONS / "resources.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    CORRECTIONS.mkdir(exist_ok=True)
    if sys.argv[1] == "resource-child":
        from tests.qualify_video_preparation import child
        print(json.dumps(child(sys.argv[2])))
    else:
        {"screenshots": screenshots, "archive": archive, "determinism": determinism,
         "resources": resources, "preserve-history": preserve_history,
         "inspect-original-archive": inspect_original_archive,
         "preserve-baseline-source": preserve_baseline_source,
         "reproduction": reproduction}[sys.argv[1]]()
