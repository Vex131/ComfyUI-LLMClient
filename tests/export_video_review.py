"""Narrow permanent-evidence export; never use the ordinary PNG-excluding ZIP.

Run after Phase 2's final integrity manifest has been written. The manifest
explicitly enrolls browser screenshots; arbitrary files in evidence directories
are not thereby made exportable. Historical Phase 1 manifests are read-only.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = "docs/development/video-support/evidence"
PHASE1_PNG = {
    f"{EVIDENCE}/phase-01/{name}"
    for name in ("browser-config-sharing.png", "browser-default-widgets.png", "browser-library.png")
}
REVIEW_TEXT_SUFFIXES = {
    ".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".css", ".html",
    ".md", ".rst", ".txt", ".json", ".jsonl", ".toml", ".yaml", ".yml",
    ".ini", ".cfg", ".csv", ".xml", ".bat", ".ps1", ".sh", ".lock",
}
REVIEW_TEXT_NAMES = {"LICENSE", "NOTICE", "Dockerfile", "Makefile",
                     ".gitignore", ".gitattributes", ".editorconfig"}


def safe_relative(name):
    path = PurePosixPath(name)
    return bool(name) and not path.is_absolute() and ".." not in path.parts and "\\" not in name and ":" not in name


def selected(name, screenshots):
    """Preserve Git selection, with exact permanent screenshot exceptions only."""
    if not safe_relative(name):
        return False
    path = PurePosixPath(name)
    if name == "generate-repo-zip.bat" or name in {
        f"phase-{number:02d}-review.verification.json" for number in range(2, 6)
    }:
        # Detached generated receipts are outputs, not runtime/source inputs.
        # Including the root receipt makes the next export self-referential.
        return False
    if name in screenshots:
        return path.suffix.lower() == ".png"
    # Positive source/document selection, not an inevitably incomplete media
    # denylist. New/unknown binary and media formats remain excluded by default.
    if path.suffix.lower() not in REVIEW_TEXT_SUFFIXES and path.name not in REVIEW_TEXT_NAMES:
        return False
    # Private credentials must not be exported even if accidentally Git-listed.
    private_name = path.name.lower()
    return (not private_name.startswith(".env")
            and private_name not in {"providers.json", "credentials.json", "secrets.json"}
            and path.suffix.lower() not in {".pem", ".key", ".pfx", ".p12", ".safetensors", ".pt", ".pth"})


def manifests(root, phase="phase-02"):
    if phase not in ("phase-02", "phase-03", "phase-04", "phase-05"):
        raise ValueError("Unsupported review phase.")
    required, screenshots = {}, set(PHASE1_PNG)
    phases = ("phase-01", "phase-02", "phase-03", "phase-04", "phase-05")[:int(phase[-2:])]
    for current in phases:
        prefix = f"{EVIDENCE}/{current}"
        manifest_name = prefix + "/integrity.json"
        manifest = json.loads((root / manifest_name).read_text(encoding="utf-8"))
        required[manifest_name] = hashlib.sha256((root / manifest_name).read_bytes()).hexdigest()
        for name, record in manifest["files"].items():
            if not safe_relative(name):
                raise ValueError("Unsafe evidence manifest entry.")
            required[prefix + "/" + name] = record["sha256"]
        if current != "phase-01":
            enrolled = manifest["required_screenshots"]
            investigation = (current == "phase-04"
                             and manifest.get("scope") == "investigation-only"
                             and manifest.get("status") == "blocked-at-investigation")
            if not enrolled and not investigation:
                raise ValueError(current + " browser screenshots have not been qualified.")
            for name in enrolled:
                if not safe_relative(name) or not name.startswith("browser-") or not name.endswith(".png"):
                    raise ValueError("Only explicit browser PNG evidence can be enrolled.")
                full = prefix + "/" + name
                if full not in required:
                    raise ValueError("Screenshot missing from integrity manifest.")
                screenshots.add(full)
            # Historical manifests remain archive evidence, not false assertions
            # that earlier runtime/document hashes describe the current phase.
            if current == phase:
                required.update(manifest["source_sha256"])
    for name in screenshots:
        data = (root / name).read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n") or hashlib.sha256(data).hexdigest() != required.get(name):
            raise ValueError("Screenshot integrity failure: " + name)
    return required, screenshots


def export(root, destination, phase="phase-02"):
    required, screenshots = manifests(root, phase)
    listed = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=root
    ).decode("utf-8").split("\0")
    names = sorted(name for name in set(listed) if selected(name, screenshots) and (root / name).is_file())
    missing = set(required) - set(names)
    if missing:
        raise ValueError("Required evidence/source excluded or Git-ignored: " + ", ".join(sorted(missing)))
    if phase in ("phase-04", "phase-05"):
        # Import lazily: the inventory helper reuses this module's selection
        # policy. New source paths are significant, not just changed old hashes.
        sys.path.insert(0, str(ROOT))
        from tests.video_review_sources import fingerprints
        manifest = json.loads((root / EVIDENCE / phase / "integrity.json").read_text(encoding="utf-8"))
        if fingerprints(root) != manifest["source_inventory_sha256"]:
            raise ValueError("Source inventory or content differs from final manifest.")
        if phase == "phase-05":
            from tests.verify_video_final_evidence import DOCUMENTS, REQUIRED, SCREENSHOTS
            examples = {name for name in names if name.startswith("examples/video/") and name.endswith(".json")}
            if (manifest.get("scope") != "sampled-frame-only"
                    or manifest.get("status") not in ("qualified", "partial")):
                raise ValueError("Invalid final qualification scope or status.")
            if any(manifest["source_sha256"].get(name) != digest
                   for name, digest in manifest["source_inventory_sha256"].items()):
                raise ValueError("Final manifest omits or changes source inventory hashes.")
            if not examples or not (set(DOCUMENTS) | examples) <= manifest["source_sha256"].keys():
                raise ValueError("Final manifest omits required documents or examples.")
            if not set(REQUIRED) <= manifest["files"].keys():
                raise ValueError("Final manifest omits required evidence.")
            if not set(SCREENSHOTS) <= set(manifest["required_screenshots"]):
                raise ValueError("Final manifest omits required screenshots.")
    # Validate before writing; a failed validation must not replace a good ZIP.
    for name, digest in required.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Source/evidence differs from final manifest: " + name)
    temporary = destination.with_suffix(".pending.zip")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in names:
                archive.write(root / name, name)
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError("ZIP integrity check failed.")
            for name, digest in required.items():
                if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                    raise ValueError("Archived integrity mismatch: " + name)
            member_sha256 = {name: hashlib.sha256(archive.read(name)).hexdigest()
                             for name in archive.namelist()}
            actual_png = {name for name in archive.namelist() if name.lower().endswith(".png")}
            if actual_png != screenshots:
                raise ValueError("Unexpected/missing PNG archive entries.")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    report = {
        "archive_name": destination.name,
        "archive_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "archive_bytes": destination.stat().st_size,
        "members": len(names), "verified_manifest_entries": len(required),
        "screenshots": sorted(screenshots),
        "member_sha256": member_sha256,
        "examples": sorted(name for name in names if name.startswith("examples/video/") and name.endswith(".json")),
        "example_count": sum(name.startswith("examples/video/") and name.endswith(".json") for name in names),
        "all_required_hashes_match": True,
        "phase": phase,
        "policy": "Git-listed nonignored source/document allowlist; all other formats excluded except exact manifested permanent browser PNGs",
    }
    if phase in ("phase-04", "phase-05"):
        manifest = json.loads((root / EVIDENCE / phase / "integrity.json").read_text(encoding="utf-8"))
        report.update(scope=manifest.get("scope"), qualification_status=manifest.get("status"))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("phase-02", "phase-03", "phase-04", "phase-05"), default="phase-02")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(os.environ["LOCALAPPDATA"]) / ("Temp/opencode/" + args.phase + "-review.zip")
    report = export(ROOT, output, args.phase)
    # Detached verification receipt avoids a self-referential archive hash.
    receipt = output.with_suffix(".verification.json")
    receipt.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
