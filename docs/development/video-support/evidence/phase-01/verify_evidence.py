"""Verify the final gate's source hashes and permanent evidence trackability."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys


SCREENSHOTS = ("browser-config-sharing.png", "browser-default-widgets.png", "browser-library.png")


def main():
    directory = Path(__file__).resolve().parent
    root = directory.parents[4]
    gate = json.loads((directory / "regressions.json").read_text(encoding="utf-8"))
    changed = [path for path, digest in gate["source_sha256"].items()
               if hashlib.sha256((root / path).read_bytes()).hexdigest() != digest]
    assert not changed, changed
    manifest_path = directory / "integrity.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    refresh = "--refresh" in sys.argv
    # Refresh may update changed correction evidence, never silently drop an
    # expected artifact or replace the original installed-host screenshots.
    for name, record in manifest["files"].items():
        path = directory / name
        assert path.is_file(), f"Missing required evidence: {name}"
        if not refresh or name in SCREENSHOTS:
            assert path.stat().st_size == record["bytes"], name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], name
    from PIL import Image
    for name in SCREENSHOTS:
        assert name in manifest["files"], name
        with Image.open(directory / name) as image:
            assert image.format == "PNG", name
            image.verify()
    files = sorted(path for path in directory.rglob("*")
                   if path.is_file() and path != manifest_path and "__pycache__" not in path.parts)
    for path in files:
        if path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8"))
    names = [path.relative_to(root).as_posix() for path in files]
    ignored = subprocess.run(["git", "check-ignore", "--", *names], cwd=root,
                             capture_output=True, text=True)
    assert ignored.returncode == 1, ignored.stdout + ignored.stderr
    report = {
        "checked_source_files": len(gate["source_sha256"]),
        "source_hashes_match_final_regression_gate": True,
        "evidence_json_parses": True,
        "evidence_not_git_ignored": True,
        "required_screenshots_readable": True,
        "files": {path.relative_to(directory).as_posix(): {"bytes": path.stat().st_size,
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                  for path in files},
    }
    if refresh:
        manifest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    else:
        assert set(report["files"]) == set(manifest["files"]), "Unmanifested evidence; use --refresh after qualification"
    print(f"Source hashes match ({report['checked_source_files']} files); "
          f"{len(files)} evidence files parse where JSON and are not Git-ignored.")


if __name__ == "__main__":
    main()
