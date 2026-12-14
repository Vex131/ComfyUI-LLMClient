"""Create/verify Phase 2 evidence integrity without rewriting Phase 1 records."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/development/video-support/evidence/phase-02"
SCREENSHOTS = (
    "browser-video-input.png", "browser-image-video.png",
    "browser-agent-video.png", "browser-live-stats-off.png",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(refresh=False):
    path = EVIDENCE / "integrity.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if previous:
        for name, record in previous["files"].items():
            if not (EVIDENCE / name).is_file():
                raise ValueError("Previously recorded evidence missing: " + name)
            if not refresh and sha(EVIDENCE / name) != record["sha256"]:
                raise ValueError("Evidence changed: " + name)
    if refresh:
        gate = json.loads((EVIDENCE / "regressions.json").read_text(encoding="utf-8"))
        if gate["python"]["returncode"] or gate["frontend"]["returncode"] or not gate["source_unchanged_during_checks"]:
            raise ValueError("Regression gate has not passed.")
        screenshots = list(SCREENSHOTS)
        if any(not (EVIDENCE / name).is_file() for name in screenshots):
            raise ValueError("Browser acceptance screenshots are missing.")
        files = {
            p.relative_to(EVIDENCE).as_posix(): {"bytes": p.stat().st_size, "sha256": sha(p)}
            for p in sorted(EVIDENCE.rglob("*"))
            if p.is_file() and p != path
        }
        sources = dict(gate["source_sha256"])
        for name in (
            "docs/nodes.md", "docs/multiple-images.md", "docs/video-support.md",
            "docs/development/testing.md",
            "docs/development/video-support/phase-02-sampled-generation.md",
        ):
            sources[name] = sha(ROOT / name)
        previous = {"files": files, "required_screenshots": screenshots,
                    "source_sha256": sources,
                    "scope": "Phase 2 source and permanent evidence; Phase 1 manifests preserved"}
        path.write_text(json.dumps(previous, indent=2) + "\n", encoding="utf-8")
    if not previous:
        raise ValueError("No final integrity manifest; run --refresh after qualification.")
    for name, digest in previous["source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Source differs from final aggregate: " + name)
    for name in previous["files"]:
        checked = subprocess.run(["git", "check-ignore", "--", str(EVIDENCE / name)],
                                 cwd=ROOT, capture_output=True)
        if checked.returncode != 1:
            raise ValueError("Permanent evidence is Git-ignored: " + name)
    print(json.dumps({"source_files": len(previous["source_sha256"]),
                      "evidence_files": len(previous["files"]),
                      "required_screenshots": previous["required_screenshots"], "result": "pass"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    verify(parser.parse_args().refresh)
