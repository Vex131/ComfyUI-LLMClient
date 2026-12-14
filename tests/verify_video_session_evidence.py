"""Create/verify Phase 3 integrity without rewriting historical phase manifests."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/development/video-support/evidence/phase-03"
SCREENSHOTS = ("browser-session-chain.png", "browser-memory-inheritance.png",
               "browser-live-stats-off.png")
REQUIRED = ("baseline.json", "memory-matrix.json", "session-safety.json",
            "continuity.json", "transport-benchmarks.json", "live-continuity.json",
            "browser-acceptance.json", "regressions.json", "regression-python.txt",
            "regression-frontend.txt", "independent-review.md")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(refresh=False):
    path = EVIDENCE / "integrity.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    for name in (*REQUIRED, *SCREENSHOTS):
        if not (EVIDENCE / name).is_file():
            raise ValueError("Required Phase 3 evidence missing: " + name)
    if previous:
        for name, record in previous["files"].items():
            item = EVIDENCE / name
            if not item.is_file() or not refresh and sha(item) != record["sha256"]:
                raise ValueError("Previously recorded evidence missing/changed: " + name)
    if refresh:
        gate = json.loads((EVIDENCE / "regressions.json").read_text(encoding="utf-8"))
        if gate["python"]["returncode"] or gate["frontend"]["returncode"] or not gate["source_unchanged_during_checks"]:
            raise ValueError("Final regression gate has not passed.")
        sources = dict(gate["source_sha256"])
        for name in ("docs/video-support.md", "docs/development/testing.md",
                     "docs/development/video-support/phase-03-video-sessions.md"):
            sources[name] = sha(ROOT / name)
        previous = {
            "scope": "Phase 3 final source and permanent evidence; historical manifests preserved",
            "source_sha256": sources, "required_screenshots": list(SCREENSHOTS),
            "files": {p.relative_to(EVIDENCE).as_posix(): {
                "bytes": p.stat().st_size, "sha256": sha(p)}
                for p in sorted(EVIDENCE.rglob("*")) if p.is_file() and p != path},
        }
        path.write_text(json.dumps(previous, indent=2) + "\n", encoding="utf-8")
    if not previous:
        raise ValueError("No final integrity manifest; refresh only after qualification.")
    for name, digest in previous["source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Source differs from final gate: " + name)
    for name in previous["files"]:
        result = subprocess.run(["git", "check-ignore", "--", str(EVIDENCE / name)],
                                cwd=ROOT, capture_output=True)
        if result.returncode != 1:
            raise ValueError("Permanent evidence is ignored: " + name)
    print(json.dumps({"result": "pass", "sources": len(previous["source_sha256"]),
                      "evidence": len(previous["files"]), "screenshots": list(SCREENSHOTS)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    verify(parser.parse_args().refresh)
