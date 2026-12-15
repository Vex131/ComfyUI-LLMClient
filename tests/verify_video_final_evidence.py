"""Verify final sampled-frame evidence without changing historical manifests."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.video_review_sources import fingerprints

EVIDENCE = ROOT / "docs/development/video-support/evidence/phase-05"
REQUIRED = (
    "audit.json", "actual-media.json", "baseline.json", "memory-matrix.json",
    "session-safety.json", "resources.json", "live-results.json",
    "browser-acceptance.json", "independent-review.md", "README.md",
    "acceptance.json", "regressions.json", "regression-python.txt",
    "regression-frontend.txt", "browser-final-workflow.png",
    "browser-live-stats-off.png", "browser-closure-persistent-reopen.png",
    "browser-closure-promotion.png",
)
SCREENSHOTS = (
    "browser-final-workflow.png", "browser-live-stats-off.png",
    "browser-closure-persistent-reopen.png", "browser-closure-promotion.png",
)
DOCUMENTS = (
    "docs/video-support.md",
    "docs/nodes.md",
    "README.md",
    "docs/development/video-support/phase-05-final-qualification.md",
    "docs/development/video-support/final-acceptance.md",
    "examples/video/README.md",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(refresh=False):
    path = EVIDENCE / "integrity.json"
    for name in REQUIRED:
        if not (EVIDENCE / name).is_file():
            raise ValueError("Missing final evidence: " + name)
    examples = sorted((ROOT / "examples/video").glob("*.json"))
    if not examples:
        raise ValueError("Missing video example JSON workflows.")
    for name in DOCUMENTS:
        if not (ROOT / name).is_file():
            raise ValueError("Missing final document: " + name)
    gate = json.loads((EVIDENCE / "regressions.json").read_text(encoding="utf-8"))
    if (gate["python"]["returncode"] != 0 or gate["frontend"]["returncode"] != 0
            or gate["source_unchanged_during_checks"] is not True):
        raise ValueError("Regression gate has not passed.")
    sources = gate["source_sha256"]
    if fingerprints(ROOT) != sources:
        raise ValueError("Source inventory or content changed after regression.")
    acceptance = json.loads((EVIDENCE / "acceptance.json").read_text(encoding="utf-8"))
    status = acceptance["status"]
    if status not in ("qualified", "partial"):
        raise ValueError("Final acceptance status must be qualified or partial.")
    if refresh:
        source_hashes = dict(sources)
        for name in DOCUMENTS:
            source_hashes[name] = sha(ROOT / name)
        for item in examples:
            source_hashes[item.relative_to(ROOT).as_posix()] = sha(item)
        manifest = {
            "scope": "sampled-frame-only", "status": status,
            "source_inventory_sha256": sources, "source_sha256": source_hashes,
            "required_screenshots": list(SCREENSHOTS),
            "files": {item.relative_to(EVIDENCE).as_posix(): {
                "bytes": item.stat().st_size, "sha256": sha(item)}
                for item in sorted(EVIDENCE.rglob("*")) if item.is_file() and item != path},
        }
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["scope"] != "sampled-frame-only" or manifest["status"] != status:
        raise ValueError("Final manifest scope or acceptance status mismatch.")
    if manifest["source_inventory_sha256"] != sources:
        raise ValueError("Source inventory differs from regression gate.")
    needed_sources = set(DOCUMENTS) | {item.relative_to(ROOT).as_posix() for item in examples} | set(sources)
    if not needed_sources <= manifest["source_sha256"].keys():
        raise ValueError("Final manifest omits required source or documents.")
    if not set(REQUIRED) <= manifest["files"].keys():
        raise ValueError("Final manifest omits required evidence.")
    if not set(SCREENSHOTS) <= set(manifest["required_screenshots"]):
        raise ValueError("Final manifest omits required screenshots.")
    for name, digest in manifest["source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Source integrity mismatch: " + name)
    for name, record in manifest["files"].items():
        if sha(EVIDENCE / name) != record["sha256"]:
            raise ValueError("Evidence integrity mismatch: " + name)
    print(json.dumps({"result": "pass", "scope": manifest["scope"],
                      "qualification_status": status,
                      "sources": len(manifest["source_sha256"]),
                      "evidence_files": len(manifest["files"])}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    verify(parser.parse_args().refresh)
