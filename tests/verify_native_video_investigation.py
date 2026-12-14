"""Verify investigation-only source/evidence without rewriting historical manifests."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.video_review_sources import fingerprints

EVIDENCE = ROOT / "docs/development/video-support/evidence/phase-04"
REQUIRED = ("installed-inventory.json", "installed-strata-initial.json",
            "upstream-research.json", "README.md",
            "regressions.json", "regression-python.txt", "regression-frontend.txt",
            "independent-review.md")
DOCUMENTS = ("docs/video-support.md",
             "docs/development/video-support/phase-00-architecture.md",
             "docs/development/video-support/phase-04-native-providers.md")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(refresh=False):
    path = EVIDENCE / "integrity.json"
    for name in REQUIRED:
        if not (EVIDENCE / name).is_file():
            raise ValueError("Missing investigation evidence: " + name)
    if refresh:
        gate = json.loads((EVIDENCE / "regressions.json").read_text(encoding="utf-8"))
        if gate["python"]["returncode"] or gate["frontend"]["returncode"] or not gate["source_unchanged_during_checks"]:
            raise ValueError("Regression gate has not passed.")
        sources = dict(gate["source_sha256"])
        if fingerprints(ROOT) != sources:
            raise ValueError("Source inventory or content changed after regression.")
        for name, digest in sources.items():
            if sha(ROOT / name) != digest:
                raise ValueError("Source changed after regression: " + name)
        for name in DOCUMENTS:
            sources[name] = sha(ROOT / name)
        # Root-level runtime/config files also belong to the delivered source.
        for item in ROOT.iterdir():
            if item.is_file() and item.suffix in (".py", ".toml"):
                sources[item.name] = sha(item)
        manifest = {
            "scope": "investigation-only", "status": "blocked-at-investigation",
            "source_inventory_sha256": dict(gate["source_sha256"]),
            "source_sha256": sources, "required_screenshots": [],
            "files": {item.relative_to(EVIDENCE).as_posix(): {
                "bytes": item.stat().st_size, "sha256": sha(item)}
                for item in sorted(EVIDENCE.rglob("*")) if item.is_file() and item != path},
        }
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["scope"] != "investigation-only" or manifest["status"] != "blocked-at-investigation":
        raise ValueError("This verifier cannot certify native acceptance.")
    if fingerprints(ROOT) != manifest["source_inventory_sha256"]:
        raise ValueError("Source inventory or content differs from final gate.")
    for name, digest in manifest["source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Source integrity mismatch: " + name)
    for name, record in manifest["files"].items():
        if sha(EVIDENCE / name) != record["sha256"]:
            raise ValueError("Evidence integrity mismatch: " + name)
    print(json.dumps({"result": "pass", "scope": manifest["scope"],
                      "qualification_status": manifest["status"],
                      "sources": len(manifest["source_sha256"]),
                      "evidence_files": len(manifest["files"])}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    verify(parser.parse_args().refresh)
