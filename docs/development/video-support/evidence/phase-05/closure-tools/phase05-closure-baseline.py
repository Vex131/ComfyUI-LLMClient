import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from tests.video_review_sources import fingerprints

root = Path.cwd()
evidence = root / "docs/development/video-support/evidence/phase-05"
recorded = json.loads((evidence / "regressions.json").read_text())["source_sha256"]
current = fingerprints(root)
print(json.dumps({
    "added": sorted(current.keys() - recorded.keys()),
    "removed": sorted(recorded.keys() - current.keys()),
    "changed": [k for k in recorded.keys() & current.keys() if recorded[k] != current[k]],
}, indent=2))
