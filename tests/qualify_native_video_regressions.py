"""Regression evidence for the blocked Phase 4 investigation, not native support."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests import qualify_video_regressions as recorder
from tests.video_review_sources import fingerprints

recorder.EVIDENCE = recorder.ROOT / "docs/development/video-support/evidence/phase-04"
recorder.fingerprints = lambda: fingerprints(recorder.ROOT)

if __name__ == "__main__":
    raise SystemExit(recorder.main())
