"""Full Phase 2 suites using the established aggregate evidence recorder."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests import qualify_video_regressions as recorder

recorder.EVIDENCE = recorder.ROOT / "docs/development/video-support/evidence/phase-02"

if __name__ == "__main__":
    raise SystemExit(recorder.main())
