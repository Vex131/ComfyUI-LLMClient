"""Explicit operator-only, revision-pinned retrieval model installation."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None):
    from services.retrieval.models import MODEL_PROFILES, MODEL_ALIASES, MEDIA_PROFILES, install_model
    profiles = {**MODEL_PROFILES, **MEDIA_PROFILES}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(set(profiles) | set(MODEL_ALIASES)))
    parser.add_argument("--models-dir", required=True, type=Path, help="Trusted ComfyUI models directory")
    parser.add_argument("--revision", required=True, help="Full immutable model repository commit")
    args = parser.parse_args(argv)
    try:
        install_model(args.model, args.models_dir, args.revision)
    except ValueError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
