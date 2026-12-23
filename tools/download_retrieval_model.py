"""Explicit operator-only, revision-pinned retrieval model installation."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None):
    from services.retrieval.models import MODEL_PROFILES, MODEL_ALIASES, installation_status
    from services.retrieval.multimodal import MEDIA_PROFILES
    profiles = {**MODEL_PROFILES, **MEDIA_PROFILES}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(set(profiles) | set(MODEL_ALIASES)))
    parser.add_argument("--models-dir", required=True, type=Path, help="Trusted ComfyUI models directory")
    parser.add_argument("--revision", required=True, help="Full immutable model repository commit")
    args = parser.parse_args(argv)
    if len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision.lower()):
        parser.error("--revision must be a full 40-character hexadecimal commit")
    key = MODEL_ALIASES.get(args.model, args.model)
    profile = profiles[key]
    category = ("llm_embeddings" if profile.kind == "embedding" else
                "llm_rerankers" if profile.kind == "reranking" else "llm_media")
    destination = args.models_dir.expanduser().resolve() / category / key.rsplit("/", 1)[-1]
    staging = destination.with_name(destination.name + ".partial")
    if destination.exists():
        parser.error("Destination already exists; existing installations are never overwritten")
    staging.mkdir(parents=True, exist_ok=True)
    marker = staging / "llmclient-install.json"
    manifest = {"source": key, "revision": args.revision.lower()}
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) != manifest:
        parser.error("Incomplete installation belongs to a different revision")
    marker.write_text(json.dumps(manifest), encoding="utf-8")
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=key, revision=args.revision.lower(), local_dir=str(staging),
                      allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors"])
    if not installation_status(staging):
        raise ValueError("Downloaded model installation is incomplete; staging is retained for resume")
    staging.rename(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
