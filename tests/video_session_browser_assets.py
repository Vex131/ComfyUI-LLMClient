"""Prepare/clean exact owned synthetic assets for interactive Chrome qualification."""
import json
import os
from pathlib import Path
import sys
import hashlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HOST = Path(os.environ.get("COMFYUI_ROOT", str(Path.home() / "ComfyUI")))
STATE = Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode/phase03-browser-assets.json"


def prepare():
    from tests.video_generation_fixtures import clip
    from urllib.parse import urlsplit
    path = HOST / "input/llm-phase03-browser-owned.mkv"
    if path.exists() or STATE.exists():
        raise RuntimeError("Owned fixture already exists; inspect ownership before reuse.")
    clip(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    STATE.write_text(json.dumps({"asset": path.name, "sha256": digest}), encoding="utf-8")
    cache = json.loads((HOST / "user/llmclient/providers.json").read_text(encoding="utf-8"))
    providers = [base for base, entry in cache.items() if entry.get("profile") == "strata"]
    if len(providers) != 1 or urlsplit(providers[0]).username or urlsplit(providers[0]).password:
        raise RuntimeError("A unique credential-free configured Strata endpoint is required.")
    print(json.dumps({"asset": path.name, "sha256": digest, "provider": providers[0]}))


def cleanup():
    state = json.loads(STATE.read_text(encoding="utf-8"))
    path = HOST / "input" / state["asset"]
    assert path.name == "llm-phase03-browser-owned.mkv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != state["sha256"]:
        raise RuntimeError("Owned asset changed; refusing cleanup.")
    path.unlink()
    STATE.unlink()
    print("Owned synthetic browser asset removed.")


if __name__ == "__main__":
    {"prepare": prepare, "cleanup": cleanup}[sys.argv[1]]()
