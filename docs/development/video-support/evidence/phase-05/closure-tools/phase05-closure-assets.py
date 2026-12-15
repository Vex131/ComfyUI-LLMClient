import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen
sys.path.insert(0, str(Path.cwd()))
from tests.video_generation_fixtures import clip

host = Path.home() / "ComfyUI"
promotion = "promotion" in sys.argv
suffix = "-promotion" if promotion else ""
path = host / ("input/llm-phase05-closure-owned-20261215" + suffix + ".mkv")
state = Path(__file__).with_name("phase05-closure-assets" + suffix + ".json")
if len(sys.argv) > 1 and sys.argv[1] == "remove":
    record = json.loads(state.read_text())
    if record["asset"] != path.name or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("Owned fixture identity/hash mismatch.")
    path.unlink()
    print(json.dumps({"owned_source_removed": not path.exists(), **record}))
else:
    if path.exists() or state.exists():
        raise ValueError("Refusing to overwrite fixture or ownership record.")
    record = {"asset": path.name, **clip(path)}
    state.write_text(json.dumps(record))
    cache = json.loads((host / "user/llmclient/providers.json").read_text())
    bases = [base for base, entry in cache.items() if entry.get("profile") == "strata"]
    print(json.dumps({"fixture": record, "strata_endpoints": bases}))
