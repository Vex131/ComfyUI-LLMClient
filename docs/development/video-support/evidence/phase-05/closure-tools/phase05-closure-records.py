import hashlib
import json
from pathlib import Path
from shutil import copyfile
from urllib.request import urlopen
import sys
sys.path.insert(0, str(Path.cwd()))
from tests.video_review_sources import fingerprints

root = Path.cwd()
e = root / "docs/development/video-support/evidence/phase-05"
tmp = Path(__file__).parent
tools = e / "closure-tools"
tools.mkdir(exist_ok=True)
for name in ("phase05-closure-assets.py", "phase05-closure-audit.py",
             "phase05-roundtrip-diff.py", "phase05-closure-records.py",
             "phase05-browser-diagnostics.ps1", "phase05-closure-baseline.py"):
    copyfile(tmp / name, tools / name)
sha = lambda data: hashlib.sha256(data).hexdigest()
baseline = json.loads((e / "closure-baseline/regressions.json").read_text())["source_sha256"]
gate = json.loads((e / "regressions.json").read_text())
current = fingerprints(root)
if current != gate["source_sha256"]:
    raise ValueError("Source changed after refreshed gate")
runtime_prefixes = ("nodes/", "services/", "core/", "providers/", "web/", "api/", "tools/", "resources/")
runtime_names = {"__init__.py", "config.py", "routes.py", "requirements.txt", "pyproject.toml"}
runtime = {k for k in baseline.keys() | current.keys() if k.startswith(runtime_prefixes) or k in runtime_names}
changed_runtime = sorted(k for k in runtime if baseline.get(k) != current.get(k))
if changed_runtime:
    raise ValueError("Unexpected production runtime change")
served = urlopen("http://100.84.76.75:8189/extensions/ComfyUI-LLMClient/modules/sessions.mjs").read()
if sha(served) != current["web/modules/sessions.mjs"]:
    raise ValueError("Installed served module differs")
record = {
    "baseline_original_source_entries": len(baseline),
    "current_source_entries": len(current),
    "baseline_added": sorted(current.keys() - baseline.keys()),
    "baseline_removed": sorted(baseline.keys() - current.keys()),
    "baseline_changed": sorted(k for k in baseline.keys() & current.keys() if baseline[k] != current[k]),
    "production_runtime_differences": changed_runtime,
    "current_source_matches_refreshed_regression_gate": True,
    "installed_served_sessions_module_sha256": sha(served),
    "installed_served_module_matches_gate": True,
    "after_user_reported_server_restart": True,
    "restart_scope": "User reported server restart; MCP tools disappeared briefly and returned with only about:blank. No agent-issued ComfyUI/inference restart.",
}
(e / "closure-integrity-check.json").write_text(json.dumps(record, indent=2) + "\n")
assets = []
for suffix in ("", "-promotion"):
    state = json.loads((tmp / ("phase05-closure-assets" + suffix + ".json")).read_text())
    path = Path.home() / "ComfyUI/input" / state["asset"]
    if path.exists():
        raise ValueError("Owned media remains")
    assets.append({**state, "hash_checked_before_removal": True, "absent": True})
download = root / ".playwright-mcp/phase05-closure-owned-compat-20261215.json"
saved_copy = e / "closure-exported-workflow.json"
if download.exists():
    original = download.read_bytes()
    copyfile(download, saved_copy)
    if sha(download.read_bytes()) != sha(saved_copy.read_bytes()):
        raise ValueError("Owned download changed before cleanup")
    download.unlink()
cleanup = {
    "owned_media": assets,
    "sessions": json.loads((e / "closure-session-cleanup.json").read_text()),
    "owned_download_archived_and_removed": not download.exists(),
    "owned_download_sha256": sha(saved_copy.read_bytes()),
    "browser_cleanup": "After MCP returned, listing showed only about:blank; that empty MCP session was closed. Earlier qualification session was no longer exposed after the user-reported server restart.",
    "normal_session_tombstones_retained": True,
    "owned_workflows": "Qualification workflows were temporary browser drafts; exported JSON is retained as permanent sanitized evidence. No server workflow save/delete API was used.",
    "user_artifacts_deleted": False,
    "approved_temp_diagnostics": "Retained exact helper/state files in approved OpenCode temp directory; executed helper sources are archived under closure-tools. No wildcard cleanup.",
}
(e / "closure-cleanup.json").write_text(json.dumps(cleanup, indent=2) + "\n")
print(json.dumps(record, indent=2))
