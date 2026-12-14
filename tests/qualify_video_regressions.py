"""Record authoritative Python/frontend regression counts and source hashes."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/development/video-support/evidence/phase-01"


def fingerprints():
    paths = []
    for directory in ("nodes", "core", "services", "providers", "web", "tests"):
        paths.extend(path for path in (ROOT / directory).rglob("*")
                     if path.suffix in (".py", ".mjs", ".cjs", ".js"))
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def run(command, filename):
    started = time.perf_counter()
    process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                             encoding="utf-8", errors="replace")
    log = process.stdout + process.stderr
    (EVIDENCE / filename).write_text(log, encoding="utf-8")
    return process, log, time.perf_counter() - started


def main():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    before = fingerprints()
    py_command = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", ".", "-v"]
    py, log, elapsed = run(py_command, "regression-python.txt")
    total = re.search(r"Ran (\d+) tests?", log)
    skips = re.findall(r"^(.+?) \.\.\. skipped (.+)$", log, re.MULTILINE)
    failures = len(re.findall(r"^FAIL: ", log, re.MULTILINE))
    errors = len(re.findall(r"^ERROR: ", log, re.MULTILINE))
    count = int(total[1]) if total else None
    python = {
        "command": "host-python -m unittest discover -s tests -t . -v",
        "returncode": py.returncode, "total": count,
        "passed": count - len(skips) - failures - errors if count is not None else None,
        "failures": failures, "errors": errors, "skipped": len(skips),
        "skip_reasons": skips, "duration_seconds": elapsed,
    }
    files = sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / "tests").glob("test_*.cjs"))
    js, log, elapsed = run(["node", "--test", "--test-reporter=tap", *files], "regression-frontend.txt")
    frontend = {"command": "node --test --test-reporter=tap tests/test_*.cjs (expanded file list)",
                "returncode": js.returncode, "duration_seconds": elapsed, "files": files}
    for key in ("tests", "pass", "fail", "cancelled", "skipped", "todo"):
        match = re.search(r"^# " + key + r" (\d+)$", log, re.MULTILINE)
        frontend[key] = int(match[1]) if match else None
    after = fingerprints()
    report = {"python": python, "frontend": frontend, "source_unchanged_during_checks": before == after,
              "source_sha256": after}
    (EVIDENCE / "regressions.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "source_sha256"}, indent=2))
    return 0 if not (py.returncode or js.returncode or before != after) else 1


if __name__ == "__main__":
    raise SystemExit(main())
