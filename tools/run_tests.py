"""Run offline Python regressions with disposable retrieval operator settings."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="llmclient-offline-") as directory:
        settings = Path(directory) / "retrieval-settings.json"
        settings.write_text("{}", encoding="utf-8")
        provider = Path(directory) / "retrieval-provider.json"
        provider.write_text('{"enabled": false, "models": [], "tokens": []}', encoding="utf-8")
        env = dict(os.environ)
        env["COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS"] = str(settings)
        env["COMFYUI_LLMCLIENT_RETRIEVAL_CONFIG"] = str(provider)
        command = [sys.executable, "-m", "unittest", *(arguments or ["discover", "-s", "tests", "-q"])]
        return subprocess.run(command, cwd=root, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
