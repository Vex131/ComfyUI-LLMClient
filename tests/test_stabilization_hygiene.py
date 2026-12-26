"""Offline test isolation and public-package safety regressions."""
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from tools import run_tests


ROOT = Path(__file__).resolve().parents[1]


class StabilizationHygieneTests(unittest.TestCase):
    def test_runner_isolates_operator_settings_and_cleans_up_on_failure(self):
        temporary = []

        def run(command, *, cwd, env):
            self.assertEqual(command[1:], ["-m", "unittest", "tests.test_retrieval_native", "-q"])
            self.assertEqual(cwd, ROOT)
            for name in ("COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS", "COMFYUI_LLMCLIENT_RETRIEVAL_CONFIG"):
                path = Path(env[name])
                self.assertTrue(path.is_file())
                self.assertNotEqual(env[name], os.environ.get(name))
                temporary.append(path.parent)
            self.assertEqual(Path(env["COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS"]).read_text(), "{}")
            self.assertIn('"enabled": false', Path(env["COMFYUI_LLMCLIENT_RETRIEVAL_CONFIG"]).read_text())
            return subprocess.CompletedProcess(command, 1)

        before = dict(os.environ)
        with patch.object(run_tests.subprocess, "run", side_effect=run):
            self.assertEqual(run_tests.main(["tests.test_retrieval_native", "-q"]), 1)
        self.assertEqual(dict(os.environ), before)
        self.assertTrue(temporary)
        self.assertTrue(all(not directory.exists() for directory in temporary))

    def test_public_candidates_do_not_include_local_runtime_or_private_launchers(self):
        result = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=ROOT, capture_output=True, check=True)
        names = {name for name in result.stdout.decode("utf-8").split("\0") if name}
        # Both existing distributors explicitly exclude maintained local evidence,
        # including older reports that predate the ignore policy and remain tracked.
        self.assertIn("docs/run-artifacts/", (ROOT / ".comfyignore").read_text())
        packer = ROOT / "generate-repo-zip.bat"
        if packer.is_file():
            self.assertIn("docs/run-artifacts/*", packer.read_text())
        names = {name for name in names if not name.startswith("docs/run-artifacts/")}
        prohibited_roots = (".tmp/", "docs/run-artifacts/", ".playwright-mcp/",
                            "ComfyUI-Launcher-Files/", "node_modules/", ".venv/", "venv/")
        prohibited_suffixes = {".db", ".sqlite", ".sqlite3", ".safetensors", ".gguf", ".pyc", ".zip"}
        bad = sorted(name for name in names if name.startswith(prohibited_roots)
                     or Path(name).suffix.lower() in prohibited_suffixes
                     or name in ("unused", "providers.json", ".env"))
        self.assertEqual(bad, [], "Ignore rules do not remove already staged files.")
        self.assertIn("services/retrieval/verification_admission.py", names)
        self.assertTrue((ROOT / "services/retrieval/verification_admission.py").is_file())
        self.assertFalse((ROOT / "unused").exists())


if __name__ == "__main__":
    unittest.main()
