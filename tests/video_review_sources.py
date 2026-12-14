"""Exact Git-selected source inventory shared by regression and archive gates."""

import hashlib
import subprocess

from tests.export_video_review import selected

def fingerprints(root):
    listed = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=root
    ).decode("utf-8").split("\0")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in sorted(set(listed))
            if selected(name, set()) and (root / name).is_file()
            # Runtime inputs include JSON, prompt text and resource Markdown,
            # not merely executable suffixes. Only documentation is excluded;
            # changed final reports are separately enrolled in the manifest.
            and not name.startswith("docs/")}
