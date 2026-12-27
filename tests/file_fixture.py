"""Disposable real source paths for generation tests that mock text extraction."""
import tempfile
from pathlib import Path


def document_path(test):
    directory = tempfile.TemporaryDirectory(prefix="llmclient-file-fixture-")
    test.addCleanup(directory.cleanup)
    path = Path(directory.name, "reference.txt")
    path.write_text("fixture", encoding="utf-8")
    return str(path)
