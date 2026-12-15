"""Owned cleanup guards must remain active with Python optimization."""

import hashlib
import subprocess
import sys
import unittest

from tests.qualify_video_final import ROOT, validate_owned_cleanup_graph


class FinalCleanupTests(unittest.TestCase):
    def test_exact_identity_and_prompt_required(self):
        selected = "owned-synthetic-identifier"
        digest = hashlib.sha256(selected.encode()).hexdigest()
        graph = {"3": {"class_type": "LLMGenerate", "inputs": {
            "memory": True, "prompt": "Owned review prompt", "sessions": selected}}}
        self.assertEqual(validate_owned_cleanup_graph(graph, "Owned review", digest), selected)
        with self.assertRaises(ValueError):
            validate_owned_cleanup_graph(graph, "Other prompt", digest)
        with self.assertRaises(ValueError):
            validate_owned_cleanup_graph(graph, "Owned review", "0" * 64)
        graph["3"]["inputs"]["sessions"] = ""
        with self.assertRaises(ValueError):
            validate_owned_cleanup_graph(graph, "Owned review", digest)

    def test_optimized_python_rejects_unowned_graph(self):
        code = """
from tests.qualify_video_final import validate_owned_cleanup_graph
cases = [
    {},
    {"3": {"class_type": "Diffusion", "inputs": {}}},
    {"3": {"class_type": "LLMGenerate", "inputs": {
        "memory": True, "prompt": "Wrong prompt", "sessions": "not-owned"}}},
    {"3": {"class_type": "LLMGenerate", "inputs": {
        "memory": True, "prompt": "Owned prompt", "sessions": "not-owned"}}},
]
for graph in cases:
    try:
        validate_owned_cleanup_graph(graph, "Owned prompt", "0" * 64)
    except ValueError:
        continue
    raise SystemExit("Optimized ownership validation failed")
"""
        result = subprocess.run([sys.executable, "-O", "-c", code],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
