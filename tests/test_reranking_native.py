"""Native reranking controls without model weights or inference."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from services.retrieval.native import (
    NativeIndex, config_identity, index_config_identity, normalize_config,
)
from tests.test_retrieval_native import FixtureEngine


def config(**controls):
    return {"device": "CPU", "retrieval": {"retrieval": "hybrid_rerank", **controls}}


class NativeRerankingControlsTests(unittest.TestCase):
    def test_defaults_and_empty_instruction(self):
        default = normalize_config(config())
        empty = normalize_config(config(reranking_instruction=""))
        self.assertEqual(default, empty)
        self.assertEqual(default["retrieval"]["reranking_precision"], "model-default")

    def test_validation_is_scoped_and_does_not_require_installed_model(self):
        valid = normalize_config(config(reranking_model="not-installed",
                                        reranking_precision="bf16",
                                        reranking_instruction="find relevant evidence"))
        self.assertEqual(valid["retrieval"]["reranking_model"], "not-installed")
        for controls in ({"reranking_precision": "invalid"},
                         {"reranking_precision": None},
                         {"reranking_instruction": 123},
                         {"reranking_instruction": " "},
                         {"reranking_instruction": "é" * 2049}):
            with self.subTest(controls=controls), self.assertRaises(ValueError):
                normalize_config(config(**controls))
        for field in ("reranking_precision", "reranking_instruction"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                normalize_config({"retrieval": {"retrieval": "hybrid", field: "fp32"}})

    def test_controls_change_config_not_index_identity(self):
        baseline = config()
        for controls in ({"reranking_precision": "fp32"},
                         {"reranking_instruction": "Prioritize evidence"}):
            changed = config(**controls)
            self.assertNotEqual(config_identity(baseline), config_identity(changed))
            self.assertEqual(index_config_identity(baseline), index_config_identity(changed))

    def test_search_forwards_explicit_controls_and_shared_default_resolution(self):
        calls = []

        class Reranker:
            def __init__(self, **kwargs):
                pass

            def rerank(self, model, query, texts, top_n=None, device=None, **kwargs):
                calls.append((model, query, texts, top_n, device, kwargs))
                return {"results": [{"index": i, "relevance_score": 1.0}
                                    for i in range(min(top_n, len(texts)))]}

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            source.write_text("apple evidence", encoding="utf-8")
            for controls, expected in (
                ({}, {"config": {}}),
                ({"reranking_precision": "fp32", "reranking_instruction": "Find apples"},
                 {"precision": "fp32", "instruction": "Find apples", "config": {}}),
            ):
                engine = FixtureEngine()
                engine.registry = engine.runtime = None
                index = NativeIndex(str(source), config(**controls), engine)
                try:
                    with patch("services.retrieval.reranking.RerankingEngine", Reranker):
                        self.assertIn("apple", index.search_structured("apple")["results"][0]["text"])
                    self.assertEqual(calls[-1][-1], expected)
                finally:
                    index._store.close()


if __name__ == "__main__":
    unittest.main()
