"""Native configuration regressions require no model weights or user data."""

import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from services.retrieval.native import normalize_config, config_identity


class NativeConfigurationTests(unittest.TestCase):
    def test_legacy_defaults_are_ephemeral_semantic(self):
        config = normalize_config({"embedding_model_path": "local", "top_k": 5, "device": "CPU"})
        self.assertEqual(config["persistence"], {"persistence": "ephemeral"})
        self.assertEqual(config["retrieval"], {"retrieval": "semantic"})

    def test_invalid_limits_fail_before_extraction(self):
        for field, value in (("top_k", True), ("chunk_overlap", 800),
                             ("candidate_count", 201), ("neighbor_count", -1),
                             ("context_bytes", 0), ("device", "other")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                normalize_config({field: value})

    def test_persistence_requires_explicit_named_collection(self):
        with self.assertRaises(ValueError):
            normalize_config({"persistence": {"persistence": "collection"}})
        config = normalize_config({"persistence": {"persistence": "collection", "collection_name": "notes"}})
        self.assertEqual(config["persistence"]["collection_name"], "notes")

    def test_every_retrieval_setting_changes_identity(self):
        baseline = config_identity({})
        for changed in ({"retrieval": "lexical"}, {"chunk_size": 900},
                        {"context_bytes": 20000}, {"neighbor_count": 1},
                        {"persistence": "automatic"},
                        {"retrieval": {"retrieval": "hybrid_rerank", "reranking_model": "fixture"}}):
            self.assertNotEqual(config_identity(changed), baseline)


class FixtureEngine:
    def __init__(self):
        self.calls = []

    def register_local(self, path):
        return "fixture"

    def compatibility_identity(self, model, **kwargs):
        return "fixture-space-v1"

    def token_count(self, model, texts, **kwargs):
        return {"counts": [len(text) for text in texts], "max_tokens": 256}

    def embed(self, model, texts, **kwargs):
        self.calls.extend(texts)
        return {"identity": "fixture-space-v1",
                "data": [{"index": i, "embedding": [1., 0.] if "apple" in text else [0., 1.]}
                         for i, text in enumerate(texts)]}


class NativeServiceTests(unittest.TestCase):
    def test_native_token_budget_excludes_whole_overbudget_passages(self):
        from services.retrieval.native import NativeIndex
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            source.write_text("apple evidence", encoding="utf-8")
            for mode in ("lexical", "semantic"):
                index = NativeIndex(str(source), {"retrieval": mode, "device": "CPU",
                                    "context_tokens": 1}, FixtureEngine())
                try:
                    self.assertEqual(index.search_structured("apple")["results"], [])
                finally:
                    index._store.close()

    def test_reranking_candidate_bounds_include_two_hundred(self):
        from services.retrieval.native import NativeIndex
        class Reranker:
            def __init__(self, **kwargs):
                pass
            def rerank(self, model, query, texts, top_n=None, **kwargs):
                return {"results": [{"index": i, "relevance_score": 1.0}
                                    for i in range(min(top_n, len(texts)))]}
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            source.write_text("apple evidence", encoding="utf-8")
            for count in (100, 101, 200):
                engine = FixtureEngine()
                engine.registry = None
                engine.runtime = None
                index = NativeIndex(str(source), {"device": "CPU", "candidate_count": count,
                                    "retrieval": {"retrieval": "hybrid_rerank"}}, engine)
                try:
                    with patch("services.retrieval.reranking.RerankingEngine", Reranker):
                        self.assertIn("apple", index.search_structured("apple")["results"][0]["text"])
                finally:
                    index._store.close()

    def test_old_collection_instance_never_mixes_new_build_provenance(self):
        from services.retrieval.native import NativeIndex
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            source.write_text("apple old evidence", encoding="utf-8")
            config = {"retrieval": "lexical", "device": "CPU", "neighbor_count": 1,
                      "persistence": {"persistence": "collection", "collection_name": "shared"}}
            Path(directory, "store").mkdir()
            with patch.dict("os.environ", {"COMFYUI_LLMCLIENT_RETRIEVAL_DIR": str(Path(directory, "store"))}):
                first = NativeIndex(str(source), config, FixtureEngine())
                source.write_text("apple new evidence", encoding="utf-8")
                second = NativeIndex(str(source), config, FixtureEngine())
                with self.assertRaisesRegex(RuntimeError, "ready"):
                    first.search_structured("apple")
                row = second.search_structured("apple")["results"][0]
                self.assertEqual(row["index_id"], second.build_id)
                self.assertEqual(row["text"], "apple new evidence")

    def test_explicit_persistence_restart_and_changed_source(self):
        from services.retrieval.native import NativeIndex
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            source.write_text("apple orchard\n\nbanana market", encoding="utf-8")
            engine = FixtureEngine()
            config = {"device": "CPU", "embedding_model_path": "fixture",
                      "persistence": {"persistence": "collection", "collection_name": "notes"}}
            Path(directory, "store").mkdir()
            with patch.dict("os.environ", {"COMFYUI_LLMCLIENT_RETRIEVAL_DIR": str(Path(directory, "store"))}):
                first = NativeIndex(str(source), config, engine)
                result = first.search_structured("apple", 2)
                self.assertTrue(result["index_ready"])
                self.assertIn("apple", result["results"][0]["text"])
                calls = len(engine.calls)
                resumed = NativeIndex(None, config, engine)
                self.assertEqual(resumed.build_id, first.build_id)
                self.assertEqual(len(engine.calls), calls)
                source.write_text("apple orchard revised", encoding="utf-8")
                changed = NativeIndex(str(source), config, engine)
                self.assertNotEqual(changed.build_id, first.build_id)
                self.assertEqual(changed.search_structured("apple")["results"][0]["text"],
                                 "apple orchard revised")

    def test_ephemeral_lexical_has_no_embedding_dependency_or_disk_storage(self):
        from services.retrieval.native import NativeIndex
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.md")
            source.write_text("# Orchard\n\napple and pear", encoding="utf-8")
            destination = Path(directory, "must-not-exist")
            engine = FixtureEngine()
            with patch.dict("os.environ", {"COMFYUI_LLMCLIENT_RETRIEVAL_DIR": str(destination)}):
                index = NativeIndex(str(source), {"retrieval": "lexical", "device": "CPU"}, engine)
                try:
                    rows = index.search_structured("pear", 5)
                    self.assertIn("pear", rows["results"][0]["text"])
                    self.assertEqual(engine.calls, [])
                    self.assertFalse(destination.exists())
                finally:
                    index._store.close()

    def test_output_budget_selects_whole_original_passages(self):
        from services.retrieval.native import NativeIndex
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            text = ("apple sentence. " * 80) + "\n\n" + ("banana sentence. " * 80)
            source.write_text(text, encoding="utf-8")
            text = source.read_bytes().decode("utf-8-sig")
            index = NativeIndex(str(source), {"retrieval": "lexical", "device": "CPU",
                                "chunk_size": 200, "chunk_overlap": 20,
                                "context_bytes": 256, "neighbor_count": 3}, FixtureEngine())
            try:
                result = index.search_structured("sentence", 3)
                self.assertLessEqual(len(result["results"]), 3)
                self.assertLessEqual(sum(len(row["text"].encode()) for row in result["results"]), 256)
                for row in result["results"]:
                    self.assertEqual(text[row["start"]:row["end"]], row["text"])
            finally:
                index._store.close()
