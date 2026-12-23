import importlib.util
import pathlib
import sqlite3
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch


ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("retrieval_test_package", ROOT / "services" / "retrieval" / "__init__.py",
                                               submodule_search_locations=[str(ROOT / "services" / "retrieval")])
retrieval = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = retrieval
spec.loader.exec_module(retrieval)


def embed(model, texts, **kwargs):
    return {"data": [{"embedding": [float(len(t)), float(t.count("apple") + 1)]} for t in texts]}


class RetrievalTests(unittest.TestCase):
    def test_chunk_preparation_renews_lease_and_checks_cancel(self):
        from retrieval_test_package import indexing
        clock = [1000.]
        def slow_counter(text):
            clock[0] += .02
            return len(text.split())
        with patch.object(indexing.time, "time", side_effect=lambda: clock[0]), \
                patch.object(indexing.time, "monotonic", side_effect=lambda: clock[0]):
            retrieval.build_index(self.store, "alice", self.collection, embed, "model",
                                  slow_counter, max_tokens=2, lease_seconds=.1)
        self.assertGreater(clock[0], 1000.1)
        self.assertIsNotNone(self.store.get_collection("alice", self.collection)["active_build"])
        self.store.put_document("alice", self.collection, "new", ["more apple content"])
        cancel = threading.Event()
        calls = []
        def cancelling_counter(text):
            calls.append(text)
            cancel.set()
            return len(text.split())
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            retrieval.build_index(self.store, "alice", self.collection, embed, "model",
                                  cancelling_counter, max_tokens=2, cancel=cancel)
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.store.list_builds("alice", self.collection)[0]["state"], "cancelled")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = pathlib.Path(self.tmp.name) / "index.db"
        self.store = retrieval.RetrievalStore(self.path)
        self.collection = self.store.create_collection("alice", "one")
        self.doc = self.store.put_document("alice", self.collection, "a.txt",
                                           [{"page": 7, "text": "apple red\n\npear green"}])

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def build(self, **kwargs):
        return retrieval.build_index(self.store, "alice", self.collection, embed, "model",
                                     lambda s: len(s.split()), max_tokens=2, **kwargs)

    def test_persistence_search_and_isolation(self):
        self.build()
        result = retrieval.search(self.store, "alice", self.collection, "apple", mode="hybrid",
                                  embed=embed, model="model", neighbors=1, limit=1)
        self.assertEqual(result[0]["page"], 7)
        self.assertIn("apple", result[0]["text"])
        self.assertTrue(result[0]["neighbors"])
        self.assertEqual(retrieval.search(self.store, "alice", self.collection, "apple",
                                          mode="lexical", source="other"), [])
        with self.assertRaises(KeyError):
            retrieval.search(self.store, "bob", self.collection, "apple", mode="lexical")
        self.store.close()
        self.store = retrieval.RetrievalStore(self.path)
        self.assertTrue(retrieval.search(self.store, "alice", self.collection, "apple", mode="lexical"))

    def test_interruption_resume_and_stale_revision(self):
        calls = []
        def interrupted(model, texts, **kwargs):
            calls.append(texts)
            if len(calls) == 2:
                raise RuntimeError("interrupted")
            return embed(model, texts, **kwargs)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            retrieval.build_index(self.store, "alice", self.collection, interrupted, "model",
                                  lambda s: len(s.split()), max_tokens=2, batch_size=1)
        failed = self.store.list_builds("alice", self.collection)[0]
        self.assertEqual(failed["state"], "failed")
        self.assertEqual(failed["error"], "build_failed")
        self.assertGreater(failed["checkpoint"], 0)
        self.build(batch_size=1)
        self.assertTrue(retrieval.search(self.store, "alice", self.collection, "apple", mode="lexical"))
        def mutate(model, texts, **kwargs):
            self.store.put_document("alice", self.collection, "new", ["changed"], self.doc)
            return embed(model, texts, **kwargs)
        self.store.put_document("alice", self.collection, "a", ["different apple"], self.doc)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            retrieval.build_index(self.store, "alice", self.collection, mutate, "model",
                                  lambda s: len(s.split()), max_tokens=2)
        with self.assertRaisesRegex(RuntimeError, "current"):
            retrieval.search(self.store, "alice", self.collection, "apple", mode="lexical")

    def test_quota_and_corrupt_vectors(self):
        self.store.quotas["documents"] = 1
        with self.assertRaisesRegex(ValueError, "quota"):
            self.store.put_document("alice", self.collection, "b", ["other"])
        self.build()
        self.store.db.execute("UPDATE chunks SET vector=x'00' WHERE ordinal=0")
        with self.assertRaisesRegex(ValueError, "corrupt"):
            retrieval.search(self.store, "alice", self.collection, "apple", mode="semantic",
                             embed=embed, model="model")

    def test_strict_chunking_provenance(self):
        text = "# Title\n\nlongword\n\nhello world"
        chunks = retrieval.chunk_document([{"page": 4, "text": text}], len, 5, 1)
        self.assertTrue(chunks)
        for item in chunks:
            self.assertLessEqual(len(item["text"]), 5)
            self.assertEqual(item["text"], text[item["start"]:item["end"]])
            self.assertEqual(item["page"], 4)

    def test_revision_reuse_and_changed_query_model(self):
        calls = []
        def versioned(model, texts, **kwargs):
            calls.append(list(texts))
            return dict(embed(model, texts, **kwargs), identity="v1")
        options = dict(max_tokens=2, model_revision="v1")
        retrieval.build_index(self.store, "alice", self.collection, versioned, "model",
                              lambda s: len(s.split()), **options)
        calls.clear()
        retrieval.build_index(self.store, "alice", self.collection, versioned, "model",
                              lambda s: len(s.split()), **options)
        self.assertEqual(calls, [])
        self.store.put_document("alice", self.collection, "new", ["new pears"])
        retrieval.build_index(self.store, "alice", self.collection, versioned, "model",
                              lambda s: len(s.split()), **options)
        self.assertTrue(calls)
        self.assertTrue(all("apple" not in t for batch in calls for t in batch))
        def changed(model, texts, **kwargs):
            return dict(embed(model, texts, **kwargs), identity="v2")
        with self.assertRaisesRegex(ValueError, "revision"):
            retrieval.search(self.store, "alice", self.collection, "apple", mode="semantic",
                             embed=changed, model="model")

    def test_stolen_lease_cannot_commit(self):
        def stolen(model, texts, **kwargs):
            other = retrieval.RetrievalStore(self.path)
            try:
                other.db.execute("UPDATE builds SET lease='new-owner'")
            finally:
                other.close()
            return embed(model, texts, **kwargs)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            retrieval.build_index(self.store, "alice", self.collection, stolen, "model",
                                  lambda s: len(s.split()), max_tokens=2)
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM chunks").fetchone()[0], 0)

    def test_noop_document_update_and_scoped_cleanup(self):
        before = self.store.get_collection("alice", self.collection)["revision"]
        original = self.store.get_document("alice", self.collection, self.doc)
        self.store.put_document("alice", self.collection, original["source"], original["pages"], self.doc)
        self.assertEqual(self.store.get_collection("alice", self.collection)["revision"], before)
        self.assertEqual(self.store.get_document("alice", self.collection, self.doc)["revision"], 1)
        with self.assertRaises(KeyError):
            self.store.cleanup_builds("bob", self.collection)

    def test_invalid_vectors_indices_and_query(self):
        from retrieval_test_package.indexing import _pack, _vectors
        for value in ([0, 0], ["1", 2], [True, 2], [float("nan")]):
            with self.assertRaises(ValueError):
                _pack(value)
        with self.assertRaisesRegex(ValueError, "indices"):
            _vectors({"data": [{"index": 0, "embedding": [1]}, {"index": 0, "embedding": [2]}]}, 2)
        self.assertEqual(_vectors({"data": [{"index": 1, "embedding": [2]}, {"index": 0, "embedding": [1]}]}, 2), [[1], [2]])
        self.build()
        self.store.db.execute("UPDATE chunks SET vector=zeroblob(dimensions*4)")
        with self.assertRaisesRegex(ValueError, "corrupt"):
            retrieval.search(self.store, "alice", self.collection, "apple", mode="semantic", embed=embed, model="model")

    def test_context_scoring_phrase_and_neighbor_boundaries(self):
        self.store.put_document("alice", self.collection, "a", [
            {"page": 1, "text": "# One\napple red words.\n\napple blue words.\n# Two\napple green"},
            {"page": 2, "text": "apple another page"}], self.doc)
        retrieval.build_index(self.store, "alice", self.collection, embed, "model",
                              lambda s: len(s.split()), max_tokens=4, target_chars=20, overlap_chars=0)
        hits = retrieval.search(self.store, "alice", self.collection, "apple", mode="hybrid",
                                embed=embed, model="model", neighbors=5, limit=20,
                                context_bytes=100, passage_limit=3)
        self.assertTrue(hits)
        all_rows = [x for hit in hits for x in [hit] + hit["neighbors"]]
        self.assertLessEqual(len(all_rows), 3)
        self.assertLessEqual(sum(len(x["text"].encode()) for x in all_rows), 100)
        for hit in hits:
            self.assertIn("semantic_score", hit)
            self.assertIn("lexical_rank", hit)
            for neighbor in hit["neighbors"]:
                self.assertEqual((neighbor["page"], neighbor["section_id"]), (hit["page"], hit["section_id"]))
        phrases = retrieval.search(self.store, "alice", self.collection, "apple green",
                                   mode="lexical", exact_phrase=True)
        self.assertTrue(phrases)
        self.assertTrue(all("apple green" in h["text"] for h in phrases))
        self.assertEqual(retrieval.search(self.store, "alice", self.collection, "apple",
                         mode="semantic", embed=embed, model="model", relevance_threshold=1.0), [])

    def test_disk_cap_rolls_back_document(self):
        with tempfile.TemporaryDirectory() as directory:
            small = retrieval.RetrievalStore(pathlib.Path(directory) / "small.db", quotas={"disk_bytes": 512 * 1024})
            collection = small.create_collection("alice", "small")
            try:
                with self.assertRaises(sqlite3.OperationalError):
                    small.put_document("alice", collection, "huge", ["x" * (1024 * 1024)])
                self.assertEqual(small.list_documents("alice", collection), [])
                self.assertEqual(small.get_collection("alice", collection)["revision"], 0)
            finally:
                small.close()

    def test_cancel_and_live_build_exclusion(self):
        cancel = threading.Event()
        cancel.set()
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            self.build(cancel=cancel)
        status = self.store.list_builds("alice", self.collection)[0]
        self.assertEqual((status["state"], status["error"]), ("cancelled", "cancelled"))
        cancel.clear()
        blocked = []
        def competing(model, texts, **kwargs):
            other = retrieval.RetrievalStore(self.path)
            try:
                with self.assertRaisesRegex(RuntimeError, "leased"):
                    retrieval.build_index(other, "alice", self.collection, embed, "other-model",
                                          lambda s: len(s.split()), max_tokens=2)
                blocked.append(True)
            finally:
                other.close()
            return embed(model, texts, **kwargs)
        retrieval.build_index(self.store, "alice", self.collection, competing, "model",
                              lambda s: len(s.split()), max_tokens=2)
        self.assertTrue(blocked)

    def test_invalid_token_counts(self):
        for bad in (-1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "token count"):
                retrieval.chunk_document(["text"], lambda text: bad, 10)


if __name__ == "__main__":
    unittest.main()
