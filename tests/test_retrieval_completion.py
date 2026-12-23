"""Consolidated native retrieval regressions; inference is deterministic fake."""
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from services.retrieval import native, native_media
from tests.test_retrieval_multimodal import FakeEngine, png, wav
from services.retrieval.multimodal import MultimodalService
from services.retrieval.evidence import select_evidence
from services.retrieval.lexical_cache import _CACHE
from services.retrieval.storage import RetrievalStore
from services.retrieval.indexing import build_index
from services.retrieval.search import search


class CompletionTests(unittest.TestCase):
    def test_native_audio_handoff_is_scoped_bounded_and_explicitly_not_dispatched(self):
        engine = types.SimpleNamespace(registry=types.SimpleNamespace(refresh=lambda: None), runtime=None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            path.write_bytes(wav())
            config = {"retrieval": "lexical", "device": "CPU",
                      "media_sources": {"source_path": str(path), "annotation": ""}}
            with (patch.object(native_media, "embedding_engine", return_value=engine),
                  patch.object(native_media, "MediaEmbeddingEngine", return_value=FakeEngine())):
                index = native_media.NativeMediaIndex(None, config)
                try:
                    hit = index.search_structured("speech", 1)["media"][0]
                    segment = index.prepare_audio_evidence(hit)
                    self.assertEqual(segment["source_revision"], hit["source_revision"])
                    self.assertAlmostEqual(segment["end"], 0.1)
                    self.assertEqual(segment["native_provider_dispatch"], "unsupported")
                    self.assertLessEqual(len(segment["samples"]), 4800)
                    forged = dict(hit, matches=[dict(hit["matches"][0], timestamp=10.0)])
                    with self.assertRaises(ValueError):
                        index.prepare_audio_evidence(forged)
                finally:
                    index._store.close()

    def test_native_collection_above_public_asset_filter_limit_searches(self):
        engine = types.SimpleNamespace(
            registry=types.SimpleNamespace(refresh=lambda: None), runtime=None)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for number in range(101):
                (root / f"{number}.png").write_bytes(png())
            config = {"retrieval": "lexical", "device": "CPU",
                      "media_sources": {"source_path": str(root), "annotation": ""}}
            with (patch.object(native_media, "embedding_engine", return_value=engine),
                  patch.object(native_media, "MediaEmbeddingEngine", return_value=FakeEngine()),
                  patch.object(native_media, "load_settings", return_value={"media": {"assets": 110}})):
                index = native_media.NativeMediaIndex(None, config)
                try:
                    result = index.search_structured("red", 1)
                    self.assertEqual(len(result["media"]), 1)
                finally:
                    index._store.close()

    def test_operator_media_budgets_may_exceed_conservative_defaults(self):
        store = RetrievalStore(":memory:")
        try:
            service = MultimodalService(store, FakeEngine(), {
                "source_bytes": 128 * 1024**2, "duration_seconds": 3600,
                "video_frames": 128, "derivative_bytes": 64 * 1024**2})
            self.assertEqual(service.limits["duration_seconds"], 3600)
            with self.assertRaises(ValueError):
                MultimodalService(store, FakeEngine(), {"duration_seconds": -1})
        finally:
            store.close()

    def test_metadata_native_fingerprint_does_not_read_unchanged_source_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            path.write_bytes(png())
            with (patch.object(native_media, "load_settings", return_value={"media": {"source_policy": "metadata"}}),
                  patch.object(native_media, "source_bytes", side_effect=AssertionError("eager source read"))):
                before = native_media.source_fingerprint(str(path))
                self.assertEqual(before, native_media.source_fingerprint(str(path)))
                path.write_bytes(b"changed")
                self.assertNotEqual(before, native_media.source_fingerprint(str(path)))

    def test_query_settings_reuse_index_but_do_not_mutate_prior_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.txt"
            path.write_text("red fox")
            config = {"retrieval": "lexical", "device": "CPU"}
            native._INDEX_CACHE.clear()
            try:
                first = native.load_native_index(str(path), config)
                second = native.load_native_index(str(path), dict(config, top_k=2, context_bytes=2000))
                self.assertIs(first._store, second._store)
                self.assertEqual(first.config["top_k"], 5)
                self.assertEqual(second.config["top_k"], 2)
                self.assertEqual(first.build_id, second.build_id)
                self.assertNotEqual(native.index_config_identity(config),
                                    native.index_config_identity(dict(config, chunk_size=900)))
            finally:
                native._INDEX_CACHE.clear()
                first._store.close()

    def test_shared_selection_is_deterministic_and_bounded(self):
        texts = [{"id": i, "passage_id": str(i), "document_id": "doc",
                  "text": "red fox " * 20} for i in range(6)]
        media = [{"asset_id": str(i), "kind": "image", "source_revision": "v1",
                  "matches": [], "score": 99999} for i in range(6)]
        arguments = dict(collection_id="collection", limit=4, context_bytes=3000)
        first = select_evidence(texts, media, **arguments)
        self.assertEqual(first, select_evidence(texts, media, **arguments))
        self.assertLessEqual(len(first["evidence"]), 4)
        self.assertTrue(first["results"])
        self.assertTrue(first["media"])
        import json
        self.assertLessEqual(len(json.dumps(first, ensure_ascii=False).encode("utf-8")), 3000)
        self.assertGreater(first["selection"]["omitted"], 0)

    def test_primary_text_precedes_neighbor_despite_channel_rank(self):
        rows = [{"id": 0, "text": "neighbor", "expanded": True},
                {"id": 1, "text": "primary"}]
        result = select_evidence(rows, [], collection_id="c", limit=1)
        self.assertEqual(result["results"][0]["text"], "primary")

    def test_image_annotation_groups_support_without_discarding_either(self):
        text = {"id": 1, "text": "red fox", "provenance": {
            "asset_id": "image", "source_revision": "v1", "modality": "image",
            "derivative_type": "human_annotation", "generated": False}}
        image = {"asset_id": "image", "kind": "image", "source_revision": "v1", "matches": []}
        output = select_evidence([text], [image], collection_id="c", limit=1)
        self.assertEqual(len(output["evidence"]), 1)
        self.assertEqual(len(output["results"]), 1)
        self.assertEqual(len(output["media"]), 1)
        self.assertEqual(output["evidence"][0]["modality"], "image")
        self.assertEqual(output["evidence"][0]["supporting_evidence"][0]["modality"], "text")

    def test_lexical_cache_reuses_only_same_database_owner_collection_build(self):
        _CACHE.clear()
        store = RetrievalStore(":memory:")
        try:
            collection = store.create_collection("alice", "test")
            store.put_document("alice", collection, "notes", ["red fox"])
            def embed(model, values, **kwargs):
                return {"identity": "fixture", "data": [{"embedding": [1.0]} for _ in values]}
            build_index(store, "alice", collection, embed, "fixture", len, model_revision="fixture")
            calls = []
            store.db.set_trace_callback(calls.append)
            first = search(store, "alice", collection, "fox", mode="lexical")
            self.assertEqual(len(_CACHE._items), 1)
            connection = next(iter(_CACHE._items.values()))[0]
            self.assertEqual(first, search(store, "alice", collection, "fox", mode="lexical"))
            self.assertIs(next(iter(_CACHE._items.values()))[0], connection)
            self.assertFalse([sql for sql in calls if sql.lstrip().upper().startswith(
                ("INSERT", "DELETE", "UPDATE", "CREATE", "ALTER", "REPLACE"))])
            with self.assertRaises(KeyError):
                search(store, "bob", collection, "fox", mode="lexical")
        finally:
            _CACHE.clear()
            store.close()

    def test_media_only_annotation_uses_shared_text_index(self):
        engine = types.SimpleNamespace(
            registry=types.SimpleNamespace(refresh=lambda: None), runtime=None,
            embed=Mock(side_effect=AssertionError("lexical inference")))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            path.write_bytes(png())
            config = {"retrieval": "lexical", "device": "CPU",
                      "media_sources": {"source_path": str(path), "annotation": "red fox"}}
            with (patch.object(native_media, "embedding_engine", return_value=engine),
                  patch.object(native_media, "MediaEmbeddingEngine", return_value=FakeEngine())):
                index = native_media.NativeMediaIndex(None, config)
                try:
                    result = index.search_structured("red fox")
                    self.assertTrue(result["results"])
                    self.assertEqual(result["results"][0]["provenance"]["derivative_type"],
                                     "human_annotation")
                    reference = result["media"][0]
                    self.assertEqual(index.resolve_media_evidence(reference)["data"], png())
                    for field, value in (("collection_id", "other"), ("asset_id", "other"),
                                         ("source_revision", "old")):
                        with self.assertRaises(ValueError):
                            index.resolve_media_evidence(dict(reference, **{field: value}))
                    path.write_bytes(b"changed")
                    with self.assertRaisesRegex(ValueError, "changed"):
                        index.resolve_media_evidence(reference)
                finally:
                    index._store.close()

    def test_changed_media_annotation_rejected_without_hiding_unrelated_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            path.write_bytes(png())
            store = RetrievalStore(":memory:")
            try:
                collection = store.create_collection("alice", "sources")
                service = MultimodalService(store, FakeEngine())
                service.ingest_local("alice", collection, path, "image", "red fox")
                store.put_document("alice", collection, "notes", ["red fox independent"])
                def embed(model, values, **kwargs):
                    return {"identity": "v1", "data": [{"embedding": [1.0]} for _ in values]}
                build_index(store, "alice", collection, embed, "fixture", len, model_revision="v1")
                self.assertEqual(len(search(store, "alice", collection, "red fox", mode="lexical")), 2)
                path.write_bytes(b"replacement")
                rows = search(store, "alice", collection, "red fox", mode="lexical", neighbors=1)
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["source"], "notes")
                path.unlink()
                self.assertEqual(len(search(store, "alice", collection, "fox", mode="lexical")), 1)
            finally:
                store.close()
