"""Native mixed-media entry point with real disposable media and fake inference."""
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

from services.retrieval import native, native_media
from services.retrieval.storage import RetrievalStore
from services.retrieval.multimodal import MultimodalService
from tests.test_retrieval_multimodal import FakeEngine, png, wav


class NativeMediaTests(unittest.TestCase):
    def test_persistent_replacement_at_asset_quota_is_atomic(self):
        registry = types.SimpleNamespace(refresh=lambda: None)
        engine = types.SimpleNamespace(registry=registry, runtime=None)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "media"
            sources.mkdir()
            original = sources / "A.png"
            original.write_bytes(png())
            database = root / "retrieval.sqlite3"
            config = {"device": "CPU", "retrieval": "lexical",
                      "persistence": {"persistence": "collection", "collection_name": "replacement"},
                      "media_sources": {"source_path": str(sources), "annotation": ""}}
            with (patch.object(native_media, "embedding_engine", return_value=engine),
                  patch.object(native_media, "MediaEmbeddingEngine", return_value=FakeEngine()),
                  patch.object(native_media, "storage_path", return_value=database),
                  patch.object(native_media, "load_settings", return_value={"media": {"assets": 1}})):
                first = native_media.load_native_media_index(None, config)
                original.unlink()
                replacement = sources / "B.png"
                replacement.write_bytes(png())
                with patch.object(FakeEngine, "embed", side_effect=RuntimeError("inference failure")):
                    with self.assertRaisesRegex(RuntimeError, "inference failure"):
                        native_media.load_native_media_index(None, config)
                store = RetrievalStore(database)
                self.assertEqual([r["id"] for r in store.db.execute("SELECT id FROM retrieval_media_assets")],
                                 first.asset_ids)
                store.close()
                updated = native_media.load_native_media_index(None, config)
                self.assertNotEqual(first.asset_ids, updated.asset_ids)
                self.assertEqual(len(updated.search_structured("red")["media"]), 1)
                store = RetrievalStore(database)
                self.assertEqual(store.source_usage(native._NATIVE_OWNER)[0], 1)
                store.close()

    def test_persistent_reopen_preserves_media_documents_and_removes_absent_sources(self):
        registry = types.SimpleNamespace(refresh=lambda: None)
        engine = types.SimpleNamespace(registry=registry, runtime=None, embed=Mock(
            side_effect=AssertionError("lexical embedding")))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "media"
            sources.mkdir()
            (sources / "picture.png").write_bytes(png())
            audio = sources / "speech.wav"
            audio.write_bytes(wav())
            document = root / "notes.txt"
            document.write_text("original reference", encoding="utf-8")
            database = root / "retrieval.sqlite3"
            config = {"device": "CPU", "retrieval": "lexical",
                      "persistence": {"persistence": "collection", "collection_name": "mixed"},
                      "media_sources": {"source_path": str(sources), "annotation": "red picture"},
                      "visual_model": "clip", "audio_model": "clap"}
            with (patch.object(native_media, "embedding_engine", return_value=engine),
                  patch.object(native, "embedding_engine", return_value=engine),
                  patch.object(native_media, "MediaEmbeddingEngine", return_value=FakeEngine()),
                  patch.object(native, "storage_path", return_value=database),
                  patch.object(native_media, "storage_path", return_value=database)):
                first = native_media.load_native_media_index(str(document), config)
                store = RetrievalStore(database)
                service = MultimodalService(store, FakeEngine())
                audio_id = next(row["id"] for row in store.db.execute(
                    "SELECT id FROM retrieval_media_assets WHERE kind='audio'"))
                manifest = service.transcribe(native._NATIVE_OWNER, first.collection_id, audio_id, "whisper")
                transcript_id = manifest["derivatives"][-1]["document_id"]
                preserved = store.media_document_ids(native._NATIVE_OWNER, first.collection_id)
                self.assertEqual(len(preserved), 3)
                store.close()
                reopened = native_media.load_native_media_index(str(document), config)
                store = RetrievalStore(database)
                self.assertEqual(preserved, store.media_document_ids(native._NATIVE_OWNER, first.collection_id))
                self.assertTrue(preserved <= {row["id"] for row in store.list_documents(
                    native._NATIVE_OWNER, first.collection_id)})
                store.close()
                self.assertTrue(reopened.search_structured("red picture")["results"])
                self.assertTrue(reopened.search_structured("hello")["results"])
                audio.unlink()
                selected = native_media.load_native_media_index(str(document), config)
                self.assertEqual({row["kind"] for row in selected.search_structured("red")["media"]}, {"image"})
                store = RetrievalStore(database)
                self.assertIsNone(store.db.execute("SELECT 1 FROM documents WHERE id=?", (transcript_id,)).fetchone())
                self.assertIsNone(store.db.execute("SELECT 1 FROM retrieval_media_assets WHERE id=?", (audio_id,)).fetchone())
                self.assertFalse(selected.search_structured("hello")["results"])
                store.close()

    def test_mixed_native_retrieval_and_ephemeral_reuse_without_disk_database(self):
        registry = types.SimpleNamespace(refresh=lambda: None)
        engine = types.SimpleNamespace(registry=registry, runtime=None, embed=Mock(
            side_effect=AssertionError("Lexical document search must not embed text.")))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            media = root / "media"
            media.mkdir()
            (media / "picture.png").write_bytes(png())
            (media / "speech.wav").write_bytes(wav())
            document = root / "notes.txt"
            document.write_text("red picture annotation", encoding="utf-8")
            config = {"device": "CPU", "retrieval": "lexical",
                      "media_sources": {"source_path": str(media), "annotation": "red picture"},
                      "visual_model": "clip", "audio_model": "clap"}
            with (patch.object(native_media, "embedding_engine", return_value=engine),
                  patch.object(native, "embedding_engine", return_value=engine),
                  patch.object(native_media, "MediaEmbeddingEngine", return_value=FakeEngine()),
                  patch.object(native_media, "storage_path", side_effect=AssertionError("persistent write"))):
                native_media._CACHE.clear()
                index = native_media.load_native_media_index(str(document), config)
                self.assertIs(index, native_media.load_native_media_index(str(document), config))
                result = index.search_structured("red picture")
                self.assertTrue(result["results"])
                self.assertEqual({r["kind"] for r in result["media"]}, {"image", "audio"})
                self.assertFalse(list(root.rglob("*.sqlite3")))
                statements = []
                index._store.db.set_trace_callback(statements.append)
                index.search_structured("red picture")
                self.assertFalse([s for s in statements if s.lstrip().upper().startswith(
                    ("INSERT", "UPDATE", "DELETE", "CREATE", "ALTER", "REPLACE"))])
                native_media._CACHE.clear()
                index._store.close()

    def test_media_source_fingerprint_rejects_invalid_and_detects_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            path.write_bytes(png())
            before = native_media.source_fingerprint(str(path))
            path.write_bytes(b"changed")
            self.assertNotEqual(before, native_media.source_fingerprint(str(path)))
            with self.assertRaises(ValueError):
                native_media.source_fingerprint(str(Path(directory) / "missing"))
