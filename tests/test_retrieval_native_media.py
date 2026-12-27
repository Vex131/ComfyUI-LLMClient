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
    def test_native_bytes_use_shared_index_deduplicate_and_enforce_limits(self):
        registry = types.SimpleNamespace(refresh=lambda: None)
        engine = types.SimpleNamespace(registry=registry, runtime=None)
        source = {"kind": "image", "data": png(), "name": "native.png",
                  "source_revision": "original-revision", "start": 0, "end": 1,
                  "extraction_method": "native_pcm"}
        config = native_media.attach_native_media(
            {"device": "CPU", "retrieval": "lexical", "visual_model": "clip"},
            [source, source])
        self.assertEqual(len(config["media_sources"]["items"]), 1)
        with (patch.object(native_media, "embedding_engine", return_value=engine),
              patch.object(native_media, "MediaEmbeddingEngine", return_value=FakeEngine()),
              patch.object(native_media, "storage_path", side_effect=AssertionError("persistent write"))):
            index = native_media.load_native_media_index(None, config)
            self.assertEqual(len(index.asset_ids), 1)
            self.assertEqual(len(index.search_structured("red")["media"]), 1)
        with self.assertRaisesRegex(ValueError, "ephemeral"):
            native_media.attach_native_media({"persistence": "automatic"}, [source])
        with patch.object(native_media, "load_settings", return_value={"media": {"source_bytes": 1}}):
            with self.assertRaisesRegex(ValueError, "oversized"):
                native_media.attach_native_media({}, [source])

    def test_files_intake_mixed_and_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "note.txt").write_text("hello", encoding="utf-8")
            (root / "picture.png").write_bytes(png())
            legacy = {"source_path": str(root / "picture.png"), "annotation": "caption"}
            path, config = native_media.split_file_sources(
                {"file_path": str(root)}, {"media_sources": legacy, "native_modalities": ["image"]})
            self.assertIsNone(path)  # Documents are direct context in image-only RAG.
            self.assertEqual(config["media_sources"]["annotation"], "caption")
            self.assertEqual(len(native_media._descriptor_sources(config["media_sources"])), 1)
            self.assertEqual(native_media.split_file_sources(
                {"file_path": str(root / "picture.png")}, {"native_modalities": ["image"]})[0], None)
            path, text_config = native_media.split_file_sources(
                {"file_path": str(root)}, {"native_modalities": ["document"]})
            self.assertEqual(path, str(root))
            self.assertNotIn("media_sources", text_config)
            before = native_media.file_sources_fingerprint(str(root))
            (root / "picture.png").write_bytes(png() + b"changed")
            after = native_media.file_sources_fingerprint(str(root))
            self.assertNotEqual(before, after)
            self.assertNotIsInstance(native_media.file_sources_fingerprint(str(root / "picture.png")), float)
            (root / "unknown.xyz").write_bytes(b"x")
            path, text_config = native_media.split_file_sources({"file_path": str(root)}, {})
            self.assertEqual(path, str(root))
            self.assertNotIn("media_sources", text_config)

    def test_legacy_descriptor_filters_only_explicitly_configured_modalities(self):
        registry = types.SimpleNamespace(refresh=lambda: None)
        engine = types.SimpleNamespace(registry=registry, runtime=None)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "picture.png").write_bytes(png())
            (root / "unconfigured.wav").write_bytes(b"must not decode or embed")
            descriptor = {"source_path": str(root), "annotation": "historical annotation"}
            config = {"device": "CPU", "retrieval": "lexical", "native_modalities": ["image"],
                      "visual_model": "clip", "audio_model": "clap", "media_sources": descriptor}
            with patch.object(native_media, "embedding_engine", return_value=engine), \
                    patch.object(native_media, "MediaEmbeddingEngine", return_value=FakeEngine()):
                index = native_media.NativeMediaIndex(None, config)
                try:
                    self.assertEqual(index.kinds, {"image"})
                    self.assertEqual(len(index.asset_ids), 1)
                    self.assertEqual(index.config["media_sources"]["annotation"], "historical annotation")
                finally:
                    index._connection_owner.close()
            # Without an explicit modality marker historical all-media meaning remains.
            self.assertEqual(len(native_media._descriptor_sources(descriptor)), 2)

    def test_discovered_media_revision_fences_pre_ingestion_and_mid_read_changes(self):
        registry = types.SimpleNamespace(refresh=lambda: None)
        engine = types.SimpleNamespace(registry=registry, runtime=None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "picture.png")
            path.write_bytes(png())
            _, config = native_media.split_file_sources(
                {"file_path": directory}, {"device": "CPU", "retrieval": "lexical",
                                          "native_modalities": ["image"], "visual_model": "clip"})
            path.write_bytes(png() + b"changed")
            with self.assertRaisesRegex(ValueError, "changed after discovery"):
                native_media.load_native_media_index(None, config)
            _, config = native_media.split_file_sources(
                {"file_path": directory}, {"device": "CPU", "retrieval": "lexical",
                                          "native_modalities": ["image"], "visual_model": "clip"})
            real = native_media.MultimodalService.ingest_local
            def changing(service, *args):
                result = real(service, *args)
                path.write_bytes(png() + b"later replacement")
                return result
            with patch.object(native_media, "embedding_engine", return_value=engine), \
                    patch.object(native_media, "MediaEmbeddingEngine", return_value=FakeEngine()), \
                    patch.object(native_media.MultimodalService, "ingest_local", new=changing):
                with self.assertRaisesRegex(ValueError, "changed during ingestion"):
                    native_media.NativeMediaIndex(None, config)

    def test_modality_filter_preserves_retained_other_assets_and_annotations(self):
        registry = types.SimpleNamespace(refresh=lambda: None)
        engine = types.SimpleNamespace(registry=registry, runtime=None)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "media"
            sources.mkdir()
            (sources / "picture.png").write_bytes(png())
            (sources / "speech.wav").write_bytes(wav())
            database = root / "retained.sqlite3"
            config = {"device": "CPU", "retrieval": "lexical",
                      "persistence": {"persistence": "collection", "collection_name": "retained"},
                      "media_sources": {"source_path": str(sources), "annotation": "preserve original annotation"},
                      "visual_model": "clip", "audio_model": "clap"}
            with patch.object(native_media, "embedding_engine", return_value=engine), \
                    patch.object(native, "embedding_engine", return_value=engine), \
                    patch.object(native_media, "MediaEmbeddingEngine", return_value=FakeEngine()), \
                    patch.object(native_media, "storage_path", return_value=database):
                native_media.NativeMediaIndex(None, config)
                store = RetrievalStore(database)
                try:
                    before = [tuple(row) for row in store.db.execute(
                        "SELECT id,document_id,manifest FROM retrieval_media_assets WHERE kind='audio'")]
                    self.assertEqual(len(before), 1)
                finally:
                    store.close()
                text_filtered = native_media.NativeMediaIndex(
                    None, dict(config, native_modalities=["document", "image"]))
                result = text_filtered.search_structured("preserve original annotation", intent="text")
                self.assertTrue(result["results"])
                self.assertNotIn(before[0][1], {hit["document_id"] for hit in result["results"]})
                self.assertEqual(len(result["results"]), 1)
                filtered = native_media.NativeMediaIndex(None, dict(config, native_modalities=["image"]))
                self.assertEqual(filtered.kinds, {"image"})
                self.assertIsNone(filtered.text)
                store = RetrievalStore(database)
                try:
                    after = [tuple(row) for row in store.db.execute(
                        "SELECT id,document_id,manifest FROM retrieval_media_assets WHERE kind='audio'")]
                    self.assertEqual(after, before)
                    self.assertIsNotNone(store.db.execute(
                        "SELECT id FROM documents WHERE id=?", (before[0][1],)).fetchone())
                finally:
                    store.close()

    def test_native_audio_provenance_and_cross_deduplication(self):
        registry = types.SimpleNamespace(refresh=lambda: None)
        engine = types.SimpleNamespace(registry=registry, runtime=None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            data = wav()
            path.write_bytes(data)
            config = native_media.attach_native_media(
                {"device": "CPU", "retrieval": "lexical", "audio_model": "clap",
                 "media_sources": {"source_path": str(path), "annotation": ""}},
                [{"kind": "audio", "data": data, "source_revision": "original",
                  "original_video_identity": "video-original", "start": 12.0,
                  "end": 13.0, "extraction_method": "video_audio_track"}])
            with (patch.object(native_media, "embedding_engine", return_value=engine),
                  patch.object(native_media, "MediaEmbeddingEngine", return_value=FakeEngine())):
                index = native_media.load_native_media_index(None, config)
                self.assertEqual(len(index.asset_ids), 1)
                row = index.search_structured("speech", intent="audio")["media"][0]
                self.assertEqual(row["native_provenance"][0]["source_revision"], "original")
                self.assertEqual(row["original_segments"][0]["start"], 12.0)
                reference = {"collection_id": index.collection_id, "asset_id": index.asset_ids[0],
                             "kind": "audio", "source_revision": row["source_revision"],
                             "matches": row["matches"]}
                manifest = index.resolve_media_evidence(reference)["manifest"]
                self.assertEqual(manifest["native_provenance"][0]["original_video_identity"], "video-original")

    def test_native_image_and_bounded_video_preparation(self):
        import numpy as np
        from services import video, video_content
        images = native_media.native_image_sources(np.zeros((1, 2, 2, 3), dtype=np.float32))
        self.assertEqual(images[0]["kind"], "image")
        self.assertTrue(images[0]["data"].startswith(b"\x89PNG"))
        frame = types.SimpleNamespace(timestamp=2.5, png_bytes=png())
        prepared = types.SimpleNamespace(frames=[frame])
        with (patch.object(video, "prepare_video", return_value=prepared) as sample,
              patch.object(video_content, "source_identity", return_value="video-revision"),
              patch.object(native_media, "load_settings", return_value={"media": {"video_frames": 3}})):
            records = native_media.native_video_sources(object(), {"fixture": True})
        self.assertEqual(sample.call_args.kwargs["available_frames"], 3)
        self.assertEqual(records[0]["start"], 2.5)
        self.assertEqual(records[0]["original_video_identity"], "video-revision")
        config = native_media.attach_native_media(
            {"device": "CPU", "retrieval": "lexical", "visual_model": "clip"}, records)
        registry = types.SimpleNamespace(refresh=lambda: None)
        engine = types.SimpleNamespace(registry=registry, runtime=None)
        with (patch.object(native_media, "embedding_engine", return_value=engine),
              patch.object(native_media, "MediaEmbeddingEngine", return_value=FakeEngine())):
            index = native_media.load_native_media_index(None, config)
            result = index.search_structured("red", intent="video")
            hit = result["media"][0]
            self.assertEqual((hit["kind"], hit["logical_modality"]), ("image", "video"))
            self.assertEqual(result["evidence"][0]["evidence_type"], "sampled_video_frame")
            self.assertEqual(result["evidence"][0]["modality"], "video")
            resolved = index.resolve_media_evidence(hit)
            self.assertEqual(resolved["manifest"]["native_provenance"][0]["start"], 2.5)
            self.assertTrue(resolved["data"].startswith(b"\x89PNG"))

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
