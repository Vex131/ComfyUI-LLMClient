"""Focused corrective fixtures: synthetic video/inference, real disposable SQLite."""
import json
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from services.retrieval.evidence import select_evidence
from services.retrieval.multimodal import MultimodalService
from services.retrieval.native_media import NativeMediaIndex
from services.retrieval.storage import RetrievalStore
from tests.test_retrieval_multimodal import FakeEngine, png, wav


class VideoBatchTests(unittest.TestCase):
    def test_long_audio_transcription_preflights_before_decode_or_inference(self):
        store = RetrievalStore(":memory:")
        try:
            collection = store.create_collection("owner", "audio")
            engine = FakeEngine()
            service = MultimodalService(store, engine, limits={"duration_seconds": 300})
            asset = service.ingest_bytes("owner", collection, wav(), "audio")
            manifest = service.manifest("owner", collection, asset["asset_id"])
            manifest["details"]["duration"] = 125.
            with store.transaction():
                store.db.execute("UPDATE retrieval_media_assets SET manifest=? WHERE id=?",
                                 (json.dumps(manifest), asset["asset_id"]))
            with (patch("services.retrieval.multimodal.media.audio",
                        side_effect=AssertionError("unnecessary decode")),
                  patch.object(engine, "transcribe", side_effect=AssertionError("unnecessary inference"))):
                with self.assertRaisesRegex(ValueError, "120 seconds"):
                    service.transcribe("owner", collection, asset["asset_id"], "whisper")
        finally:
            store.close()

    def run_index(self, count, *, failure=None, batch_size=16):
        with tempfile.TemporaryDirectory() as directory:
            store = RetrievalStore(Path(directory) / "db.sqlite")
            self.addCleanup(store.close)
            collection = store.create_collection("owner", "video")
            engine = FakeEngine()
            engine.max_batch_size = batch_size
            service = MultimodalService(store, engine, limits={"video_frames": count})
            frames = [(i * .25, png()) for i in range(count)]
            def video(data, limits, *, with_coverage=False):
                return (frames, float(count), {}) if with_coverage else (frames, float(count))
            calls = []
            cancel = threading.Event()
            original = engine.embed
            def embed(model, modality, inputs, **kwargs):
                self.assertLessEqual(len(inputs), batch_size)
                calls.append(len(inputs))
                result = original(model, modality, inputs, **kwargs)
                if len(calls) == 2:
                    if failure == "cancel":
                        cancel.set()
                    elif failure == "revision":
                        result["identity"] = "other"
                    elif failure == "dimensions":
                        result["dimensions"] = 3
                        result["vectors"] = [[1, 0, 0] for _ in inputs]
                    elif failure == "incomplete":
                        result["vectors"].pop()
                    elif failure == "exception":
                        raise RuntimeError("failed second batch")
                return result
            engine.embed = embed
            with patch("services.retrieval.multimodal.media.video", side_effect=video):
                asset = service.ingest_bytes("owner", collection, b"fixture-video", "video")
                if failure:
                    with self.assertRaises((ValueError, RuntimeError, InterruptedError)):
                        service.index("owner", collection, asset["asset_id"], "clip", cancel=cancel)
                    self.assertEqual(service.manifest("owner", collection, asset["asset_id"])["derivatives"], [])
                    self.assertEqual(store.db.execute("SELECT count(*) FROM retrieval_media_vectors").fetchone()[0], 0)
                else:
                    result = service.index("owner", collection, asset["asset_id"], "clip", cancel=cancel)
                    self.assertEqual(result["derivatives"][0]["timestamps"], [i * .25 for i in range(count)])
                    self.assertEqual(result["derivatives"][0]["count"], count)
                    self.assertEqual([r[0] for r in store.db.execute(
                        "SELECT timestamp FROM retrieval_media_vectors ORDER BY ordinal")],
                        [i * .25 for i in range(count)])
            store.close()
            return calls

    def test_bounded_batches_and_final_partial(self):
        for count, expected in ((1, [1]), (16, [16]), (17, [16, 1]),
                                (32, [16, 16]), (35, [16, 16, 3])):
            with self.subTest(count=count):
                self.assertEqual(self.run_index(count), expected)
        self.assertEqual(self.run_index(17, batch_size=4), [4, 4, 4, 4, 1])

    def test_failed_later_batches_never_publish(self):
        for failure in ("cancel", "revision", "dimensions", "incomplete", "exception"):
            with self.subTest(failure=failure):
                self.assertEqual(self.run_index(35, failure=failure), [16, 16])

    def test_failed_reindex_preserves_previously_published_vectors(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RetrievalStore(Path(directory) / "db.sqlite")
            try:
                collection = store.create_collection("owner", "video")
                engine = FakeEngine()
                service = MultimodalService(store, engine, limits={"video_frames": 17})
                frames = [(i * .25, png()) for i in range(17)]
                def video(data, limits, *, with_coverage=False):
                    return (frames, 5., {}) if with_coverage else (frames, 5.)
                with patch("services.retrieval.multimodal.media.video", side_effect=video):
                    asset = service.ingest_bytes("owner", collection, b"fixture", "video")
                    published = service.index("owner", collection, asset["asset_id"], "clip")
                    before = [tuple(row) for row in store.db.execute(
                        "SELECT * FROM retrieval_media_vectors ORDER BY ordinal")]
                    engine.embed = Mock(side_effect=[FakeEngine().embed(
                        "clip", "image", list(range(16))), RuntimeError("failed")])
                    with self.assertRaisesRegex(RuntimeError, "failed"):
                        service.index("owner", collection, asset["asset_id"], "clip", force=True)
                    self.assertEqual(service.manifest("owner", collection, asset["asset_id"]), published)
                    self.assertEqual([tuple(row) for row in store.db.execute(
                        "SELECT * FROM retrieval_media_vectors ORDER BY ordinal")], before)
            finally:
                store.close()


def image(asset="image", kind="image", stamp=0):
    return {"asset_id": asset, "kind": kind, "source_revision": "v1",
            "matches": [] if kind == "image" else [{"timestamp": stamp}]}


def caption(identifier, text):
    return {"id": identifier, "text": text, "provenance": {
        "asset_id": "image", "source_revision": "v1", "modality": "image",
        "derivative_type": "caption", "generated": True}}


class EvidenceBudgetTests(unittest.TestCase):
    def select(self, texts, media, **kwargs):
        return select_evidence(texts, media, collection_id="c", **kwargs)

    def test_oversized_annotation_does_not_drop_primary(self):
        result = self.select([caption(1, "large" * 10000)], [image()], context_bytes=1800)
        self.assertEqual(result["media"], [image()])
        self.assertFalse(result["results"])
        self.assertEqual(result["selection"]["omitted"], 1)
        self.assertNotIn("supporting_evidence", result["evidence"][0])

    def test_supports_individual_tokens_dedup_and_relationships(self):
        good = caption(2, "fits")
        result = self.select([caption(1, "too long"), good, good, caption(3, "ok")],
                             [image()], context_tokens=6, token_count=len)
        self.assertEqual(result["results"], [good, caption(3, "ok")])
        self.assertEqual(result["selection"]["text_tokens"], 6)
        self.assertEqual(result["selection"]["omitted"], 1)
        self.assertEqual(len(result["evidence"]), 1)
        self.assertEqual(len(result["evidence"][0]["supporting_evidence"]), 2)
        self.assertEqual(result["evidence"][0]["supporting_evidence"][0]["citation"]["asset_id"], "image")

    def test_oversized_primary_rejects_group_not_unrelated_text(self):
        large = dict(image(), metadata="x" * 10000)
        other = {"id": "other", "text": "ordinary"}
        result = self.select([caption(1, "fits"), other], [large], context_bytes=1800)
        self.assertFalse(result["media"])
        self.assertEqual(result["results"], [other])
        self.assertEqual(result["selection"]["omitted"], 2)

    def test_exact_serialized_boundary(self):
        # The budget is itself serialized: use a fixed-digit limit.
        result = self.select([caption(1, "fits")], [image()], context_bytes=9000)
        exact = len(json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        for _ in range(3):
            result = self.select([caption(1, "fits")], [image()], context_bytes=exact)
            exact = len(json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        accepted = self.select([caption(1, "fits")], [image()], context_bytes=exact)
        self.assertEqual(len(accepted["results"]), 1)
        smaller = self.select([caption(1, "fits")], [image()], context_bytes=exact - 1)
        self.assertFalse(smaller["results"])
        self.assertTrue(smaller["media"])
        self.assertLessEqual(len(json.dumps(smaller).encode()), exact - 1)

    def test_temporal_events_remain_distinct_and_text_intent_primary(self):
        result = self.select([], [image("v", "video", 1), image("v", "video", 9)])
        self.assertEqual(len(result["evidence"]), 2)
        result = self.select([caption(1, "caption")], [image()], intent="text")
        self.assertEqual(result["evidence"][0]["modality"], "text")

    def test_supports_cannot_exhaust_budget_before_other_primaries(self):
        support = caption(1, "caption")
        primary = {"id": "primary", "text": "primary"}
        result = self.select([support, primary], [image()], context_tokens=7,
                             token_count=len, limit=2)
        self.assertEqual(result["results"], [primary])
        self.assertEqual(len(result["evidence"]), 2)
        self.assertEqual(result["selection"]["omitted"], 1)


class IntentTests(unittest.TestCase):
    def test_absent_requested_visual_kind_does_not_run_inference(self):
        for intent, kinds in (("image", {"video"}), ("video", {"image"})):
            with self.subTest(intent=intent):
                index = object.__new__(NativeMediaIndex)
                index._lock = threading.RLock()
                index.collection_id, index.asset_ids, index.kinds = "c", [], kinds
                index.video_asset_ids = set()
                index.config = {"context_bytes": 16000, "context_tokens": 1000}
                index._store, index.media_engine, index.device, index.limits = Mock(), Mock(), "CPU", {}
                index.text = None
                with patch("services.retrieval.native_media.MultimodalService") as service:
                    index.search_structured("query", intent=intent)
                    service.return_value.search.assert_not_called()

    def test_only_applicable_engines_run(self):
        for intent, models, text in (("text", [], True), ("image", ["visual"], False),
                                     ("audio", ["sound"], False), ("video", ["visual"], False),
                                     ("mixed", ["visual", "sound"], True)):
            with self.subTest(intent=intent):
                index = object.__new__(NativeMediaIndex)
                index._lock = threading.RLock()
                index.collection_id = "c"
                index.kinds = {"image", "audio", "video"}
                index.asset_ids = []
                index.video_asset_ids = set()
                index.config = {"visual_model": "visual", "audio_model": "sound",
                                "context_bytes": 16000, "context_tokens": 2000}
                index.device = "CPU"
                index.limits = {}
                index._store = Mock()
                index.media_engine = Mock()
                index.engine = Mock()
                index.engine.token_count.side_effect = AssertionError("irrelevant token model")
                index.text = types.SimpleNamespace(
                    mode="hybrid", model_id="text",
                    search_structured=Mock(return_value={"results": []}))
                if not text:
                    index.text.search_structured.side_effect = AssertionError("irrelevant text inference")
                with patch("services.retrieval.native_media.MultimodalService") as service:
                    service.return_value.search.return_value = []
                    index.search_structured("query", intent=intent)
                    if models:
                        queries = service.return_value.search.call_args.args[2]
                        self.assertEqual([q["model"] for q in queries], models)
                    else:
                        service.return_value.search.assert_not_called()
                    self.assertEqual(index.text.search_structured.called, text)

    def test_explicit_caption_transcript_search_is_preserved(self):
        index = object.__new__(NativeMediaIndex)
        index._lock = threading.RLock()
        index.collection_id, index.kinds, index.asset_ids = "c", set(), []
        index.config = {"context_bytes": 16000, "context_tokens": 2000}
        index.device, index.limits, index._store, index.media_engine = "CPU", {}, Mock(), Mock()
        index.text = types.SimpleNamespace(mode="lexical",
            search_structured=Mock(return_value={"results": [{"id": 1, "text": "transcript"}]}))
        with patch("services.retrieval.native_media.MultimodalService"):
            result = index.search_structured("query", intent="audio", supporting_text=True)
        self.assertEqual(result["results"][0]["text"], "transcript")


class ConnectionOwnershipTests(unittest.TestCase):
    def test_integrated_host_cleanup_drains_active_reader_and_closes_caches(self):
        import asyncio
        import sqlite3
        import sys
        import weakref
        from services.retrieval import connections, lexical_cache, maintenance, native
        from tests.test_retrieval_api import _load_api
        api = _load_api()
        store = RetrievalStore(":memory:", check_same_thread=False)
        lock = threading.RLock()
        owner = connections.ConnectionOwner(store, lock)
        cache = lexical_cache.LexicalCache()
        with cache.scoped_index(("cleanup", "owner", "c", "build", "lexical"), [(1, "text")]) as db:
            cached_db = db
        reading, release, stopping = threading.Event(), threading.Event(), threading.Event()
        def reader():
            with lock:
                reading.set()
                release.wait(10)
                store.db.execute("SELECT 1").fetchone()
        worker = threading.Thread(target=reader)
        worker.start()
        self.assertTrue(reading.wait(5))
        isolated_indexes = {"fixture": (types.SimpleNamespace(owner=owner), 0)}
        aliases = {"_retrieval_api_test.services.retrieval." + name: module
                   for name, module in (("connections", connections), ("lexical_cache", lexical_cache),
                                        ("maintenance", maintenance), ("native", native))}
        async def clean():
            task = asyncio.create_task(api.shutdown_resources(None))
            self.assertTrue(await asyncio.to_thread(stopping.wait, 5))
            self.assertFalse(task.done())
            self.assertEqual(store.db.execute("SELECT 1").fetchone()[0], 1)
            release.set()
            await asyncio.wait_for(task, 5)
            await api.shutdown_resources(None)
        try:
            with (patch.dict(sys.modules, aliases),
                  patch.object(native, "_INDEX_CACHE", isolated_indexes),
                  patch.object(lexical_cache, "_CACHE", cache),
                  patch.object(connections, "_OWNERS", weakref.WeakSet([owner])),
                  patch.object(maintenance, "stop", side_effect=stopping.set)):
                asyncio.run(clean())
            self.assertFalse(isolated_indexes)
            self.assertEqual(cache.stats()["entries"], 0)
            for connection in (store.db, cached_db):
                with self.assertRaises(sqlite3.ProgrammingError):
                    connection.execute("SELECT 1")
        finally:
            release.set()
            worker.join(5)
            cache.clear()
            owner.close()

    def test_host_shutdown_registration_is_idempotent(self):
        from aiohttp import web
        from tests.test_retrieval_api import _load_api
        api = _load_api()
        app = web.Application()
        api.register_routes(web.RouteTableDef(), app)
        api.register_routes(web.RouteTableDef(), app)
        self.assertEqual(list(app.on_cleanup).count(api.shutdown_resources), 1)

    def test_last_view_release_and_idempotent_shutdown(self):
        import copy
        import gc
        import sqlite3
        from services.retrieval.connections import ConnectionOwner
        store = RetrievalStore(":memory:", check_same_thread=False)
        view = types.SimpleNamespace(_store=store,
            owner=ConnectionOwner(store, threading.RLock()))
        adapter = copy.copy(view)
        del view
        gc.collect()
        self.assertEqual(store.db.execute("SELECT 1").fetchone()[0], 1)
        del adapter
        gc.collect()
        with self.assertRaises(sqlite3.ProgrammingError):
            store.db.execute("SELECT 1")
        other = RetrievalStore(":memory:", check_same_thread=False)
        owner = ConnectionOwner(other, threading.RLock())
        owner.close()
        owner.close()

    def test_shutdown_waits_for_active_reader(self):
        from services.retrieval.connections import ConnectionOwner
        store = RetrievalStore(":memory:", check_same_thread=False)
        lock = threading.RLock()
        owner = ConnectionOwner(store, lock)
        started, finished = threading.Event(), threading.Event()
        def shutdown():
            started.set()
            owner.close()
            finished.set()
        with lock:
            worker = threading.Thread(target=shutdown)
            worker.start()
            self.assertTrue(started.wait(5))
            self.assertFalse(finished.is_set())
            self.assertEqual(store.db.execute("SELECT 1").fetchone()[0], 1)
        worker.join(5)
        self.assertTrue(finished.is_set())


if __name__ == "__main__":
    unittest.main()
