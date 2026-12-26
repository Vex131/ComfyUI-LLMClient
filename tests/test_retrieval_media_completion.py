"""Focused media candidate filtering tests using synthetic vectors."""
import json
import io
import tempfile
import sys
import types
import wave
import unittest
from pathlib import Path
from unittest import mock

from aiohttp import FormData, web
from aiohttp.test_utils import AioHTTPTestCase
from PIL import Image
from services.retrieval.multimodal import MultimodalService
from services.retrieval.storage import RetrievalStore
from tests.test_retrieval_api import _load_api


class Engine:
    def compatibility_identity(self, model):
        return model

    def embed(self, model, modality, inputs, device="CPU", cancel=None, config=None):
        return {"identity": model, "dimensions": 2, "vectors": [[1, 0] for _ in inputs]}


class MediaFilterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = RetrievalStore(str(Path(self.tmp.name) / "db"))
        self.collection = self.store.create_collection("alice", "media")
        self.service = MultimodalService(self.store, Engine())
        self.service._ensure_schema()
        self.service._read_source = lambda row: b"source"
        self.query = [{"model": "space", "modality": "text", "input": "x"}]

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def add(self, ident, kind="image", timestamp=None, identity="space"):
        manifest = {"fingerprint": ident, "bytes": 1, "details": {"duration": 30},
                    "derivatives": [{"identity": identity, "modality": "audio" if kind == "audio" else "image",
                                     "source_fingerprint": ident}]}
        self.store.db.execute("INSERT INTO retrieval_media_assets VALUES(?,?,?,?,?,?,?,?,NULL)",
                              (ident, self.collection, kind, "test", ident, b"x", None, json.dumps(manifest)))
        self.store.db.execute("INSERT INTO retrieval_media_vectors VALUES(?,?,?,?,?)",
                              (ident, identity, 0, timestamp, "[1,0]"))

    def test_filtered_candidates_do_not_count_unrelated_rows(self):
        self.add("a")
        self.add("b", "audio", 10)
        for filters in ({"kind": "audio"}, {"asset_ids": ["b"]},
                        {"start": 5, "end": 15},
                        {"kind": "audio", "asset_ids": ["b"], "start": 5, "end": 15}):
            with self.subTest(filters=filters):
                hits = self.service.search("alice", self.collection, self.query,
                                           candidate_limit=1, filters=filters)
                self.assertEqual([h["asset_id"] for h in hits], ["b"])

    def test_candidate_limit_applies_after_filter_and_space(self):
        self.add("a")
        self.add("b")
        self.add("c", identity="other")
        hits = self.service.search("alice", self.collection, self.query, candidate_limit=1)
        self.assertEqual([h["asset_id"] for h in hits], ["a"])
        self.assertEqual(self.service.search("alice", self.collection, self.query,
                         candidate_limit=1, filters={"asset_ids": []}), [])
        with self.assertRaises(KeyError):
            self.service.search("bob", self.collection, self.query)

    def test_large_scan_keeps_best_not_first(self):
        for number in range(1100):
            self.add(f"{number:04}")
        self.store.db.execute("UPDATE retrieval_media_vectors SET vector=? WHERE asset_id=?",
                              ("[0,1]", "0000"))
        hits = self.service.search("alice", self.collection, self.query, limit=2, candidate_limit=2)
        self.assertEqual([h["asset_id"] for h in hits], ["0001", "0002"])

    def test_source_reads_are_limited_to_final_shortlist_not_heap_promotions(self):
        for number in range(20):
            ident = f"{number:04}"
            self.add(ident)
            self.store.db.execute(
                "UPDATE retrieval_media_vectors SET vector=? WHERE asset_id=?",
                (json.dumps([number / 20, 1 - number / 20]), ident))
        with mock.patch.object(self.service, "_verify_source") as verify:
            hits = self.service.search("alice", self.collection, self.query, candidate_limit=1)
        self.assertEqual(hits[0]["asset_id"], "0019")
        self.assertEqual(verify.call_count, 1)

    def test_result_one_does_not_verify_all_default_candidates(self):
        for number in range(6):
            ident = f"{number:04}"
            self.add(ident)
            row = self.store.db.execute("SELECT manifest FROM retrieval_media_assets WHERE id=?", (ident,)).fetchone()
            manifest = json.loads(row["manifest"])
            manifest["bytes"] = 32 * 1024**2
            self.store.db.execute("UPDATE retrieval_media_assets SET manifest=? WHERE id=?",
                                  (json.dumps(manifest), ident))
        with mock.patch.object(self.service, "_verify_source") as verify:
            hits = self.service.search("alice", self.collection, self.query, limit=1)
        self.assertEqual(len(hits), 1)
        self.assertEqual(verify.call_count, 1)

    def test_distinct_audio_events_survive_search_and_final_selection(self):
        self.add("recording", "audio", timestamp=0)
        self.store.db.execute("INSERT INTO retrieval_media_vectors VALUES(?,?,?,?,?)",
                              ("recording", "space", 1, 20.0, "[1,0]"))
        hits = self.service.search("alice", self.collection, self.query, limit=2)
        self.assertEqual(len(hits), 2)
        self.assertEqual({h["matches"][0]["timestamp"] for h in hits}, {0.0, 20.0})
        from services.retrieval.evidence import select_evidence
        selected = select_evidence([], hits, collection_id=self.collection, limit=2)
        self.assertEqual(len(selected["evidence"]), 2)

    def test_internal_asset_scope_exceeds_public_filter_budget(self):
        for number in range(110):
            self.add(f"{number:04}")
        scope = frozenset(f"{number:04}" for number in range(1, 110))
        hits = self.service.search("alice", self.collection, self.query, limit=1, asset_scope=scope)
        self.assertEqual(hits[0]["asset_id"], "0001")

    def test_document_validation_checks_only_requested_source_and_owner(self):
        self.service._read_source = MultimodalService._read_source.__get__(self.service)
        data = io.BytesIO()
        Image.new("RGB", (2, 2)).save(data, format="PNG")
        path = Path(self.tmp.name) / "image.png"
        path.write_bytes(data.getvalue())
        asset = self.service.ingest_local("alice", self.collection, path, "image", "annotation")
        document = asset["document_id"]
        plain = self.store.put_document("alice", self.collection, "plain", ["text"])
        valid = self.service.validate_document_sources("alice", self.collection, [document, plain])
        self.assertEqual(valid[document]["source_revision"], asset["fingerprint"])
        self.assertNotIn(plain, valid)
        path.write_bytes(b"changed")
        self.assertEqual(self.service.validate_document_sources("alice", self.collection, [document]),
                         {document: None})
        with self.assertRaises(KeyError):
            self.service.validate_document_sources("bob", self.collection, [document])

    def test_stale_high_rank_does_not_hide_valid_asset(self):
        self.add("a")
        self.add("b")
        self.service._read_source = lambda row: (_ for _ in ()).throw(ValueError("changed")) \
            if row["id"] == "a" else b"source"
        hits = self.service.search("alice", self.collection, self.query, candidate_limit=1)
        self.assertEqual([hit["asset_id"] for hit in hits], ["b"])

    def test_metadata_cache_and_immutable_pin(self):
        self.service._read_source = MultimodalService._read_source.__get__(self.service)
        data = io.BytesIO()
        Image.new("RGB", (2, 2)).save(data, format="PNG")
        path = Path(self.tmp.name) / "source.png"
        path.write_bytes(data.getvalue())
        asset = self.service.ingest_local("alice", self.collection, path, "image", "annotation")
        document = asset["document_id"]
        service = MultimodalService(self.store, Engine(), {"source_policy": "metadata"})
        with mock.patch.object(service, "_read_source", wraps=service._read_source) as read:
            self.assertIsNotNone(service.validate_document_sources("alice", self.collection, [document])[document])
            self.assertIsNotNone(service.validate_document_sources("alice", self.collection, [document])[document])
            self.assertEqual(read.call_count, 1)
            path.write_bytes(b"changed")
            self.assertIsNone(service.validate_document_sources("alice", self.collection, [document])[document])
            self.assertEqual(read.call_count, 2)
        pinned = MultimodalService(self.store, Engine(), {"source_policy": "immutable_revision"})
        self.assertIsNone(pinned.validate_document_sources("alice", self.collection, [document])[document])
        path.write_bytes(data.getvalue())
        pinned = MultimodalService(self.store, Engine(), {
            "source_policy": "immutable_revision",
            "immutable_revisions": {str(path): asset["fingerprint"]}})
        self.assertIsNotNone(pinned.validate_document_sources("alice", self.collection, [document])[document])
        with self.assertRaises(ValueError):
            MultimodalService(self.store, Engine(), {"source_policy": "untrusted"})

    def test_reindex_recomputes_vectors(self):
        self.service._read_source = MultimodalService._read_source.__get__(self.service)
        data = io.BytesIO()
        Image.new("RGB", (2, 2)).save(data, format="PNG")
        asset = self.service.ingest_bytes("alice", self.collection, data.getvalue(), "image")
        with mock.patch.object(self.service.engine, "embed", wraps=self.service.engine.embed) as embed:
            self.service.index("alice", self.collection, asset["asset_id"], "space")
            self.service.index("alice", self.collection, asset["asset_id"], "space")
            self.assertEqual(embed.call_count, 1)
            self.service.reindex("alice", self.collection, asset["asset_id"], "space")
            self.assertEqual(embed.call_count, 2)

    def test_local_extraction_capability_cache_and_provenance(self):
        class OCR:
            identity = "local-ocr-v1"
            calls = 0
            def __call__(self, image):
                self.calls += 1
                return "detected words"
        adapter = OCR()
        service = MultimodalService(self.store, Engine(), extractors={"ocr": adapter})
        data = io.BytesIO()
        Image.new("RGB", (2, 2)).save(data, format="PNG")
        asset = service.ingest_bytes("alice", self.collection, data.getvalue(), "image")
        self.assertTrue(service.extraction_capabilities()["ocr"]["available"])
        self.assertFalse(service.extraction_capabilities()["caption"]["available"])
        with self.assertRaisesRegex(ValueError, "unavailable"):
            service.extract("alice", self.collection, asset["asset_id"], "caption")
        result = service.extract("alice", self.collection, asset["asset_id"], "ocr")
        derivative = result["derivatives"][0]
        self.assertEqual(derivative["source_fingerprint"], asset["fingerprint"])
        self.assertEqual(service.validate_document_sources(
            "alice", self.collection, [derivative["document_id"]])[derivative["document_id"]]["derivative_type"], "ocr")
        service.extract("alice", self.collection, asset["asset_id"], "ocr")
        self.assertEqual(adapter.calls, 1)
        self.store.put_document("alice", self.collection, "media:" + asset["asset_id"] + ":ocr",
                                ["modified"], document_id=derivative["document_id"])
        self.assertIsNone(service.validate_document_sources(
            "alice", self.collection, [derivative["document_id"]])[derivative["document_id"]])
        service.extract("alice", self.collection, asset["asset_id"], "ocr")
        self.assertEqual(adapter.calls, 2)
        with self.assertRaises(KeyError):
            service.extract("bob", self.collection, asset["asset_id"], "ocr")

    def test_audio_index_uses_bounded_segments(self):
        self.service._read_source = MultimodalService._read_source.__get__(self.service)
        data = io.BytesIO()
        with wave.open(data, "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(8000)
            output.writeframes(b"\0\0" * (21 * 8000))
        asset = self.service.ingest_bytes("alice", self.collection, data.getvalue(), "audio")
        with mock.patch.object(self.service.engine, "embed", wraps=self.service.engine.embed) as embed:
            indexed = self.service.index("alice", self.collection, asset["asset_id"], "space")
        self.assertEqual(embed.call_count, 3)
        self.assertEqual(indexed["derivatives"][0]["timestamps"], [0.0, 10.0, 20.0])
        self.assertTrue(all(len(call.args[2][0]) <= 480000 for call in embed.call_args_list))


class MediaLifecycleHTTPTests(AioHTTPTestCase):
    async def get_application(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "retrieval.sqlite3"
        store = RetrievalStore(str(self.path))
        self.collection = store.create_collection("alice", "media")
        self.source = Path(self.tmp.name) / "original.png"
        image = io.BytesIO()
        Image.new("RGB", (2, 2), "red").save(image, format="PNG")
        self.source.write_bytes(image.getvalue())
        asset = MultimodalService(store, Engine()).ingest_local(
            "alice", self.collection, self.source, "image", "annotation")
        self.asset = asset["asset_id"]
        self.revision = asset["fingerprint"]
        store.close()
        self.api = _load_api()
        config = {"enabled": True, "models": ["space"]}
        patches = [
            mock.patch.object(self.api, "_authenticate",
                              side_effect=lambda header, permission: (config, header)),
            mock.patch.object(self.api, "_data_path", return_value=self.path),
            mock.patch.object(self.api, "_media_engine", return_value=Engine()),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        routes = web.RouteTableDef()
        self.api.register_routes(routes)
        app = web.Application()
        app.add_routes(routes)
        return app

    @staticmethod
    def upload():
        content = io.BytesIO()
        Image.new("RGB", (2, 2), "blue").save(content, format="PNG")
        form = FormData()
        form.add_field("file", content.getvalue(), filename="replacement.png", content_type="image/png")
        return form

    async def test_inspect_replace_delete_owner_and_revision(self):
        url = f"/llmclient/v1/collections/{self.collection}/media/{self.asset}"
        response = await self.client.get(url, headers={"Authorization": "bob"})
        self.assertEqual(response.status, 404)
        response = await self.client.get(url, headers={"Authorization": "alice"})
        self.assertEqual((await response.json())["fingerprint"], self.revision)
        response = await self.client.put(url, data=self.upload(),
                                         headers={"Authorization": "alice", "If-Match": "wrong"})
        self.assertEqual(response.status, 400)
        response = await self.client.put(url, data=self.upload(),
                                         headers={"Authorization": "alice", "If-Match": self.revision})
        self.assertEqual(response.status, 200)
        replacement = await response.json()
        self.assertNotEqual(replacement["fingerprint"], self.revision)
        self.assertTrue(self.source.exists())
        new_url = f"/llmclient/v1/collections/{self.collection}/media/{replacement['asset_id']}"
        response = await self.client.delete(new_url, headers={"Authorization": "bob"})
        self.assertEqual(response.status, 404)
        response = await self.client.delete(new_url, headers={"Authorization": "alice"})
        self.assertEqual(response.status, 204)
        self.assertTrue(self.source.exists())

    async def test_reindex_route_requires_owner(self):
        url = f"/llmclient/v1/collections/{self.collection}/media/{self.asset}/reindex"
        response = await self.client.post(url, headers={"Authorization": "bob"}, json={"model": "space"})
        self.assertEqual(response.status, 404)
        async def job(*args):
            self.api._JOB_SLOTS.release()
        with (mock.patch.object(self.api, "_job_create", return_value="job"),
              mock.patch.object(self.api, "_run_media_job", side_effect=job)):
            response = await self.client.post(url, headers={"Authorization": "alice"}, json={"model": "space"})
            self.assertEqual(response.status, 202)
            self.assertEqual((await response.json())["asset_id"], self.asset)

    async def test_visual_only_collection_search_needs_no_text_build(self):
        store = RetrievalStore(self.path)
        try:
            service = MultimodalService(store, Engine())
            visual = store.create_collection("alice", "visual-only")
            asset = service.ingest_bytes("alice", visual, self.source.read_bytes(), "image")
            service.index("alice", visual, asset["asset_id"], "space")
        finally:
            store.close()
        with mock.patch.object(self.api, "_engines", return_value=(Engine(), None)):
            response = await self.client.post(
                f"/llmclient/v1/collections/{visual}/search", headers={"Authorization": "alice"},
                json={"query": "red", "mode": "lexical", "media_queries": [
                    {"model": "space", "modality": "text", "input": "red"}]})
        self.assertEqual(response.status, 200)
        value = await response.json()
        self.assertEqual(value["data"], [])
        self.assertIsNone(value["index"])
        self.assertEqual(value["media"][0]["asset_id"], asset["asset_id"])

    async def test_collection_search_optional_media_fusion_and_auth(self):
        class DB:
            def execute(self, *args):
                return self
            def fetchone(self):
                return (1,)
        class Store:
            def __init__(self, path):
                self.db = DB()
            def get_collection(self, owner, collection):
                return {"revision": 1, "active_build": "build"}
            def get_build(self, owner, collection, build):
                return {"id": "build", "revision": 1, "state": "ready", "coverage": "indexed"}
            def close(self):
                pass
        text = {"id": 1, "passage_id": "p", "document_id": "d", "text": "hello"}
        hit = {"asset_id": self.asset, "kind": "image", "source_revision": self.revision,
               "matches": [], "duration": 0}
        storage = types.ModuleType("_retrieval_api_test.services.retrieval.storage")
        storage.RetrievalStore = Store
        search = types.ModuleType("_retrieval_api_test.services.retrieval.search")
        search.search = lambda *args, **kwargs: [text]
        modules = {storage.__name__: storage, search.__name__: search}
        url = f"/llmclient/v1/collections/{self.collection}/search"
        body = {"query": "hello", "mode": "lexical", "media_queries": [
            {"model": "space", "modality": "text", "input": "hello"}]}
        with (mock.patch.dict(sys.modules, modules),
              mock.patch.object(self.api, "_engines", return_value=(Engine(), None)),
              mock.patch.object(self.api, "_media_search", return_value=[hit])):
            response = await self.client.post(url, headers={"Authorization": "alice"}, json=body)
            self.assertEqual(response.status, 200)
            result = await response.json()
            self.assertEqual(result["data"][0]["text"], "hello")
            self.assertEqual(result["media"][0]["asset_id"], self.asset)
            self.assertEqual(len(result["evidence"]), 2)
            body.pop("media_queries")
            response = await self.client.post(url, headers={"Authorization": "alice"}, json=body)
            self.assertEqual(response.status, 200)
            self.assertNotIn("evidence", await response.json())
        with mock.patch.object(self.api, "_authenticate",
                               side_effect=lambda header, permission: (
                                   {"enabled": True, "models": ["space"]},
                                   "alice" if permission == "collections" else None)):
            body["media_queries"] = [{"model": "space", "modality": "text", "input": "hello"}]
            response = await self.client.post(url, headers={"Authorization": "alice"}, json=body)
            self.assertEqual(response.status, 401)
