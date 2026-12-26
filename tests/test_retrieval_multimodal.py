import io
import os
import sys
import tempfile
import unittest
import wave
from dataclasses import replace

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))

from PIL import Image
from services.retrieval.storage import RetrievalStore
from services.retrieval.multimodal import MultimodalService, MediaEmbeddingEngine, MEDIA_PROFILES
from services.retrieval.runtime import ModelRuntime
from services.retrieval import media
from tests.video_fixtures import video_bytes


class FakeEngine:
    """Deterministic fake inference; does not qualify real model runtimes."""
    def compatibility_identity(self, model):
        return model + "-revision"

    def embed(self, model, modality, inputs, device="CPU", cancel=None, config=None):
        return {"model": model, "identity": model + "-revision", "dimensions": 2,
                "vectors": [[1, 0] if modality in ("text", "image") else [0, 1] for _ in inputs]}

    def transcribe(self, model, samples, device="CPU", cancel=None):
        return {"identity": model + "-revision", "segments": [{"start": 0., "end": .1, "text": "hello"}]}


def png():
    out = io.BytesIO()
    Image.new("RGB", (8, 6), "red").save(out, format="PNG")
    return out.getvalue()


def wav():
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(b"\x00\x00" * 1600)
    return out.getvalue()


class MultimodalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = RetrievalStore(os.path.join(self.tmp.name, "db.sqlite"))
        self.collection = self.store.create_collection("alice", "media")
        self.service = MultimodalService(self.store, FakeEngine())
        self.source_count = 0

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def put(self, data, kind, annotation=""):
        path = os.path.join(self.tmp.name, "source" if not self.source_count else "source-" + str(self.source_count))
        self.source_count += 1
        with open(path, "wb") as f:
            f.write(data)
        return self.service.ingest_local("alice", self.collection, path, kind, annotation)

    def test_image_index_search_owner_and_provenance(self):
        item = self.put(png(), "image", "red picture")
        self.assertNotIn(self.tmp.name, str(item))
        self.assertEqual(self.store.list_documents("alice", self.collection)[0]["source"], "media:" + item["asset_id"])
        indexed = self.service.index("alice", self.collection, item["asset_id"], "clip")
        self.assertEqual(indexed["derivatives"][0]["source_fingerprint"], item["fingerprint"])
        hits = self.service.search("alice", self.collection, [
            {"model": "clip", "modality": "text", "input": "red"},
            {"model": "clip", "modality": "image", "input": png()}])
        self.assertEqual(len(hits), 1)
        self.assertEqual(len(hits[0]["matches"]), 2)
        self.assertEqual(self.service.get_asset("alice", self.collection, item["asset_id"])[0], png())
        with self.assertRaises(KeyError):
            self.service.get_asset("bob", self.collection, item["asset_id"])
        with self.assertRaises(KeyError):
            self.service.search("bob", self.collection, [{"model": "clip", "modality": "text", "input": "x"}])
        self.assertEqual(self.service.search("alice", self.collection,
                         [{"model": "different", "modality": "text", "input": "x"}]), [])

    def test_combined_media_document_quota_in_both_insertion_orders(self):
        self.store.quotas["documents"] = 1
        item = self.service.ingest_bytes("alice", self.collection, png(), "image")
        with self.assertRaisesRegex(ValueError, "quota"):
            self.store.put_document("alice", self.collection, "text", ["one"])
        self.service.delete("alice", self.collection, item["asset_id"])
        doc = self.store.put_document("alice", self.collection, "text", ["one"])
        with self.assertRaisesRegex(ValueError, "quota"):
            self.service.ingest_bytes("alice", self.collection, png(), "image")
        self.store.delete_document("alice", self.collection, doc)
        self.store.quotas["documents"] = 10
        self.store.quotas["bytes"] = len(png())
        item = self.service.ingest_bytes("alice", self.collection, png(), "image")
        with self.assertRaisesRegex(ValueError, "quota"):
            self.store.put_document("alice", self.collection, "text", ["one"])
        self.service.delete("alice", self.collection, item["asset_id"])
        self.store.put_document("alice", self.collection, "text", ["one"])
        with self.assertRaisesRegex(ValueError, "quota"):
            self.service.ingest_bytes("alice", self.collection, png(), "image")

    def test_audio_transcription_and_resource_limits(self):
        item = self.put(wav(), "audio")
        self.service.index("alice", self.collection, item["asset_id"], "clap")
        result = self.service.transcribe("alice", self.collection, item["asset_id"], "whisper")
        transcript = result["derivatives"][-1]
        self.assertEqual(transcript["segments"][0]["start"], 0.)
        self.assertEqual(self.store.get_document("alice", self.collection, transcript["document_id"])["pages"][0]["text"], "hello")
        with self.assertRaises(ValueError):
            media.image(png(), dict(media.DEFAULT_LIMITS, image_pixels=4))
        with self.assertRaises(ValueError):
            media.audio(wav()[:-2], media.DEFAULT_LIMITS)

    def test_candidate_budget_and_collection_cascade(self):
        a, b = self.put(png(), "image"), self.put(png(), "image")
        for item in (a, b):
            self.service.index("alice", self.collection, item["asset_id"], "clip")
        hits = self.service.search("alice", self.collection,
                                   [{"model": "clip", "modality": "text", "input": "x"}], candidate_limit=1)
        self.assertEqual([hit["asset_id"] for hit in hits],
                         [min(a["asset_id"], b["asset_id"])])
        self.store.delete_collection("alice", self.collection)
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM retrieval_media_vectors").fetchone()[0], 0)

    def test_real_video_sampler_frame_provenance(self):
        item = self.put(video_bytes(), "video")
        indexed = self.service.index("alice", self.collection, item["asset_id"], "clip")
        derivative = indexed["derivatives"][0]
        self.assertFalse(derivative["temporal"])
        self.assertGreater(derivative["count"], 0)
        self.assertTrue(all(isinstance(t, float) for t in derivative["timestamps"]))
        coverage = indexed["details"]["coverage"]
        self.assertFalse(coverage["complete"])
        self.assertEqual(coverage["method"], "rgb_histogram_change_v1")
        self.assertGreaterEqual(coverage["candidate_frames"], derivative["count"])

    def test_engine_uses_runtime_and_compatible_features(self):
        import torch
        class Processor:
            def tokenizer(self, inputs, **kwargs):
                return {"input_ids": [[1, 2] for _ in inputs]}
            def __call__(self, **kwargs):
                return {"input_ids": torch.tensor([[1, 2]])} if "text" in kwargs else {
                    "pixel_values": torch.zeros((1, 3, 2, 2))}
        class Network:
            def get_text_features(self, **kwargs):
                return torch.tensor([[3., 4.]])
            def get_image_features(self, **kwargs):
                return torch.tensor([[3., 4.]])
        profile = replace(MEDIA_PROFILES["openai/clip-vit-base-patch32"],
                          path=self.tmp.name, dimensions=2)
        with open(os.path.join(self.tmp.name, "model"), "wb") as f:
            f.write(b"model")
        class Registry:
            def lookup(self, model):
                return profile
        runtime = ModelRuntime(max_bytes=2**30)
        engine = MediaEmbeddingEngine(Registry(), runtime, lambda p, d: (Processor(), Network()))
        text = engine.embed(profile.id, "text", ["red"])
        image = engine.embed(profile.id, "image", [Image.new("RGB", (2, 2))])
        self.assertEqual(text["identity"], image["identity"])
        self.assertAlmostEqual(text["vectors"][0][0], .6)
        self.assertEqual(runtime.stats()["resident"], 0)
        with self.assertRaises(ValueError):
            engine.embed(profile.id, "audio", [b"bad"])

    def test_reference_revision_cache_and_schema_read_only(self):
        self.assertFalse(self.service._has_schema())
        self.assertEqual(self.service.search("alice", self.collection,
                         [{"model": "clip", "modality": "text", "input": "x"}]), [])
        self.assertFalse(self.service._has_schema())
        item = self.put(png(), "image")
        row = self.store.db.execute("SELECT source,source_path FROM retrieval_media_assets").fetchone()
        self.assertIsNone(row["source"])
        self.assertIsNotNone(row["source_path"])
        self.service.index("alice", self.collection, item["asset_id"], "clip")
        self.service.engine.embed = lambda *a, **kw: self.fail("cache miss")
        self.service.index("alice", self.collection, item["asset_id"], "clip")
        with open(row["source_path"], "wb") as f:
            f.write(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.service.get_asset("alice", self.collection, item["asset_id"])
        with self.assertRaisesRegex(ValueError, "changed"):
            self.service.index("alice", self.collection, item["asset_id"], "clip")

    def test_upload_copy_filters_and_source_change_search(self):
        item = self.service.ingest_bytes("alice", self.collection, png(), "image")
        row = self.store.db.execute("SELECT source,source_path FROM retrieval_media_assets").fetchone()
        self.assertEqual(bytes(row["source"]), png())
        self.assertIsNone(row["source_path"])
        self.service.index("alice", self.collection, item["asset_id"], "clip")
        query = [{"model": "clip", "modality": "text", "input": "x"}]
        self.assertEqual(self.service.search("alice", self.collection, query, filters={"kind": "audio"}), [])
        self.assertEqual(len(self.service.search("alice", self.collection, query,
                                                 filters={"asset_ids": [item["asset_id"]]})), 1)
        ref = self.put(png(), "image")
        self.service.index("alice", self.collection, ref["asset_id"], "clip")
        with open(os.path.join(self.tmp.name, "source"), "wb") as f:
            f.write(b"changed")
        hits = self.service.search("alice", self.collection, query)
        self.assertEqual([hit["asset_id"] for hit in hits], [item["asset_id"]])

    def test_index_publication_fence_rolls_back_and_cached_fence_runs(self):
        item = self.service.ingest_bytes("alice", self.collection, png(), "image")
        asset = item["asset_id"]
        def reject(store, asset_id):
            self.assertTrue(store.db.in_transaction)
            self.assertEqual(asset_id, asset)
            raise RuntimeError("cancelled")
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            self.service.index("alice", self.collection, asset, "clip", before_publish=reject)
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM retrieval_media_vectors").fetchone()[0], 0)
        self.service.index("alice", self.collection, asset, "clip")
        calls = []
        self.service.index("alice", self.collection, asset, "clip",
                           before_publish=lambda store, ident: calls.append((store.db.in_transaction, ident)))
        self.assertEqual(calls, [(True, asset)])

    def test_identical_ingest_and_search_are_read_only_and_transcript_fence_is_atomic(self):
        item = self.service.ingest_bytes("alice", self.collection, png(), "image")
        self.service.index("alice", self.collection, item["asset_id"], "clip")
        statements = []
        self.store.db.set_trace_callback(statements.append)
        identical = self.service.ingest_bytes("alice", self.collection, png(), "image")
        self.assertEqual(item["asset_id"], identical["asset_id"])
        self.service.search("alice", self.collection, [{"model": "clip", "modality": "text", "input": "x"}])
        self.assertFalse([s for s in statements if s.lstrip().upper().startswith(
            ("INSERT", "UPDATE", "DELETE", "CREATE", "ALTER", "REPLACE"))])
        self.store.db.set_trace_callback(None)
        audio = self.service.ingest_bytes("alice", self.collection, wav(), "audio")
        before = self.store.get_collection("alice", self.collection)["revision"]
        def reject(*args):
            raise RuntimeError("cancelled")
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            self.service.transcribe("alice", self.collection, audio["asset_id"], "whisper", before_publish=reject)
        self.assertFalse(self.store.list_documents("alice", self.collection))
        self.assertEqual(self.store.get_collection("alice", self.collection)["revision"], before)



if __name__ == "__main__":
    unittest.main()
