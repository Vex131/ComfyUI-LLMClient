"""Publication rechecks policy after synthetic inference against real SQLite."""
import copy
from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from services.retrieval import indexing, multimodal, provider, settings, storage
from tests.test_retrieval_api import _load_api
from tests.test_retrieval_multimodal import png


class PublicationPolicyTests(unittest.TestCase):
    def test_text_and_media_revalidate_after_inference(self):
        for kind in ("text", "media"):
            for legacy in (False, True):
                for change in ("none", "permission", "disabled", "model", "execution", "content", "identity",
                               "physical_override", "physical_profile"):
                    with self.subTest(kind=kind, legacy=legacy, change=change):
                        self.run_case(kind, legacy, change)

    def run_case(self, kind, legacy, change):
        api = _load_api()
        config = {"enabled": True, "models": ["model"], "auth_mode": "token",
                  "operations": ["inference", "collections"],
                  "tokens": [{"owner": "alice", "permissions": ["inference", "collections"]}]}
        policy = copy.deepcopy(settings.load_settings())
        if change == "physical_override":
            policy["runtime"]["model_overrides"]["model"] = {
                "cuda_device": "cuda:0", "expected_gpu_uuid": "GPU-a"}
        if change == "physical_profile":
            policy["runtime"]["execution_profiles"]["gpu"] = {
                "device": "GPU", "cuda_device": "cuda:0", "expected_gpu_uuid": "GPU-a"}
        revision = ["revision"]
        armed = [False]

        class Engine:
            max_tokens = 256
            @property
            def identity(self):
                return revision[0]
            def compatibility_identity(self, model, **kwargs):
                return self.identity
            @contextmanager
            def session(self, *args, **kwargs):
                yield self
            def count(self, text):
                return len(text)
            def embed(self, model, inputs, *args, **kwargs):
                if not armed[0]:
                    pass
                elif change == "permission":
                    config["tokens"][0]["permissions"] = ["collections"]
                elif change == "disabled":
                    config["enabled"] = False
                elif change == "model":
                    config["models"] = []
                elif change == "execution":
                    policy["runtime"]["model_overrides"]["model"] = {"device": "GPU"}
                elif change == "physical_override":
                    policy["runtime"]["model_overrides"]["model"] = {
                        "cuda_device": "cuda:1", "expected_gpu_uuid": "GPU-b"}
                elif change == "physical_profile":
                    policy["runtime"]["execution_profiles"]["gpu"].update(
                        cuda_device="cuda:1", expected_gpu_uuid="GPU-b")
                elif change == "content":
                    if kind == "text":
                        policy["retrieval"]["limits"]["chunk_size"] = 64
                    else:
                        policy["media"]["source_policy"] = "metadata"
                elif change == "identity":
                    revision[0] = "changed"
                if kind == "text":
                    return {"model": model, "identity": "revision",
                            "data": [{"index": i, "embedding": [1.0]} for i in range(len(inputs))]}
                return {"model": model, "identity": "revision", "dimensions": 2, "vectors": [[1, 0]]}

        engine = Engine()
        aliases = {"_retrieval_api_test.services.retrieval.storage": storage,
                   "_retrieval_api_test.services.retrieval.indexing": indexing}
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(sys.modules, aliases), \
                mock.patch.object(api, "_data_path", side_effect=lambda name: Path(directory) / name), \
                mock.patch.object(provider, "load_config", side_effect=lambda: copy.deepcopy(config)), \
                mock.patch.object(settings, "load_settings", side_effect=lambda: copy.deepcopy(policy)), \
                mock.patch.object(api, "_engines", return_value=(engine, None)), \
                mock.patch.object(api, "_media_engine", return_value=engine), \
                (mock.patch.object(api, "_request_execution", return_value={
                    "device": "GPU", "precision": "model-default",
                    **({"execution_profile": "gpu"} if change == "physical_profile" else {})})
                 if change in ("physical_override", "physical_profile") else mock.patch.object(
                     api, "_request_execution", wraps=api._request_execution)):
            collection = api._store_call("create_collection", "alice", "test")
            store = storage.RetrievalStore(Path(directory) / "retrieval.sqlite3")
            try:
                if kind == "text":
                    store.put_document("alice", collection, "source", ["hello"])
                    options = {} if legacy else {"embedding": {}, "retrieval": {}, "identity": "revision"}
                else:
                    service = multimodal.MultimodalService(store, engine)
                    asset = service.ingest_bytes("alice", collection, png(), "image")["asset_id"]
                    options = {} if legacy else {"execution": {}, "identity": "revision"}
                if change != "none":
                    prior = api._job_create("alice", collection, "model", options)
                    if kind == "text":
                        api._build_job(config, "alice", prior, collection, "model")
                        previous = store.get_collection("alice", collection)["active_build"]
                        self.assertTrue(previous)
                        store.put_document("alice", collection, "second", ["new document"])
                    else:
                        api._build_media_job(config, "alice", prior, collection, asset, "model", "index")
                        previous = [tuple(row) for row in store.db.execute(
                            "SELECT * FROM retrieval_media_vectors ORDER BY asset_id,identity,ordinal")]
                        self.assertTrue(previous)
                    self.assertEqual(api._job_read("alice", prior)["state"], "completed")
                job = api._job_create("alice", collection, "model", options)
                armed[0] = True
                if kind == "text":
                    api._build_job(config, "alice", job, collection, "model")
                else:
                    api._build_media_job(config, "alice", job, collection, asset, "model",
                                         "reindex" if change != "none" else "index")
                row = api._job_read("alice", job)
                self.assertEqual(row["state"], "completed" if change == "none" else "failed")
                if kind == "text":
                    active = store.get_collection("alice", collection)["active_build"]
                    if change == "none":
                        self.assertTrue(active)
                    else:
                        self.assertEqual(active, previous)
                else:
                    vectors = [tuple(row) for row in store.db.execute(
                        "SELECT * FROM retrieval_media_vectors ORDER BY asset_id,identity,ordinal")]
                    if change == "none":
                        self.assertTrue(vectors)
                    else:
                        self.assertEqual(vectors, previous)
                self.assertEqual(bool(row["build_id"]), change == "none")
            finally:
                store.close()
