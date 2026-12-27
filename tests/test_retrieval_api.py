"""Security regressions for trusted retrieval provider configuration."""
import asyncio
from contextlib import contextmanager
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock
from aiohttp import FormData, web
from aiohttp.test_utils import AioHTTPTestCase


_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "services.retrieval._provider_security_fixture", _ROOT / "services" / "retrieval" / "provider.py")
provider = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(provider)

def _load_api():
    # A private package hierarchy avoids importing the ComfyUI plugin's root.
    package = types.ModuleType("_retrieval_api_test")
    package.__path__ = [str(_ROOT)]
    api = types.ModuleType("_retrieval_api_test.api")
    api.__path__ = [str(_ROOT / "api")]
    core = types.ModuleType("_retrieval_api_test.core")
    core.__path__ = [str(_ROOT / "core")]
    security = types.ModuleType("_retrieval_api_test.core.security")
    security.__path__ = [str(_ROOT / "core" / "security")]
    services = types.ModuleType("_retrieval_api_test.services")
    services.__path__ = [str(_ROOT / "services")]
    retrieval = types.ModuleType("_retrieval_api_test.services.retrieval")
    retrieval.__path__ = [str(_ROOT / "services" / "retrieval")]
    modules = {p.__name__: p for p in (package, api, core, security, services, retrieval)}
    # Keep the private parents alive for lazy imports in background jobs. They
    # contain no plugin entry point and cannot contact a provider or load weights.
    sys.modules.update(modules)
    for name in ("provider", "models", "runtime", "settings", "multimodal", "media",
                 "storage_policy", "embeddings", "reranking", "cache"):
        sys.modules["_retrieval_api_test.services.retrieval." + name] = importlib.import_module(
            "services.retrieval." + name)
    spec = importlib.util.spec_from_file_location("_retrieval_api_test.api.retrieval",
                                                  _ROOT / "api" / "retrieval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ProviderSecurityTests(unittest.TestCase):
    def test_shared_access_requires_explicit_grants_and_never_admin(self):
        config = {"enabled": True, "models": ["org/model"], "tokens": [],
                  "auth_mode": "anonymous", "permissions": ["inference"],
                  "operations": ["inference", "collections", "admin"]}
        provider.validate_config(config)
        self.assertEqual(provider.authenticate(config, None, lambda _: None, "inference"),
                         provider.SHARED_OWNER)
        for permission in ("collections", "admin"):
            self.assertIsNone(provider.authenticate(config, "Bearer spoof", lambda _: None, permission))
        for invalid in ([], ["admin"], ["inference", "inference"]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                provider.validate_config({**config, "permissions": invalid})
        provider.validate_config({**config, "auth_mode": "proxy"})
        self.assertIsNone(provider.authenticate({**config, "operations": ["collections"]},
                                                None, lambda _: None, "inference"))

    def test_cli_shared_enable_show_and_disable_without_token(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "provider.json"
            env = dict(os.environ, COMFYUI_LLMCLIENT_RETRIEVAL_CONFIG=str(path))
            command = [sys.executable, str(_ROOT / "tools" / "configure_retrieval.py")]
            result = subprocess.run(command + ["--enable", "--auth-mode", "anonymous",
                                    "--operation", "collections", "--permission", "collections"],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run(command + ["--show"], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["permissions"], ["collections"])
            self.assertNotIn("secret_ref", result.stdout)
            result = subprocess.run(command + ["--disable"], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(json.loads(path.read_text())["enabled"])

    def test_cli_invalid_configuration_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "provider.json"
            malformed = '{"enabled":true,"models":[],"tokens":[],"auth_mode":"anonymous"}'
            path.write_text(malformed, encoding="utf-8")
            env = dict(os.environ, COMFYUI_LLMCLIENT_RETRIEVAL_CONFIG=str(path))
            command = [sys.executable, str(_ROOT / "tools" / "configure_retrieval.py")]
            for option in ("--show", "--disable", "--enable"):
                result = subprocess.run(command + [option], env=env, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(path.read_text(encoding="utf-8"), malformed)

    def test_index_cancellation_polling_is_coalesced_but_publication_is_fenced(self):
        api = _load_api()
        import services.retrieval.storage as storage
        import services.retrieval.indexing as indexing
        class Engine:
            identity = "poll-fixture"
            max_tokens = 256
            def compatibility_identity(self, model, **kwargs):
                return self.identity
            @contextmanager
            def session(self, *args, **kwargs):
                self.cancel = kwargs["cancel"]
                yield self
            def count(self, text):
                self.cancel()
                return len(text)
            def embed(self, model, texts, **kwargs):
                self.cancel()
                return {"identity": self.identity, "data": [{"embedding": [1.]} for _ in texts]}
        with tempfile.TemporaryDirectory() as directory:
            aliases = {"_retrieval_api_test.services.retrieval.storage": storage,
                       "_retrieval_api_test.services.retrieval.indexing": indexing}
            with (mock.patch.dict(sys.modules, aliases),
                  mock.patch.object(api, "_data_path", side_effect=lambda name: Path(directory) / name),
                  mock.patch.object(api, "_job_current_config", return_value={"models": ["model"]}),
                  mock.patch.object(api, "_engines", return_value=(Engine(), None))):
                collection = api._store_call("create_collection", "alice", "poll")
                api._store_call("put_document", "alice", collection, "text", ["apple " * 1000])
                job = api._job_create("alice", collection, "model")
                with mock.patch.object(api, "_job_read", wraps=api._job_read) as reads, \
                        mock.patch.object(api.time, "monotonic", return_value=1000.):
                    api._build_job({"models": ["model"]}, "alice", job, collection, "model")
                    self.assertEqual(reads.call_count, 1)
                self.assertEqual(api._job_read("alice", job)["state"], "completed")

    def test_job_quota_reclaims_only_owners_terminal_history(self):
        import services.retrieval.storage as storage
        api = _load_api()
        with tempfile.TemporaryDirectory() as directory:
            with (mock.patch.dict(sys.modules, {"_retrieval_api_test.services.retrieval.storage": storage}),
                  mock.patch.object(api, "_data_path", side_effect=lambda name: Path(directory) / name)):
                collection = api._store_call("create_collection", "alice", "quota")
                db = api._job_connection()
                db.executemany("INSERT INTO external_jobs "
                               "(id,owner,collection_id,model,state,cancel_requested,created,updated,build_id) "
                               "VALUES(?,?,?,?,?,0,?,?,NULL)",
                               [(str(i), "alice", collection, "model", "completed", i, i) for i in range(999)]
                               + [("live", "alice", collection, "model", "running", api.time.time(), api.time.time()),
                                  ("other", "bob", collection, "model", "completed", 0, 0)])
                db.commit()
                db.close()
                ident = api._job_create("alice", collection, "model")
                self.assertEqual(api._job_read("alice", ident)["state"], "queued")
                self.assertEqual(api._job_read("alice", "live")["state"], "running")
                self.assertEqual(api._job_read("bob", "other")["state"], "completed")
                with self.assertRaises(KeyError):
                    api._job_read("alice", "0")

    def test_cli_disable_writes_disabled_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "provider.json"
            env = dict(os.environ, COMFYUI_LLMCLIENT_RETRIEVAL_CONFIG=str(path))
            result = subprocess.run(
                [sys.executable, str(_ROOT / "tools" / "configure_retrieval.py"), "--disable"],
                env=env, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            with mock.patch.dict(os.environ, {"COMFYUI_LLMCLIENT_RETRIEVAL_CONFIG": str(path)}):
                self.assertEqual(provider.load_config(), {"enabled": False, "models": [], "tokens": []})

    def test_missing_or_malformed_config_fails_closed_without_persistence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "provider.json"
            with mock.patch.dict(os.environ, {"COMFYUI_LLMCLIENT_RETRIEVAL_CONFIG": str(path)}):
                self.assertFalse(provider.load_config()["enabled"])
                self.assertFalse(path.exists())
                path.write_text("{bad", encoding="utf-8")
                self.assertFalse(provider.load_config()["enabled"])

    def test_permissions_and_duplicate_credentials_fail_closed(self):
        config = provider.validate_config({
            "enabled": True,
            "models": ["org/model"],
            "tokens": [
                {"owner": "alice", "secret_ref": "retrieval.alice", "permissions": ["inference"]},
                {"owner": "bob", "secret_ref": "retrieval.bob", "permissions": ["collections"]},
            ],
        })
        secrets = {"retrieval.alice": "first-token", "retrieval.bob": "second-token"}
        self.assertEqual(provider.authenticate(config, "Bearer first-token", secrets.get, "inference"), "alice")
        self.assertIsNone(provider.authenticate(config, "Bearer first-token", secrets.get, "collections"))
        self.assertIsNone(provider.authenticate(config, "Bearer wrong", secrets.get, "inference"))
        secrets["retrieval.bob"] = "first-token"
        self.assertIsNone(provider.authenticate(config, "Bearer first-token", secrets.get, "inference"))

    def test_rejects_pathlike_models_and_incomplete_enablement(self):
        for model in ("../secret", "/local/model", "a/../../secret"):
            with self.subTest(model=model), self.assertRaises(ValueError):
                provider.validate_config({"enabled": True, "models": [model], "tokens": []})
        with self.assertRaises(ValueError):
            provider.validate_config({"enabled": True, "models": [], "tokens": []})
        with self.assertRaises(ValueError):
            provider.validate_config({"enabled": True, "models": ["org/model"], "tokens": [
                {"owner": "alice", "secret_ref": "llm.attacker", "permissions": ["inference"]}]})
        with self.assertRaises(ValueError):
            provider.validate_config({"enabled": True, "models": ["org/model"], "tokens": [
                {"owner": "__native_workflows__", "secret_ref": "retrieval.native", "permissions": ["collections"]}]})


class EmbeddingsHTTPTests(AioHTTPTestCase):
    async def get_application(self):
        self.api = _load_api()
        self.config = {"enabled": True, "models": ["org/model"], "tokens": []}
        self.auth = mock.patch.object(self.api, "_authenticate", return_value=(self.config, "alice"))
        self.auth.start()
        self.addCleanup(self.auth.stop)
        routes = web.RouteTableDef()
        self.api.register_routes(routes)
        app = web.Application()
        app.add_routes(routes)
        return app

    async def test_raw_embeddings_and_invalid_output(self):
        def infer(config, model, texts, dimensions, cancel):
            self.assertEqual((model, texts, dimensions), ("org/model", ["a", "b"], None))
            return {"model": model, "data": [
                {"index": 0, "embedding": [0.1, 0.2]}, {"index": 1, "embedding": [0.3, 0.4]}]}
        with mock.patch.object(self.api, "_inference", side_effect=infer):
            response = await self.client.post("/llmclient/v1/embeddings",
                                              json={"model": "org/model", "input": ["a", "b"]})
            self.assertEqual(response.status, 200)
            self.assertEqual([v["index"] for v in (await response.json())["data"]], [0, 1])
        bad = {"model": "org/model", "data": [{"index": 0, "embedding": [float("nan")]}]}
        with mock.patch.object(self.api, "_inference", return_value=bad):
            response = await self.client.post("/llmclient/v1/embeddings",
                                              json={"model": "org/model", "input": "a"})
            self.assertEqual(response.status, 502)
        bad["data"][0]["embedding"] = [0.0, 0.0]
        with mock.patch.object(self.api, "_inference", return_value=bad):
            response = await self.client.post("/llmclient/v1/embeddings",
                                              json={"model": "org/model", "input": "a"})
            self.assertEqual(response.status, 502)
        with mock.patch.object(self.api, "_inference", side_effect=ValueError("unsupported")):
            response = await self.client.post("/llmclient/v1/embeddings",
                                              json={"model": "org/model", "input": "a", "dimensions": 2})
            self.assertEqual(response.status, 400)

    async def test_shared_http_permissions_and_no_storage_for_embeddings(self):
        self.auth.stop()
        config = {"enabled": True, "models": ["org/model"], "tokens": [],
                  "auth_mode": "anonymous", "permissions": ["inference"],
                  "operations": ["inference", "collections", "admin"]}
        from services.retrieval import provider as actual_provider
        with (mock.patch.object(actual_provider, "load_config", return_value=config),
              mock.patch.object(self.api, "_data_path", side_effect=AssertionError("storage touched")),
              mock.patch.object(self.api.sqlite3, "connect", side_effect=AssertionError("database opened")),
              mock.patch.object(self.api, "_inference", return_value={
                  "model": "org/model", "data": [{"index": 0, "embedding": [1.0]}]})):
            response = await self.client.post("/llmclient/v1/embeddings",
                                              headers={"X-Owner": "alice", "X-Forwarded-User": "admin"},
                                              json={"model": "org/model", "input": "a"})
            self.assertEqual(response.status, 200, await response.text())
            response = await self.client.get("/llmclient/v1/collections")
            self.assertEqual(response.status, 401)
            response = await self.client.post("/llmclient/v1/admin/cleanup", json={})
            self.assertEqual(response.status, 401)
            response = await self.client.get("/llmclient/v1/capabilities")
            data = await response.json()
            self.assertTrue(data["embeddings"])
            self.assertFalse(data["collections"])
            self.assertFalse(data["admin"])
            self.assertEqual(data["multimodal"]["external_evidence"], "references")
            self.assertEqual(data["multimodal"]["native_agent_dispatch"]["image"], "conditional")
            self.assertTrue(data["multimodal"]["generation_attachment_dispatch"])
            details = data["multimodal"]["native_agent_dispatch_details"]
            self.assertTrue(details["implemented"])
            self.assertEqual(details["available"], "conditional")
            self.assertEqual(details["provider_compatible"], "checked_per_request")
            self.assertEqual(details["offline_verification"], "fixture_only")
            self.assertFalse(details["live_qualified"])
            self.assertFalse(data["multimodal"]["external_generation_attachment_dispatch"])
            self.assertFalse(data["multimodal"]["native_agent_dispatch"]["audio"])
            self.assertFalse(data["multimodal"]["ocr"])
            config.update(auth_mode="proxy", permissions=["inference", "collections"])
            with mock.patch.object(self.api, "_store_call", return_value=[]) as store:
                for owner in ("alice", "bob"):
                    response = await self.client.get("/llmclient/v1/collections",
                                                     headers={"X-Forwarded-User": owner})
                    self.assertEqual(response.status, 200)
                self.assertEqual([call.args for call in store.call_args_list],
                                 [("list_collections", actual_provider.SHARED_OWNER)] * 2)
            config["operations"] = ["collections"]
            config["models"] = []
            with mock.patch.object(self.api, "_available_models", return_value=[]) as discovery:
                for endpoint in ("models", "capabilities", "status"):
                    response = await self.client.get("/llmclient/v1/" + endpoint)
                    self.assertEqual(response.status, 200, endpoint)
                    if endpoint == "capabilities":
                        data = await response.json()
                        self.assertFalse(data["embeddings"])
                        self.assertTrue(data["collections"])
                        self.assertFalse(data["index"])
                discovery.assert_called_once()
            response = await self.client.post("/llmclient/v1/embeddings",
                                              json={"model": "org/model", "input": "a"})
            self.assertEqual(response.status, 401)

    async def test_denial_and_strict_fields(self):
        self.auth.stop()
        with mock.patch.object(self.api, "_authenticate", return_value=(self.config, None)):
            response = await self.client.post("/llmclient/v1/embeddings", json={})
            self.assertEqual(response.status, 401)
        with mock.patch.object(self.api, "_authenticate", return_value=(self.config, "alice")):
            response = await self.client.post("/llmclient/v1/embeddings",
                                              json={"model": "org/model", "input": "a", "path": "/tmp"})
            self.assertEqual(response.status, 400)
            response = await self.client.post(
                "/llmclient/v1/embeddings",
                data='{"model":"org/model","input":"a","input":"b"}',
                headers={"Content-Type": "application/json"})
            self.assertEqual(response.status, 400)

    async def test_http_authentication_uses_credstore_permissions(self):
        self.auth.stop()
        config = {"enabled": True, "models": ["org/model"], "operations": ["collections"], "tokens": [
            {"owner": "alice", "secret_ref": "retrieval.alice", "permissions": ["collections"]}]}
        root = types.ModuleType("_retrieval_api_test")
        root.__path__ = [str(_ROOT)]
        services = types.ModuleType("_retrieval_api_test.services")
        services.__path__ = [str(_ROOT / "services")]
        retrieval = types.ModuleType("_retrieval_api_test.services.retrieval")
        retrieval.__path__ = [str(_ROOT / "services" / "retrieval")]
        retrieval.provider = provider
        aliases = {module.__name__: module for module in (root, services, retrieval)}
        aliases["_retrieval_api_test.services.retrieval.provider"] = provider
        real_load = provider.load_config
        with (mock.patch.dict(sys.modules, aliases),
              mock.patch.object(provider, "load_config", return_value=config),
              mock.patch.object(self.api.credstore, "get_secret", return_value="correct-token"),
              mock.patch.object(self.api, "_available_models", return_value=[])):
            for endpoint in ("models", "capabilities", "status"):
                response = await self.client.get("/llmclient/v1/" + endpoint,
                                                 headers={"Authorization": "Bearer correct-token"})
                self.assertEqual(response.status, 200, endpoint)
                if endpoint == "capabilities":
                    payload = await response.json()
                    self.assertTrue(payload["collections"])
                    self.assertFalse(payload["embeddings"])
                response = await self.client.get("/llmclient/v1/" + endpoint,
                                                 headers={"Authorization": "Bearer wrong-token"})
                self.assertEqual(response.status, 401, endpoint)
                response = await self.client.get("/llmclient/v1/" + endpoint)
                self.assertEqual(response.status, 401, endpoint)
            config["operations"] = ["inference"]
            response = await self.client.get("/llmclient/v1/status",
                                             headers={"Authorization": "Bearer correct-token"})
            self.assertEqual(response.status, 401)
            config["operations"] = ["collections", "inference"]
            response = await self.client.post("/llmclient/v1/collections/missing/index",
                                              headers={"Authorization": "Bearer correct-token"},
                                              json={"model": "org/model"})
            self.assertEqual(response.status, 401)
            response = await self.client.post("/llmclient/v1/collections/missing/search",
                                              headers={"Authorization": "Bearer correct-token"},
                                              json={"model": "org/model", "mode": "semantic", "query": "q"})
            self.assertEqual(response.status, 401)
            config["tokens"][0]["permissions"].append("inference")
            response = await self.client.get("/llmclient/v1/status",
                                             headers={"Authorization": "Bearer correct-token"})
            self.assertEqual(response.status, 200)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "missing.json"
                with (mock.patch.dict(os.environ, {"COMFYUI_LLMCLIENT_RETRIEVAL_CONFIG": str(path)}),
                      mock.patch.object(provider, "load_config", side_effect=real_load)):
                    response = await self.client.get("/llmclient/v1/status")
                    self.assertEqual(response.status, 404)
                    self.assertEqual(list(Path(directory).iterdir()), [])

    async def test_alias_uses_canonical_installed_directory(self):
        import services.retrieval.models as models
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = root / "llm_embeddings" / "Qwen3-Embedding-0.6B"
            model_dir.mkdir(parents=True)
            for name in ("config.json", "tokenizer.json", "model.safetensors"):
                (model_dir / name).write_bytes(b"{}")
            with (mock.patch.dict(sys.modules, {"_retrieval_api_test.services.retrieval.models": models}),
                  mock.patch.object(self.api.documents, "model_root", return_value=root / "llm_embeddings")):
                registry = self.api._registry({"models": ["qwen3-embedding-0.6b"]})
                self.assertEqual(Path(registry.lookup("qwen3-embedding-0.6b").path), model_dir)
                metadata = self.api._available_models({"models": ["qwen3-embedding-0.6b"]})
                alias = next(item for item in metadata if item["id"] == "qwen3-embedding-0.6b")
                self.assertTrue(alias["installed"] and alias["externally_enabled"])
                self.assertTrue(alias["revision"])
                self.assertNotIn(str(root), str(metadata))

    async def test_rerank_and_unavailable_by_default(self):
        with mock.patch.object(self.api, "_rerank", return_value={
                "model": "org/model", "results": [{"index": 1, "relevance_score": 0.8}]}):
            response = await self.client.post("/llmclient/v1/rerank", json={
                "model": "org/model", "query": "q", "documents": ["a", "b"], "top_n": 1})
            self.assertEqual(response.status, 200)
            self.assertEqual((await response.json())["results"][0]["index"], 1)
        with mock.patch.object(self.api, "_authenticate", return_value=(
                {"enabled": False, "models": [], "tokens": []}, None)):
            response = await self.client.get("/llmclient/v1/status")
            self.assertEqual(response.status, 404)

    async def test_overload_is_rejected(self):
        with mock.patch.object(self.api, "_io_task",
                               side_effect=RuntimeError("queue full")):
            response = await self.client.get("/llmclient/v1/status")
            self.assertEqual(response.status, 503)

    async def test_capabilities_and_runtime_status_are_bounded(self):
        fake = types.SimpleNamespace(
            runtime=types.SimpleNamespace(stats=lambda: {"resident": 1, "active": 1, "estimated_bytes": 42}),
            cache=types.SimpleNamespace(stats=lambda: {"entries": 2, "hits": 3, "misses": 4}))
        with mock.patch.object(self.api, "_ENGINE_STATE", ("key", fake, None)):
            response = await self.client.get("/llmclient/v1/status")
            self.assertEqual((await response.json())["runtime"]["active"], 1)
            response = await self.client.get("/llmclient/v1/capabilities")
            payload = await response.json()
            self.assertEqual(payload["limits"]["json_bytes"], 1024 * 1024)
            self.assertEqual(payload["job_cancellation"], "transactional")

    async def test_collection_owner_isolation_and_upload(self):
        from services.retrieval.storage import RetrievalStore
        with tempfile.TemporaryDirectory() as directory:
            def call(method, *args):
                store = RetrievalStore(Path(directory) / "store.sqlite3")
                try:
                    return getattr(store, method)(*args)
                finally:
                    store.close()
            with mock.patch.object(self.api, "_store_call", side_effect=call):
                response = await self.client.post("/llmclient/v1/collections", json={"name": "test"})
                self.assertEqual(response.status, 201)
                ident = (await response.json())["id"]
                url = "/llmclient/v1/collections/" + ident
                response = await self.client.post(url + "/documents",
                                                  json={"source": "note", "text": "Hello"})
                self.assertEqual(response.status, 201)
                doc_id = (await response.json())["id"]
                response = await self.client.put(url + "/documents/" + doc_id,
                                                 json={"source": "note", "text": "Updated"})
                self.assertEqual(response.status, 200)
                response = await self.client.get(url + "/documents/" + doc_id)
                self.assertEqual((await response.json())["pages"][0]["text"], "Updated")
                form = FormData()
                form.add_field("file", b"Uploaded text", filename="note.txt",
                               content_type="text/plain")
                response = await self.client.post(url + "/documents", data=form)
                self.assertEqual(response.status, 201)
                response = await self.client.get(url + "/documents")
                self.assertEqual(len((await response.json())["data"]), 2)
                with mock.patch.object(self.api, "_authenticate", return_value=(self.config, "bob")):
                    response = await self.client.get(url)
                    self.assertEqual(response.status, 404)

    async def test_index_job_and_search_with_real_storage(self):
        import services.retrieval.indexing as indexing
        import services.retrieval.storage as storage
        search_module = importlib.import_module("services.retrieval.search")

        class Engine:
            identity = "fake-revision"
            max_tokens = 256

            def compatibility_identity(self, model, **kwargs):
                return self.identity

            @contextmanager
            def session(self, model, **kwargs):
                yield self

            def count(self, text):
                return len(text)

            def embed(self, model, texts, **kwargs):
                if getattr(self, "fail_once", False):
                    self.fail_once = False
                    raise RuntimeError("fixture interruption")
                return {"identity": "fake-revision", "model": model,
                        "data": [{"index": i, "embedding": [1.0, 0.0]}
                                 for i in range(len(texts))]}

            def token_count(self, model, texts, **kwargs):
                return {"counts": [len(text) for text in texts], "max_tokens": 256}

        class Ranker:
            def rerank(self, model, query, texts, **kwargs):
                return {"model": model, "results": [{"index": 0, "relevance_score": 0.9}]}

        with tempfile.TemporaryDirectory() as directory:
            aliases = {
                "_retrieval_api_test.services.retrieval.storage": storage,
                "_retrieval_api_test.services.retrieval.indexing": indexing,
                "_retrieval_api_test.services.retrieval.search": search_module,
            }
            with (mock.patch.dict(sys.modules, aliases),
                  mock.patch.object(self.api, "_data_path", side_effect=lambda name: Path(directory) / name),
                  mock.patch.object(self.api, "_job_current_config", return_value=self.config),
                  mock.patch.object(self.api, "_engines", return_value=(Engine(), Ranker()))):
                self.config["models"].append("org/rank")
                response = await self.client.post("/llmclient/v1/collections", json={"name": "index"})
                ident = (await response.json())["id"]
                url = "/llmclient/v1/collections/" + ident
                response = await self.client.post(url + "/documents",
                                                  json={"source": "test", "text": "hello world"})
                self.assertEqual(response.status, 201)
                response = await self.client.post(url + "/index", json={
                    "model": "org/model", "config": {"embedding": {"cuda_device": "cuda:0"}}})
                self.assertEqual(response.status, 400)
                db = self.api._job_connection()
                try:
                    self.assertEqual(db.execute("SELECT count(*) FROM external_jobs").fetchone()[0], 0)
                finally:
                    db.close()
                original_build = indexing.build_index
                observed = []
                def record_build(*args, **kwargs):
                    observed.append(kwargs)
                    return original_build(*args, **kwargs)
                with mock.patch.object(indexing, "build_index", side_effect=record_build):
                    response = await self.client.post(url + "/index", json={
                        "model": "org/model", "config": {
                            "embedding": {"device": "CPU"},
                            "retrieval": {"chunk_size": 128, "chunk_overlap": 16}}})
                    self.assertEqual(response.status, 202)
                    job_id = (await response.json())["id"]
                    tasks = list(self.api._JOB_TASKS)
                    if tasks:
                        await asyncio.gather(*tasks)
                self.assertEqual((observed[0]["target_chars"], observed[0]["overlap_chars"]), (128, 16))
                options = self.api._job_options("alice", job_id)
                self.assertEqual(options["identity"], "fake-revision")
                self.assertEqual(options["retrieval"], {"chunk_size": 128, "chunk_overlap": 16})
                self.assertNotIn("cuda_device", json.dumps(options))
                response = await self.client.get("/llmclient/v1/jobs/" + job_id)
                self.assertEqual((await response.json())["state"], "completed")
                engine = self.api._engines()[0]
                original_identity = engine.identity
                def changed_policy(owner, model):
                    engine.identity = "different-revision"
                    return self.config
                with mock.patch.object(self.api, "_job_current_config", side_effect=changed_policy):
                    response = await self.client.post(url + "/index", json={"model": "org/model"})
                    self.assertEqual(response.status, 202)
                    changed_id = (await response.json())["id"]
                    await asyncio.gather(*list(self.api._JOB_TASKS))
                engine.identity = original_identity
                response = await self.client.get("/llmclient/v1/jobs/" + changed_id)
                self.assertEqual((await response.json())["state"], "failed")
                response = await self.client.post("/llmclient/v1/collections", json={"name": "resume"})
                resume_collection = (await response.json())["id"]
                resume_url = "/llmclient/v1/collections/" + resume_collection
                await self.client.post(resume_url + "/documents", json={"source": "s", "text": "resume data"})
                engine.fail_once = True
                request = {"model": "org/model", "config": {"retrieval": {
                    "chunk_size": 128, "chunk_overlap": 16}}}
                response = await self.client.post(resume_url + "/index", json=request)
                first_job = (await response.json())["id"]
                await asyncio.gather(*list(self.api._JOB_TASKS))
                response = await self.client.get("/llmclient/v1/jobs/" + first_job)
                self.assertEqual((await response.json())["state"], "failed")
                db = self.api._job_connection(initialize=False)
                try:
                    first_build = db.execute("SELECT id FROM builds WHERE collection_id=?",
                                             (resume_collection,)).fetchone()[0]
                finally:
                    db.close()
                response = await self.client.post(resume_url + "/index", json=request)
                resumed_job = (await response.json())["id"]
                await asyncio.gather(*list(self.api._JOB_TASKS))
                response = await self.client.get("/llmclient/v1/jobs/" + resumed_job)
                resumed = await response.json()
                self.assertEqual((resumed["state"], resumed["build_id"]), ("completed", first_build))
                from services.retrieval import settings
                policy = settings.load_settings()
                def tighten_policy(owner, model):
                    policy["retrieval"] = {"limits": {"chunk_size": 64}}
                    return self.config
                with mock.patch.object(settings, "load_settings", return_value=policy), \
                        mock.patch.object(self.api, "_job_current_config", side_effect=tighten_policy):
                    response = await self.client.post(resume_url + "/index", json=request)
                    self.assertEqual(response.status, 202)
                    denied_job = (await response.json())["id"]
                    await asyncio.gather(*list(self.api._JOB_TASKS))
                response = await self.client.get("/llmclient/v1/jobs/" + denied_job)
                self.assertEqual((await response.json())["state"], "failed")
                with mock.patch.object(search_module, "search", wraps=search_module.search) as searched:
                    response = await self.client.post(url + "/search",
                                                      json={"query": "hello", "mode": "lexical"})
                self.assertEqual(searched.call_args.kwargs["candidate_limit"], 40)
                self.assertEqual(searched.call_args.kwargs["lexical_candidates"], 40)
                self.assertEqual(response.status, 200)
                self.assertEqual((await response.json())["data"][0]["text"], "hello world")
                from services.retrieval import settings
                trusted = settings.load_settings()
                trusted["verification"] = {"profiles": {"check": {
                    "resource_policy": "operator_isolated", "max_context": 16384,
                    "external_enabled": True, "model": {"base_url": "http://fixture", "model": "fixture"},
                    "model_config": {"max_output_tokens": 64}}}}
                async def verify(query, candidates, options, cancel=None):
                    return {"status": "ok", "selected_indices": [0], "candidates": [
                        {"index": 0, "status": "verified", "classification": "supporting",
                         "quotes": ["hello"]}]}
                with mock.patch.object(settings, "load_settings", return_value=trusted), \
                        mock.patch.object(self.api, "_verify_evidence", side_effect=verify):
                    response = await self.client.post(url + "/search", json={
                        "query": "hello", "mode": "lexical", "limit": 1,
                        "config": {"verification": {"profile": "check", "max_candidates": 3}}})
                    self.assertEqual(response.status, 200, await response.text())
                    verified = await response.json()
                    self.assertEqual(verified["data"][0]["text"], "hello world")
                    self.assertEqual(verified["data"][0]["evidence_role"], "primary")
                    self.assertEqual(verified["data"][0]["verification"]["classification"], "supporting")
                    self.assertEqual(verified["verification"]["coverage"]["covered_candidates"], 1)
                with mock.patch.object(self.api, "_verify_evidence", side_effect=AssertionError(
                        "ordinary search cannot invoke a verifier")) as no_verify:
                    for mode in ("hybrid", "hybrid_rerank"):
                        body = {"query": "hello", "mode": mode, "model": "org/model",
                                "filters": {"source": "test", "page": 1},
                                "exact_phrase": True, "lexical_candidates": 10, "semantic_candidates": 10,
                                "neighbors": 1, "context_bytes": 100, "context_tokens": 100, "passage_limit": 5}
                        if mode == "hybrid_rerank":
                            body["rerank_model"] = "org/rank"
                        response = await self.client.post(url + "/search", json=body)
                        self.assertEqual(response.status, 200, await response.text())
                        unverified = await response.json()
                        self.assertTrue(unverified["data"])
                        self.assertNotIn("verification", unverified)
                        self.assertNotIn("verification", unverified["data"][0])
                    no_verify.assert_not_called()
                self.assertEqual(response.status, 200)
                ranked = await response.json()
                self.assertEqual(ranked["data"][0]["rerank_score"], 0.9)
                self.assertTrue(ranked["data"][0]["passage_id"])
                self.assertTrue(ranked["index"]["ready"])
                self.assertTrue(ranked["index"]["coverage"]["complete"])
                response = await self.client.post(url + "/search", json={
                    "query": "hello", "mode": "semantic", "model": "org/model"})
                self.assertEqual(response.status, 200)
                self.assertEqual((await response.json())["data"][0]["text"], "hello world")
                with mock.patch.object(self.api, "_authenticate", return_value=(self.config, "bob")):
                    response = await self.client.get("/llmclient/v1/jobs/" + job_id)
                    self.assertEqual(response.status, 404)
                    response = await self.client.delete("/llmclient/v1/jobs/" + job_id)
                    self.assertEqual(response.status, 404)

    async def test_job_cancel_is_durable_and_prevents_build(self):
        import services.retrieval.indexing as indexing
        import services.retrieval.storage as storage
        started, release = threading.Event(), threading.Event()

        class Engine:
            identity = "fake-revision"
            max_tokens = 256

            def compatibility_identity(self, model, **kwargs):
                return self.identity

            @contextmanager
            def session(self, model, **kwargs):
                started.set()
                release.wait(5)
                yield self

            def count(self, text):
                return len(text)

            def embed(self, model, texts, **kwargs):
                return {"identity": "fake-revision", "model": model,
                        "data": [{"index": i, "embedding": [1.0]} for i in range(len(texts))]}
            def token_count(self, model, texts, **kwargs):
                return {"counts": [len(text) for text in texts], "max_tokens": 256}

        with tempfile.TemporaryDirectory() as directory:
            aliases = {"_retrieval_api_test.services.retrieval.storage": storage,
                       "_retrieval_api_test.services.retrieval.indexing": indexing}
            with (mock.patch.dict(sys.modules, aliases),
                  mock.patch.object(self.api, "_data_path", side_effect=lambda name: Path(directory) / name),
                  mock.patch.object(self.api, "_job_current_config", return_value=self.config),
                  mock.patch.object(self.api, "_engines", return_value=(Engine(), None))):
                response = await self.client.post("/llmclient/v1/collections", json={"name": "index"})
                ident = (await response.json())["id"]
                url = "/llmclient/v1/collections/" + ident
                await self.client.post(url + "/documents", json={"source": "test", "text": "hello"})
                response = await self.client.post(url + "/index", json={"model": "org/model"})
                job_id = (await response.json())["id"]
                try:
                    self.assertTrue(await asyncio.to_thread(started.wait, 5))
                    response = await self.client.delete("/llmclient/v1/jobs/" + job_id)
                    self.assertEqual((await response.json())["cancel_requested"], 1)
                finally:
                    release.set()
                tasks = list(self.api._JOB_TASKS)
                if tasks:
                    await asyncio.gather(*tasks)
                response = await self.client.get("/llmclient/v1/jobs/" + job_id)
                self.assertEqual((await response.json())["state"], "cancelled")
                response = await self.client.get(url)
                self.assertIsNone((await response.json())["active_build"])

    async def test_publication_cancel_and_completion_are_serialized(self):
        import services.retrieval.indexing as indexing
        import services.retrieval.storage as storage

        class Engine:
            identity = "fence-revision"
            max_tokens = 256
            def compatibility_identity(self, model, **kwargs):
                return self.identity
            @contextmanager
            def session(self, model, **kwargs):
                yield self
            def count(self, text):
                return len(text)
            def embed(self, model, texts, **kwargs):
                return {"model": model, "identity": self.identity,
                        "data": [{"index": i, "embedding": [1.0]} for i in range(len(texts))]}

        with tempfile.TemporaryDirectory() as directory:
            aliases = {"_retrieval_api_test.services.retrieval.storage": storage,
                       "_retrieval_api_test.services.retrieval.indexing": indexing}
            with (mock.patch.dict(sys.modules, aliases),
                  mock.patch.object(self.api, "_data_path", side_effect=lambda name: Path(directory) / name),
                  mock.patch.object(self.api, "_job_current_config", return_value=self.config),
                  mock.patch.object(self.api, "_engines", return_value=(Engine(), None))):
                async def make_collection():
                    response = await self.client.post("/llmclient/v1/collections", json={"name": "fence"})
                    url = "/llmclient/v1/collections/" + (await response.json())["id"]
                    response = await self.client.post(url + "/documents", json={"source": "s", "text": "hello"})
                    self.assertEqual(response.status, 201)
                    return url

                # Pause after inference, before the publication transaction.
                url = await make_collection()
                entered, release = threading.Event(), threading.Event()
                original_vectors = indexing._vectors
                def paused_vectors(*args):
                    result = original_vectors(*args)
                    entered.set()
                    release.wait(5)
                    return result
                with mock.patch.object(indexing, "_vectors", side_effect=paused_vectors):
                    response = await self.client.post(url + "/index", json={"model": "org/model"})
                    job_id = (await response.json())["id"]
                    try:
                        self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                        response = await self.client.delete("/llmclient/v1/jobs/" + job_id)
                        self.assertEqual((await response.json())["state"], "cancelled")
                    finally:
                        release.set()
                    tasks = list(self.api._JOB_TASKS)
                    if tasks:
                        await asyncio.gather(*tasks)
                response = await self.client.get(url)
                self.assertIsNone((await response.json())["active_build"])
                response = await self.client.get("/llmclient/v1/jobs/" + job_id)
                self.assertEqual((await response.json())["state"], "cancelled")

                # Pause while holding the publication write transaction. A
                # concurrent cancellation must observe committed completion.
                url = await make_collection()
                entered, release, cancel_entered = threading.Event(), threading.Event(), threading.Event()
                original_build = indexing.build_index
                original_read = self.api._job_read
                def hooked_build(*args, **kwargs):
                    fence = kwargs["before_publish"]
                    def paused_fence(store, build_id):
                        entered.set()
                        release.wait(5)
                        fence(store, build_id)
                    kwargs["before_publish"] = paused_fence
                    return original_build(*args, **kwargs)
                def observed_read(owner, ident, cancel=False):
                    if cancel:
                        cancel_entered.set()
                    return original_read(owner, ident, cancel)
                with (mock.patch.object(indexing, "build_index", side_effect=hooked_build),
                      mock.patch.object(self.api, "_job_read", side_effect=observed_read)):
                    response = await self.client.post(url + "/index", json={"model": "org/model"})
                    job_id = (await response.json())["id"]
                    try:
                        self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                        cancellation = asyncio.create_task(self.client.delete("/llmclient/v1/jobs/" + job_id))
                        self.assertTrue(await asyncio.to_thread(cancel_entered.wait, 5))
                        self.assertFalse(cancellation.done())
                    finally:
                        release.set()
                    response = await cancellation
                    payload = await response.json()
                    self.assertEqual(payload["state"], "completed")
                    self.assertEqual(payload["cancel_requested"], 0)
                    tasks = list(self.api._JOB_TASKS)
                    if tasks:
                        await asyncio.gather(*tasks)
                response = await self.client.get(url)
                self.assertEqual((await response.json())["active_build"], payload["build_id"])
                # Reusing an already-ready index must commit job completion too.
                response = await self.client.post(url + "/index", json={"model": "org/model"})
                reused_job = (await response.json())["id"]
                tasks = list(self.api._JOB_TASKS)
                if tasks:
                    await asyncio.gather(*tasks)
                response = await self.client.delete("/llmclient/v1/jobs/" + reused_job)
                reused = await response.json()
                self.assertEqual((reused["state"], reused["build_id"]), ("completed", payload["build_id"]))

                # An abandoned running record survives reopening and is durably interrupted.
                import sqlite3
                db = sqlite3.connect(str(Path(directory) / "retrieval.sqlite3"))
                db.execute("INSERT INTO external_jobs "
                           "(id,owner,collection_id,model,state,cancel_requested,created,updated,build_id) "
                           "VALUES(?,?,?,?,?,0,?,?,NULL)",
                           ("abandoned", "alice", url.rsplit("/", 1)[-1], "org/model", "running", 1, 1))
                db.commit()
                db.close()
                response = await self.client.get("/llmclient/v1/jobs/abandoned")
                self.assertEqual((await response.json())["state"], "interrupted")
                db = sqlite3.connect(str(Path(directory) / "retrieval.sqlite3"))
                self.assertEqual(db.execute("SELECT state FROM external_jobs WHERE id='abandoned'").fetchone()[0],
                                 "interrupted")
                db.close()


if __name__ == "__main__":
    unittest.main()
