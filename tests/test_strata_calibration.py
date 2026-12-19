"""Strata's version-bound completed usage is not its text-only counter."""
import tempfile
import time
import unittest
import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from providers import accounting, discovery
from providers.adapters import strata
from providers.state import _instance_key, _native_instances
from tests.test_production_calibration import Response, Session


BASE = "http://127.0.0.1:19000/v1"
MODEL = "vision-model"


def metadata():
    return (
        {"service": "strata", "family": "qwen4", "images": True, "model": MODEL},
        {"build_info": "Strata 0.1.77", "model_alias": MODEL,
         "modalities": {"vision": True}, "chat_template": "template-v1"},
        {"service": "strata", "model": MODEL, "engine": "0.1.77",
         "vision": {"enabled": True}},
    )


class StrataCalibrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.config = patch.dict("sys.modules", config=SimpleNamespace(
            CACHE_PATH=self.directory.name + "/providers.json",
            cached_models=lambda _: [{"id": MODEL, "vision": None}]))
        self.config.start()
        self.addCleanup(self.config.stop)
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(_native_instances.pop, _instance_key(BASE, ""), None)
        self.health, self.props, self.status = metadata()
        self.listed_metadata = {"id": MODEL}
        await self.discover()

    async def discover(self):
        model_metadata = dict(self.listed_metadata)
        class Models:
            status = 200
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                pass
            async def json(self, **kwargs):
                return {"data": [model_metadata]}
        class Listing:
            def get(self, *args, **kwargs):
                return Models()
        async def get(session, url, headers):
            return {"/health": self.health, "/props": self.props,
                    "/v1/status": self.status}.get(url.removeprefix(BASE.removesuffix("/v1")))
        return await discovery.probe(Listing(), BASE, "", _get_json=get)

    def test_expanded_inclusive_usage_with_cache(self):
        contract = accounting.completed_input_contract(BASE, "", MODEL)
        self.assertTrue(contract.visual_expansion and contract.includes_cached)
        self.assertEqual(contract.occupied_field, "prompt_tokens")
        result = contract.normalize({
            "prompt_tokens": 500, "completion_tokens": 2, "total_tokens": 502,
            "prompt_tokens_details": {"cached_tokens": 480}})
        self.assertEqual(result, {"occupied": 500, "cached": 480, "output": 2})
        # Valid supported top-level cache alias, not mandatory OpenAI nesting.
        self.assertEqual(contract.normalize({
            "prompt_tokens": 500, "completion_tokens": 2, "total_tokens": 502,
            "prompt_cache_hit_tokens": 480}), result)

    def test_malformed_contradictory_and_missing_usage(self):
        contract = accounting.completed_input_contract(BASE, "", MODEL)
        valid = {"prompt_tokens": 500, "completion_tokens": 2, "total_tokens": 502,
                 "prompt_tokens_details": {"cached_tokens": 480}}
        for invalid in (
            dict(valid, prompt_tokens=True), dict(valid, total_tokens=501),
            dict(valid, prompt_cache_hit_tokens=479),
            dict(valid, input_tokens=20),  # inclusive alias cannot mean fresh tokens
            dict(valid, prompt_tokens_details={"cached_tokens": 501}),
            dict(valid, prompt_tokens_details="480"),
            dict(valid, cache_write_tokens=21),
            {"prompt_tokens": 500, "completion_tokens": 2, "total_tokens": 502},
            {"input_tokens": 20, "cache_read_input_tokens": 480},
        ):
            with self.subTest(invalid=invalid):
                self.assertIsNone(contract.normalize(invalid))

    async def test_name_positive_deltas_and_benchmark_flag_do_not_qualify(self):
        for field, value in (("engine", "0.1.78"), ("engine", None)):
            self.status[field] = value
            await self.discover()
            instance = _native_instances[_instance_key(BASE, "")]
            instance["verified_visual_usage"] = {MODEL: instance["generation"]}
            self.assertIsNone(accounting.completed_input_contract(BASE, "", MODEL))
            result = await accounting.calibrate_frame(Session(), BASE, "", MODEL,
                                                       {"type": "image_url"}, 768, 326)
            self.assertEqual(result["probe_requests"], 0)
        self.assertIsNone(accounting.completed_input_contract("http://unknown/v1", "", MODEL))

    async def test_applicability_requires_all_metadata_and_model(self):
        health, props, status = metadata()
        for source, key, invalid in (
            (health, "family", "unknown"), (health, "images", False),
            (props, "build_info", "Strata 0.1.78"), (props, "chat_template", ""),
            (status, "model", "other"), (status, "vision", {"enabled": False}),
        ):
            original = source[key]
            source[key] = invalid
            self.assertIsNone(strata.completed_contract(health, props, status, MODEL))
            source[key] = original

    async def test_fresh_probe_immediate_use_and_refresh_reuse(self):
        estimator = accounting.visual_estimator(BASE, "", MODEL)
        other_estimator = accounting.visual_estimator(BASE, "", MODEL)
        self.assertEqual(estimator(768, 326, 768), 768)
        self.assertEqual(other_estimator(768, 326, 768), 768)
        session = Session()
        result = await accounting.calibrate_frame(session, BASE, "", MODEL,
                                                   {"type": "image_url"}, 768, 326)
        self.assertEqual(result["probe_requests"], 6)
        self.assertEqual(estimator(768, 326, 768), 600)
        self.assertEqual(other_estimator(768, 326, 768), 600)
        first_revision = accounting._production_revision(BASE, "", MODEL)
        await self.discover()
        self.assertEqual(accounting._production_revision(BASE, "", MODEL), first_revision)
        self.assertEqual((await accounting.calibrate_frame(
            session, BASE, "", MODEL, {"type": "image_url"}, 768, 326))["probe_requests"], 0)
        self.assertEqual(len(session.bodies), 6)
        self.assertEqual(estimator.status(768, 326, 768)["confidence"], "empirical")
        self.props["chat_template"] = "template-v2"
        await self.discover()
        self.assertNotEqual(accounting._production_revision(BASE, "", MODEL), first_revision)
        self.assertEqual(estimator(768, 326, 768), 768)

    async def test_placeholder_only_usage_fails_scaling(self):
        class PlaceholderResponse(Response):
            async def json(self, **kwargs):
                return {"usage": {"prompt_tokens": 20, "completion_tokens": 1,
                                  "total_tokens": 21, "prompt_tokens_details": {"cached_tokens": 0}}}
        class PlaceholderSession(Session):
            def post(self, url, **kwargs):
                self.bodies.append(kwargs["json"])
                return PlaceholderResponse(kwargs["json"])
        session = PlaceholderSession()
        result = await accounting.calibrate_frame(session, BASE, "", MODEL,
                                                   {"type": "image_url"}, 768, 326)
        self.assertEqual(result, {"reason": "contradictory_scaling", "probe_requests": 6})
        revision = accounting._production_revision(BASE, "", MODEL)
        self.assertIsNone(accounting.production_saved(BASE, MODEL, 768, 326, revision))

    async def test_cache_identity_partial_expiry_and_stale_metadata(self):
        revision = accounting._production_revision(BASE, "", MODEL)
        accounting._production_store(BASE, MODEL, 768, 326, 321, revision)
        for base, model, width in ((BASE + "/other", MODEL, 768),
                                   (BASE, MODEL + "-other", 768), (BASE, MODEL, 767)):
            self.assertIsNone(accounting.production_saved(base, model, width, 326, revision))
        self.assertEqual(accounting._revision_ttl(revision), accounting._PRODUCTION_TTL)
        with patch.object(accounting.time, "time", return_value=time.time() + 4 * 86400):
            self.assertIsNone(accounting.production_saved(BASE, MODEL, 768, 326, revision))
        instance = _native_instances[_instance_key(BASE, "")]
        instance["expires"] = 0
        self.assertIsNone(accounting.completed_input_contract(BASE, "", MODEL))

    async def test_known_processor_without_weight_revision_still_expires_early(self):
        self.listed_metadata["vision_processor_revision"] = "processor-v1"
        await self.discover()
        with patch.dict("sys.modules", config=SimpleNamespace(
                cached_models=lambda _: [{"id": MODEL, "vision_processor_revision": "processor-v1"}])):
            revision = accounting._production_revision(BASE, "", MODEL)
            self.assertEqual(accounting._revision_ttl(revision), accounting._PRODUCTION_TTL)

    async def test_live_revisions_override_stale_persisted_metadata(self):
        persisted = {"id": MODEL, "revision": "old-weight", "vision_processor_revision": "old-processor"}
        with patch.dict("sys.modules", config=SimpleNamespace(
                CACHE_PATH=self.directory.name + "/providers.json", cached_models=lambda _: [persisted])):
            self.listed_metadata.update(persisted)
            await self.discover()
            original = accounting._production_revision(BASE, "", MODEL)
            self.assertGreater(accounting._revision_ttl(original), accounting._PRODUCTION_TTL)
            accounting._production_store(BASE, MODEL, 768, 326, 321, original)
            estimator = accounting.visual_estimator(BASE, "", MODEL)
            self.assertEqual(estimator(768, 326, 768), 321)
            for field in ("revision", "vision_processor_revision"):
                self.listed_metadata.update(persisted)
                self.listed_metadata[field] = "new"
                await self.discover()  # lazy re-probe does not rewrite persisted cache
                self.assertNotEqual(accounting._production_revision(BASE, "", MODEL), original)
                self.assertEqual(estimator(768, 326, 768), 768)
                del self.listed_metadata[field]
                await self.discover()
                self.assertEqual(accounting._revision_ttl(
                    accounting._production_revision(BASE, "", MODEL)), accounting._PRODUCTION_TTL)
                self.assertEqual(estimator(768, 326, 768), 768)

    async def test_concurrent_discovery_never_publishes_partial_contract(self):
        entered, release = asyncio.Event(), asyncio.Event()
        health, props, status = metadata()
        class Models:
            status = 200
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                pass
            async def json(self, **kwargs):
                return {"data": [{"id": MODEL, "revision": "pending-weight"}]}
        class Listing:
            def get(self, *args, **kwargs):
                return Models()
        async def pending_get(session, url, headers):
            if url.endswith("/v1/status"):
                entered.set()
                await release.wait()
                return status
            return health if url.endswith("/health") else props if url.endswith("/props") else None
        task = asyncio.create_task(discovery.probe(Listing(), BASE, "", _get_json=pending_get))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            # A concurrent generic discovery removes the old entry.
            async def generic_get(*args):
                return None
            class GenericModels(Models):
                async def json(self, **kwargs):
                    return {"data": [{"id": MODEL}]}
            class GenericListing:
                def get(self, *args, **kwargs):
                    return GenericModels()
            await discovery.probe(GenericListing(), BASE, "", _get_json=generic_get)
            self.assertNotIn(_instance_key(BASE, ""), _native_instances)
            release.set()
            self.assertTrue((await task)["ok"])
            instance = _native_instances[_instance_key(BASE, "")]
            self.assertEqual(instance["model_metadata"][MODEL]["revision"], "pending-weight")
            self.assertIsNotNone(accounting.completed_input_contract(BASE, "", MODEL))
        finally:
            release.set()
            await task
