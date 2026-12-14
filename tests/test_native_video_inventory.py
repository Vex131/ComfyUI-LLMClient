"""Read-only investigation safety, not native video qualification."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from tests import qualify_native_video_inventory as inventory


class InventoryTests(unittest.TestCase):
    def test_allowlist_excludes_secrets_paths_and_arbitrary_configuration(self):
        value = {
            "api_key": "PRIVATE_SECRET",
            "model_path": "PRIVATE_PATH",
            "vision": {"enabled": True, "encoder": "C:\\PRIVATE_ENCODER",
                       "profile": "profile-v1", "private_setting": "PRIVATE_CONFIG"},
            "videos": False,
        }
        result = inventory.sanitized(value)
        self.assertEqual(result, {"vision": {"enabled": True, "profile": "profile-v1"},
                                  "videos": False})
        self.assertNotIn("PRIVATE", json.dumps(result))

    def test_bounded_strings_and_lists(self):
        self.assertEqual(len(inventory.sanitized("x" * 1000)), 256)
        self.assertEqual(len(inventory.sanitized(["mp4"] * 1000)), 64)
        self.assertEqual(inventory.sanitized(["https://private", "/private", "mp4"]), ["mp4"])


class InventoryRequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_unknown_or_malformed_router_metadata_never_authorizes_props(self):
        for listing in (None, {}, {"data": []}, {"data": [{"id": "fixture"}]}):
            with self.subTest(listing=listing), tempfile.TemporaryDirectory() as temporary:
                host = Path(temporary)
                directory = host / "user/llmclient"
                directory.mkdir(parents=True)
                (directory / "providers.json").write_text(json.dumps({
                    "http://router.invalid/v1": {"profile": "llamacpp", "models": []}
                }), encoding="utf-8")
                getter = AsyncMock(return_value=listing)
                with patch.object(inventory, "HOST", host), \
                        patch.object(inventory.client, "resolve_key", return_value=""), \
                        patch.object(inventory.client, "_get_json", getter):
                    report = await inventory.inspect()
                self.assertIsNone(report["providers"][0]["router"])
                self.assertTrue(all(not call.args[1].endswith("/props")
                                    for call in getter.call_args_list))

    async def test_strata_precedence_and_llama_router_never_model_props(self):
        with tempfile.TemporaryDirectory() as temporary:
            host = Path(temporary)
            directory = host / "user/llmclient"
            directory.mkdir(parents=True)
            (directory / "providers.json").write_text(json.dumps({
                "http://strata.invalid/v1": {"profile": "strata", "models": [{"id": "fixture"}]},
                "http://router.invalid/v1": {"profile": "llamacpp", "models": []},
            }), encoding="utf-8")
            router = {"data": [{"id": "fixture", "status": {"value": "loaded"}}]}

            async def metadata(session, url, headers):
                if url.endswith("/v1/models"):
                    return {"data": [{"id": "fixture"}]}
                if url == "http://strata.invalid/health":
                    return {"service": "strata", "images": True, "api_key": "PRIVATE_SECRET"}
                if url.endswith("/models"):
                    return router
                if url == "http://strata.invalid/props":
                    return {"build_info": "Strata fixture", "model_path": "PRIVATE_PATH"}
                return None

            getter = AsyncMock(side_effect=metadata)
            with patch.object(inventory, "HOST", host), \
                    patch.object(inventory.client, "resolve_key", return_value="PRIVATE_KEY"), \
                    patch.object(inventory.client, "_get_json", getter):
                report = await inventory.inspect()
            urls = [call.args[1] for call in getter.call_args_list]
            self.assertNotIn("http://router.invalid/props", urls)
            self.assertNotIn("http://strata.invalid/models", urls)
            self.assertEqual(report["providers"][0]["props"], {"build_info": "Strata fixture"})
            self.assertTrue(report["providers"][1]["router"])
            self.assertFalse(report["providers"][0]["router"])
            serialized = json.dumps(report)
            for private in ("PRIVATE_", "strata.invalid", "router.invalid"):
                self.assertNotIn(private, serialized)
            self.assertTrue(all(url.endswith(("/models", "/health", "/props")) for url in urls))
