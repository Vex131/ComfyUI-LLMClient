"""Mock HTTP servers exercise the unload protocol, not actual GPU allocations."""
import asyncio
import unittest
from unittest.mock import patch

from aiohttp import web
from providers import client
from tests.test_providers import _with_server


class RouterLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_detect_cold_router_and_unload_only_selected_model(self):
        states = {"selected": "unloaded", "other": "loaded"}
        calls = []
        pending = False

        async def listing(request):
            nonlocal pending
            result = {"data": [{"id": name, "status": {"value": state}}
                               for name, state in states.items()]}
            if pending:
                states["selected"] = "unloaded"
                pending = False
            return web.json_response(result)

        async def forbidden(request):
            calls.append(request.path)
            raise web.HTTPInternalServerError()

        async def unload(request):
            nonlocal pending
            body = await request.json()
            self.assertEqual(request.headers["Authorization"], "Bearer secret")
            calls.append(body)
            pending = True
            states["selected"] = "unloading"
            return web.json_response({"success": True})

        app = web.Application()
        app.router.add_get("/models", listing)
        app.router.add_get("/v1/models", listing)
        app.router.add_get("/props", forbidden)
        app.router.add_post("/v1/chat/completions/input_tokens", forbidden)
        app.router.add_post("/models/unload", unload)

        async def run(session, base):
            result = await client.probe(session, base, "secret")
            self.assertEqual(result["profile"], "llamacpp")
            self.assertIsNone(await client.count_chat(session, base, "secret", {
                "model": "selected", "messages": [{"role": "user", "content": "hi"}]}))
            self.assertIn("already unloaded", await client.unload_command(
                session, base, "secret", "llamacpp", "release_all", "selected"))
            states["selected"] = "loaded"
            with self.assertRaisesRegex(ValueError, "cannot offload"):
                await client.unload_command(session, base, "secret", "llamacpp", "offload_vram_to_ram", "selected")
            with self.assertRaisesRegex(ValueError, "not registered"):
                await client.unload_command(session, base, "secret", "llamacpp", "release_all", "missing")
            with patch.object(client, "POLL_INTERVAL", 0):
                status = await client.unload_command(session, base, "secret", "llamacpp", "release_all", "selected")
            self.assertIn("unloaded", status)
            self.assertEqual(states, {"selected": "unloaded", "other": "loaded"})

        await _with_server(app, run)
        self.assertEqual(calls, [{"model": "selected"}])

    async def test_false_acknowledgement_fails(self):
        app = web.Application()
        async def listing(request):
            return web.json_response({"data": [{"id": "m", "status": {"value": "loaded"}}]})
        async def unload(request):
            return web.json_response({"success": False})
        app.router.add_get("/models", listing)
        app.router.add_post("/models/unload", unload)
        async def run(session, base):
            with self.assertRaisesRegex(RuntimeError, "did not acknowledge"):
                await client.unload_command(session, base, "", "llamacpp", "release_all", "m")
        await _with_server(app, run)


class VllmLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        client._vllm_sleep_levels.clear()
        self.addCleanup(client._vllm_sleep_levels.clear)

    async def test_sleep_and_restore_both_levels(self):
        calls = []
        sleeping = False
        async def status(request):
            return web.json_response({"is_sleeping": sleeping})
        async def control(request):
            nonlocal sleeping
            calls.append((request.path_qs, await request.json() if request.can_read_body else None))
            if request.path == "/sleep":
                sleeping = True
            if request.path == "/wake_up" and request.query.get("tags") != "weights":
                sleeping = False
            return web.json_response({"ok": True})
        app = web.Application()
        app.router.add_get("/is_sleeping", status)
        for route in ("/sleep", "/wake_up", "/collective_rpc", "/reset_prefix_cache"):
            app.router.add_post(route, control)
        async def run(session, base):
            for mode in ("offload_vram_to_ram", "release_all"):
                await client.unload_command(session, base, "", "vllm", mode, "m")
                self.assertTrue(sleeping)
                self.assertIn("already sleeping", await client.unload_command(session, base, "", "vllm", mode, "m"))
                await client.ensure_vllm_awake(session, base, "")
                self.assertFalse(sleeping)
        await _with_server(app, run)
        self.assertEqual(calls, [("/sleep?level=1", None), ("/wake_up", None),
                                ("/sleep?level=2", None), ("/wake_up?tags=weights", None),
                                ("/collective_rpc", {"method": "reload_weights"}),
                                ("/wake_up?tags=kv_cache", None), ("/reset_prefix_cache", None)])

    async def test_failed_weight_reload_blocks_further_generation(self):
        app = web.Application()
        async def status(request):
            return web.json_response({"is_sleeping": True})
        async def wake(request):
            return web.json_response({"ok": True})
        async def reload(request):
            return web.Response(status=500, text="reload failed")
        app.router.add_get("/is_sleeping", status)
        app.router.add_post("/wake_up", wake)
        app.router.add_post("/collective_rpc", reload)
        async def run(session, base):
            client._vllm_sleep_levels[client.origin_root(base)] = 2
            with self.assertRaises(RuntimeError):
                await client.ensure_vllm_awake(session, base, "")
            with self.assertRaisesRegex(RuntimeError, "did not complete"):
                await client.ensure_vllm_awake(session, base, "")
        await _with_server(app, run)
