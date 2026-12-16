"""Opt-in loopback deterministic provider and browser helper, never real inference."""
import argparse
from pathlib import Path

from aiohttp import web

from execution_status_fixture import StatusProvider


def application():
    fixture = StatusProvider()
    app = web.Application()

    async def chat(request):
        body = await request.json()
        response = await fixture.respond(request, body)
        return response if response is not None else web.json_response(
            {"error": "This endpoint accepts STATUS_CASE fixtures only."}, status=400)

    async def models(request):
        return web.json_response({"object": "list", "data": [
            {"id": "qwen2.5-vl-stats-fixture", "object": "model", "owned_by": "deterministic-fixture"}]})

    async def helper(request):
        filename = "live_stats_media_browser.js" if request.path == "/media-browser.js" else "execution_status_browser.js"
        return web.FileResponse(Path(__file__).parent / "fixtures" / filename,
                                headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"})

    async def records(request):
        return web.json_response(fixture.records, headers={"Access-Control-Allow-Origin": "*"})

    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/browser.js", helper)
    app.router.add_get("/media-browser.js", helper)
    app.router.add_get("/records", records)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18190)
    args = parser.parse_args()
    web.run_app(application(), host="127.0.0.1", port=args.port)
