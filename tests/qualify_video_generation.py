"""Actual host VIDEO -> Generate -> local HTTP transport qualification.

This measures transport, NOT model understanding. No live provider is contacted.
Synthetic media exists only in a disposable directory. Permanent evidence stores
hashes/metadata, never Base64 payloads or private source paths.
"""

import asyncio
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("COMFYUI_ROOT", str(Path.home() / "ComfyUI")))
sys.path.insert(0, str(ROOT))

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image
import numpy as np

from comfy_api.latest._input_impl.video_types import VideoFromFile, VideoFromList
from comfy_api.latest import io as host_io
from core import context, session_transport
from providers import client
from services import video
from services.video_config import DEFAULT_SETTINGS
from tests.test_timeouts import load_nodes
from tests.test_video_preparation import tensor_video
from tests.video_fixtures import video_bytes
from tests.video_generation_fixtures import clip

EVIDENCE = ROOT / "docs/development/video-support/evidence/phase-02"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def image_parts(messages):
    return [part for message in messages
            for part in (message.get("content") if isinstance(message.get("content"), list) else ())
            if part.get("type") == "image_url"]


def sanitized_part(part):
    if part["type"] != "image_url":
        return part
    raw = base64.b64decode(part["image_url"]["url"].split(",", 1)[1], validate=True)
    with Image.open(io.BytesIO(raw)) as picture:
        dimensions = list(picture.size)
        pixel_hash = digest(picture.tobytes())
    return {"type": "image_url", "mime": "image/png", "png_sha256": digest(raw),
            "pixel_sha256": pixel_hash, "dimensions": dimensions,
            "png_bytes": len(raw),
            "base64_bytes": len(part["image_url"]["url"].split(",", 1)[1])}


async def qualify():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    requests, records, inherited_checks = [], [], []
    inherited_session = None
    inherited_media = None

    async def handler(request):
        raw = await request.read()
        payload = json.loads(raw)
        requests.append((payload, len(raw)))
        return web.Response(
            text='data: {"choices":[{"delta":{"content":"synthetic transport answer"}}],'
                 '"usage":{"prompt_tokens":100,"completion_tokens":4,"total_tokens":104}}\n\n'
                 'data: [DONE]\n\n', content_type="text/event-stream")

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    nodes = load_nodes()
    # Exercise the installed V3 VIDEO declaration, not only a permissive stub.
    generate = nodes["generate"]
    native_types = {
        "io": host_io,
        "LLMProviderType": host_io.Custom("LLM_PROVIDER"),
        "LLMModelConfigType": host_io.Custom("LLM_MODEL_CONFIG"),
        "LLMAgentConfigType": host_io.Custom("LLM_AGENT_CONFIG"),
        "LLMContextManagementType": host_io.Custom("LLM_CONTEXT_MANAGEMENT"),
        "LLMDocumentsType": host_io.Custom("LLM_DOCUMENTS"),
        "LLMDebugConfigType": host_io.Custom("LLM_DEBUG_CONFIG"),
    }
    with patch.multiple(generate, **native_types):
        schema = generate.LLMGenerate.define_schema()
        assert schema.inputs[-1].id == "video"
        assert schema.inputs[-1].io_type == "VIDEO" and schema.inputs[-1].optional
        assert len([field for field in schema.inputs if field.io_type == "VIDEO"]) == 1
        assert [field.id for field in schema.outputs] == ["output", "reasoning", "session", "stats"]
        schema_record = {
            "inputs": [{"name": field.id, "type": field.io_type, **field.as_dict()} for field in schema.inputs],
            "outputs": [{"name": field.id, "type": field.io_type} for field in schema.outputs],
            "uses_real_installed_v3_io": True,
        }
    (EVIDENCE / "offline-host-schema.json").write_text(json.dumps(schema_record, indent=2) + "\n", encoding="utf-8")
    actual_prepare = video.prepare_video
    with tempfile.TemporaryDirectory(prefix="llm-video-generation-") as temporary:
        file_path = Path(temporary) / "fixture.mkv"
        file_path.write_bytes(video_bytes(pattern=True))
        file = VideoFromFile(str(file_path))
        shape_path = Path(temporary) / "shapes.mkv"
        shape_longer_path = Path(temporary) / "shapes-longer.mkv"
        clip(shape_path)
        clip(shape_longer_path, duration=90, fps=1)
        cases = {
            "file": (file, None, {}),
            "tensor": (tensor_video(count=8, rate=4), None, {}),
            "trim": (VideoFromFile(str(file_path), start_time=.5, duration=1), None, {}),
            "crop": (VideoFromFile(str(file_path), crop=(2, 2, 16, 12)), None, {}),
            "composed": (VideoFromList([file, VideoFromFile(io.BytesIO(video_bytes(pattern=True)))]), None, {}),
            "vfr": (VideoFromFile(io.BytesIO(video_bytes(pts=(4, 5, 8, 10), pattern=True))), None, {}),
            "reference_and_video": (file, np.ones((1, 10, 14, 3), dtype=np.float32), {}),
            "longer_uniform": (VideoFromFile(io.BytesIO(video_bytes(
                pts=tuple(range(90)), rate=1, pattern=True))), None, {"sampling": "uniform_count", "target_frames": 8}),
            "visual_shapes": (VideoFromFile(str(shape_path)), None, {"sampling": "uniform_count", "target_frames": 6}),
            "visual_shapes_longer": (VideoFromFile(str(shape_longer_path)), None, {"sampling": "uniform_count", "target_frames": 8}),
        }
        async with TestServer(app) as server:
            model = {"base_url": str(server.make_url("/v1")), "model": "local-synthetic-vision"}
            for mode in ("direct", "agent"):
                for name, (source, reference, overrides) in cases.items():
                    prepared_calls = []

                    def observe(*args, **kwargs):
                        prepared = actual_prepare(*args, **kwargs)
                        prepared_calls.append((prepared, kwargs))
                        return prepared

                    requests.clear()
                    settings = dict(DEFAULT_SETTINGS.as_dict(), **overrides)
                    with patch.object(video, "prepare_video", side_effect=observe), \
                            patch.object(client, "resolve_key", return_value=""):
                        result = await nodes["generate"].LLMGenerate.execute(
                            model, prompt="Describe the sampled visual changes.",
                            video=source, image=reference,
                            model_config={"video_config": settings}, seed=1, live_stats=False,
                            agent_config=({"assets_tool": False, "web_tool": False,
                                           "inspect_workflow_tool": False} if mode == "agent" else None))
                    assert len(prepared_calls) == 1, (mode, name, len(prepared_calls))
                    prepared, allowance = prepared_calls[0]
                    assert requests, (mode, name)
                    payload, request_size = requests[-1]
                    submitted = image_parts(payload["messages"])
                    references = 1 if reference is not None else 0
                    expected = [digest(frame.png_bytes) for frame in prepared.frames]
                    transmitted = [sanitized_part(part) for part in submitted]
                    assert [part["png_sha256"] for part in transmitted[references:]] == expected
                    fixture_colors_verified = None
                    if name.startswith("visual_shapes"):
                        third = prepared.source_duration / 3
                        expected_colors = [(230, 20, 20), (20, 40, 230), (20, 170, 40)]
                        for part, frame in zip(submitted, prepared.frames):
                            raw = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                            with Image.open(io.BytesIO(raw)) as picture:
                                assert picture.getpixel((160, 120)) == expected_colors[min(2, int(frame.timestamp / third))]
                        fixture_colors_verified = True
                    entry, _ = session_transport.unpack(result[2])
                    assert image_parts(entry["messages"]) == submitted
                    if mode == "direct" and name == "file":
                        inherited_session, inherited_media = result[2], submitted
                    # No final-provider usage is inferred from transport success.
                    record = {
                        "workflow": mode, "fixture": name, "source_kind": prepared.source_kind,
                        "duration_seconds": prepared.source_duration,
                        "requested_fps": prepared.requested_fps,
                        "reference_images": references, "historical_images": 0,
                        "effective_video_allowance": allowance["available_frames"],
                        "available_wire_bytes_before_preparation": allowance["available_bytes"],
                        "selected_frames": prepared.frame_count,
                        "actual_timestamps": [frame.timestamp for frame in prepared.frames],
                        "source_identities": [frame.source_identity for frame in prepared.frames],
                        "transmitted_dimensions": [list(frame.transmitted_dimensions) for frame in prepared.frames],
                        "preparation_calls": len(prepared_calls),
                        "preparation_seconds_measured": prepared.preparation_seconds,
                        "png_bytes_measured": prepared.encoded_bytes,
                        "base64_bytes_measured": prepared.base64_bytes,
                        "wire_equivalent_preparation_bytes": prepared.wire_bytes,
                        "complete_request_bytes_measured": request_size,
                        "estimated_request_tokens_advisory": context.estimate_tokens(payload["messages"]),
                        "estimated_visual_tokens_advisory": sum(
                            context.image_tokens(part["image_url"]) for part in submitted),
                        "budget_reduced": prepared.budget_reduced,
                        "media_hashes_match_prepared_png": True,
                        "fixture_scene_colors_verified_from_submitted_png": fixture_colors_verified,
                        "session_preserves_exact_submitted_images": True,
                        "provider_usage": "synthetic local responder only; not live model usage",
                        "request_user_content": [
                            sanitized_part(part)
                            for message in payload["messages"] if message.get("role") == "user"
                            for part in message["content"] if isinstance(message["content"], list)
                        ],
                        "result": "pass",
                    }
                    records.append(record)
            requests.clear()
            with patch.object(video, "prepare_video", side_effect=AssertionError("historical video was re-prepared")), \
                    patch.object(client, "resolve_key", return_value=""):
                continued = await nodes["generate"].LLMGenerate.execute(
                    model, prompt="Which visual change occurred first?", session=inherited_session,
                    seed=1, live_stats=False)
            payload, request_size = requests[-1]
            assert image_parts(payload["messages"]) == inherited_media
            entry, _ = session_transport.unpack(continued[2])
            assert image_parts(entry["messages"]) == inherited_media
            inherited_checks.append({
                "workflow": "downstream_text_only", "preparation_calls": 0,
                "historical_images": len(inherited_media),
                "complete_request_bytes_measured": request_size,
                "exact_historical_media_preserved": True, "result": "pass",
            })
            requests.clear()
            prepared_calls = []

            def observe_new(*args, **kwargs):
                prepared = actual_prepare(*args, **kwargs)
                prepared_calls.append((prepared, kwargs))
                return prepared

            with patch.object(video, "prepare_video", side_effect=observe_new), \
                    patch.object(client, "resolve_key", return_value=""):
                continued = await nodes["generate"].LLMGenerate.execute(
                    model, prompt="Compare the two sampled clips.", session=continued[2],
                    video=file, seed=1, live_stats=False)
            assert len(prepared_calls) == 1
            payload, request_size = requests[-1]
            actual = image_parts(payload["messages"])
            assert actual[:len(inherited_media)] == inherited_media
            expected_new = [digest(frame.png_bytes) for frame in prepared_calls[0][0].frames]
            assert [sanitized_part(part)["png_sha256"] for part in actual[len(inherited_media):]] == expected_new
            entry, _ = session_transport.unpack(continued[2])
            assert image_parts(entry["messages"]) == actual
            inherited_checks.append({
                "workflow": "downstream_new_video", "preparation_calls": 1,
                "historical_images": len(inherited_media), "new_images": len(expected_new),
                "complete_request_bytes_measured": request_size,
                "exact_historical_media_preserved": True,
                "new_media_hashes_match_prepared_png": True, "result": "pass",
            })
    (EVIDENCE / "actual-media.json").write_text(json.dumps({
        "qualification": "actual supported host VIDEO implementations and real bounded preparation; local HTTP responder",
        "live_understanding": False, "cases": records, "inheritance": inherited_checks,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(records), "passed": len(records),
                      "evidence": "actual-media.json", "live_provider": False}, indent=2))


if __name__ == "__main__":
    asyncio.run(qualify())
