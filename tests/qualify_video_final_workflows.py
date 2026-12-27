"""Local synthetic Generate workflow transport evidence; no provider is contacted."""

import asyncio
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("COMFYUI_ROOT", str(Path.home() / "ComfyUI")))
sys.path.insert(0, str(ROOT))

import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image
from comfy_api.latest._input_impl.video_types import VideoFromFile
from core import session_transport
from providers import client
from services import documents, video
from types import SimpleNamespace

from services.video_config import VideoSettings
DEFAULT_SETTINGS = VideoSettings(sampling="fixed_fps", remove_duplicates=False)
from tests.test_timeouts import load_nodes
from tests.video_fixtures import video_bytes

OUTPUT = ROOT / "docs/development/video-support/evidence/phase-05/workflows.json"


def summarize(body, raw_bytes):
    messages = []
    for message in body["messages"]:
        content = message.get("content")
        parts = content if isinstance(content, list) else [{"type": "text", "text": str(content)}]
        clean = []
        for part in parts:
            if part.get("type") == "image_url":
                data = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                with Image.open(io.BytesIO(data)) as image:
                    clean.append({"type": "image", "sha256": hashlib.sha256(data).hexdigest(),
                                  "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                                  "dimensions": list(image.size), "first_pixel": list(image.getpixel((0, 0)))})
            else:
                text = part.get("text", "")
                clean.append({"type": part.get("type"), "text": text})
        messages.append({"role": message["role"], "parts": clean})
    return {"request_bytes": raw_bytes, "messages": messages}


def session_bytes(session):
    entry, _ = session_transport.unpack(session)
    return len(json.dumps(entry, ensure_ascii=False).encode("utf-8"))


async def qualify():
    captured = []
    state = {"repair": False}

    async def handler(request):
        raw = await request.read()
        captured.append((json.loads(raw), len(raw)))
        answer = "invalid" if state["repair"] and len(captured) == 1 else (
            '{"ok":true}' if state["repair"] else "done")
        return web.Response(text="data: " + json.dumps({"choices": [{"delta": {"content": answer}}]})
                            + "\n\ndata: [DONE]\n\n", content_type="text/event-stream")

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    nodes = load_nodes()
    node = nodes["generate"].LLMGenerate
    source_data = video_bytes(pts=tuple(range(8)), width=128, height=96)
    reference = np.stack([np.full((8, 12, 3), value, np.float32) for value in (0.2, 0.8)])
    records = []
    management = {"max_context": 50000, "auto_compaction": True, "buffer": "10%",
                  "keep_recent_tokens": 1000}
    async with TestServer(app) as server:
        model = {"base_url": str(server.make_url("/v1")), "model": "fixture"}
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".txt") as source, \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(documents, "extract_documents",
                          return_value=[("fixture.txt", [("", "DOCUMENT EVIDENCE")])]):
            for sampling in ("uniform_count", "fixed_fps"):
                for labels in (True, False):
                    captured.clear()
                    prepared = []
                    actual = video.prepare_video

                    def observe(*args, **kwargs):
                        result = actual(*args, **kwargs)
                        prepared.append(result)
                        return result

                    cfg = dict(DEFAULT_SETTINGS.as_dict(), sampling=sampling, sample_fps=2,
                               target_frames=3, max_megapixels=.003072, start_time=0.5,
                               end_time=2.0, frame_timestamps=labels)
                    with patch.object(video, "prepare_video", side_effect=observe):
                        result = await node.execute(
                            model, prompt="segment",
                            video=VideoFromFile(io.BytesIO(source_data)),
                            context_management=management, model_config={"video_config": cfg})
                    assert len(prepared) == len(captured) == 1
                    summary = summarize(*captured[0])
                    parts = summary["messages"][-1]["parts"]
                    media = [part for part in parts if part["type"] == "image"]
                    times = [float(frame.timestamp) for frame in prepared[0].frames]
                    assert len(media) == len(times) == 3
                    assert times == [0.5, 1.0, 1.5]
                    for item, timestamp in zip(media, times):
                        assert timestamp in (0.5, 1.0, 1.5)
                        assert item["dimensions"] == [64, 48]
                        assert item["first_pixel"][:3] == [int(timestamp * 2) * 40] * 3
                    text_labels = [part["text"] for part in parts if part.get("text", "").startswith("Video frame at")]
                    assert len(text_labels) == (3 if labels else 0)
                    if labels:
                        assert all(float(label.split(" at ")[1].split(" seconds")[0]) == timestamp
                                   for label, timestamp in zip(text_labels, times))
                    records.append({"case": "segment", "settings": cfg, "source_pts_seconds": times,
                                    "prepare_calls": len(prepared), "session_bytes": session_bytes(result[2]),
                                    "requests": [summary]})

            cases = [
                ("text", {}), ("image", {"image": reference[:1]}),
                ("video", {"video": VideoFromFile(io.BytesIO(source_data))}),
                ("document", {"files": {"file_path": source.name}}),
                ("image_video", {"image": reference[:1], "video": VideoFromFile(io.BytesIO(source_data))}),
                ("image_document", {"image": reference[:1], "files": {"file_path": source.name}}),
                ("document_video", {"files": {"file_path": source.name}, "video": VideoFromFile(io.BytesIO(source_data))}),
                ("all_multiple_references", {"image": reference, "files": {"file_path": source.name},
                                             "video": VideoFromFile(io.BytesIO(source_data))}),
            ]
            for name, options in cases:
                captured.clear()
                if "video" in options:
                    options["model_config"] = {"video_config": DEFAULT_SETTINGS.as_dict()}
                with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
                    result = await node.execute(model, prompt="mixed " + name,
                                                context_management=management, **options)
                summary = summarize(*captured[0])
                assert len(captured) == 1 and prepare.call_count == int("video" in options)
                parts = summary["messages"][-1]["parts"]
                media = [part for part in parts if part["type"] == "image"]
                ref_count = len(options["image"]) if "image" in options else 0
                assert len(media) > ref_count if "video" in options else len(media) == ref_count
                if ref_count:
                    assert media[0]["first_pixel"][:3] == [51, 51, 51]
                    if ref_count == 2:
                        assert media[1]["first_pixel"][:3] == [204, 204, 204]
                if "video" in options:
                    assert any(part.get("text", "").startswith("Video frame at") for part in parts)
                if "files" in options:
                    assert "DOCUMENT EVIDENCE" in json.dumps(summary)
                records.append({"case": name, "prepare_calls": prepare.call_count,
                                "session_bytes": session_bytes(result[2]), "requests": [summary]})

            captured.clear()
            first = await node.execute(
                model, prompt="historical video", video=VideoFromFile(io.BytesIO(source_data)),
                context_management=management, model_config={"video_config": DEFAULT_SETTINGS.as_dict()})
            historical = summarize(*captured[0])
            historical_media = [p["sha256"] for m in historical["messages"] for p in m["parts"] if p["type"] == "image"]
            captured.clear()
            state["repair"] = True
            with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
                repaired = await node.execute(
                    model, prompt="new reference and video", session=first[2],
                    image=reference, video=VideoFromFile(io.BytesIO(source_data)),
                    context_management=management, output_format="json", json_enforcement="local",
                    json_retries=1, model_config={"video_config": DEFAULT_SETTINGS.as_dict()})
            state["repair"] = False
            assert len(captured) == 2 and prepare.call_count == 1
            summaries = [summarize(*request) for request in captured]
            media_sets = [[p["sha256"] for m in s["messages"] for p in m["parts"] if p["type"] == "image"]
                          for s in summaries]
            assert historical_media and media_sets[0][:len(historical_media)] == historical_media
            assert len(media_sets[0]) > len(historical_media) + 2 and media_sets[0] == media_sets[1]
            for summary in summaries:
                current = next(m for m in summary["messages"] if any(
                    p.get("text") == "new reference and video" for p in m["parts"]))
                current_images = [p for p in current["parts"] if p["type"] == "image"]
                assert [p["first_pixel"][:3] for p in current_images[:2]] == [[51] * 3, [204] * 3]
            records.append({"case": "historical_video_new_references_video_repair",
                            "prepare_calls": prepare.call_count, "session_bytes": session_bytes(repaired[2]),
                            "historical_request": historical, "requests": summaries})

            captured.clear()
            with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
                a = await node.execute(model, prompt="A prompt", context_management=management)
                b = await node.execute(model, prompt="B review", session=a[2],
                                       video=VideoFromFile(io.BytesIO(source_data)),
                                       context_management=management,
                                       model_config={"video_config": DEFAULT_SETTINGS.as_dict()})
                c = await node.execute(model, prompt="C refine", session=b[2],
                                       context_management=management)
            summaries = [summarize(*request) for request in captured]
            assert len(summaries) == 3 and prepare.call_count == 1
            assert "A prompt" in json.dumps(summaries[1]) and "B review" in json.dumps(summaries[2])
            assert "A prompt" in json.dumps(summaries[2]) and "C refine" in json.dumps(summaries[2])
            assert any(p["type"] == "image" for m in summaries[2]["messages"] for p in m["parts"])
            b_media = [p["sha256"] for m in summaries[1]["messages"] for p in m["parts"] if p["type"] == "image"]
            c_media = [p["sha256"] for m in summaries[2]["messages"] for p in m["parts"] if p["type"] == "image"]
            assert b_media and b_media == c_media
            records.append({"case": "A_prompt_B_video_C_refine", "prepare_calls": prepare.call_count,
                            "session_bytes": [session_bytes(x[2]) for x in (a, b, c)], "requests": summaries})

            captured.clear()
            cfg = dict(DEFAULT_SETTINGS.as_dict(), sampling="fixed_fps", sample_fps=2,
                       context_overflow="error", start_time=0.5, end_time=2.0)
            try:
                with patch("providers.capabilities.model_image_limit", return_value=2):
                    await node.execute(model, prompt="over budget", video=VideoFromFile(io.BytesIO(source_data)),
                                       context_management=management, model_config={"video_config": cfg})
            except ValueError as error:
                assert "allowance" in str(error) or "restriction" in str(error)
            else:
                raise AssertionError("fixed FPS frame limit should reject")
            assert not captured
            records.append({"case": "fixed_fps_limit_failure", "requests": [], "prepare_attempted": True})

            captured.clear()
            callback = nodes["preparation"].comfy.model_management
            with patch.object(callback, "throw_exception_if_processing_interrupted",
                              side_effect=RuntimeError("synthetic cancellation")):
                try:
                    await node.execute(model, prompt="cancel", video=VideoFromFile(io.BytesIO(source_data)),
                                       context_management=management,
                                       model_config={"video_config": DEFAULT_SETTINGS.as_dict()})
                except RuntimeError as error:
                    assert "synthetic cancellation" in str(error)
                else:
                    raise AssertionError("cancellation should propagate")
            assert not captured
            records.append({"case": "preparation_cancellation", "requests": []})
    return {"scope": "local synthetic transport, not model understanding",
            "source": {"sha256": hashlib.sha256(source_data).hexdigest(), "pts_seconds": [i / 2 for i in range(8)],
                       "dimensions": [128, 96]},
            "limitations": ["Local HTTP responder and mocked document extraction; no live provider or GPU/RSS measurement.",
                            "Request bytes are captured wire bytes; session bytes are serialized unpacked session entry bytes.",
                            "Long-source and interruption boundaries are covered by existing preparation and Generate tests."],
            "cases": records}


if __name__ == "__main__":
    report = asyncio.run(qualify())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(report["cases"]), "output": str(OUTPUT)}))
