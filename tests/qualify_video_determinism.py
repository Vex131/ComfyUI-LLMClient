"""Record same-environment synthetic preparation hashes, without inference."""

import hashlib
import io
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comfy_api.latest._input_impl.video_types import VideoFromFile, VideoFromList
from services.video import prepare_video
from services.video_config import VideoSettings
from tests.test_video_preparation import tensor_video
from tests.video_fixtures import video_bytes


def snapshot(result):
    return {
        "source_kind": result.source_kind,
        "target_timestamps": result.target_timestamps,
        "requested_target_count": result.requested_target_count,
        "requested_fps": result.requested_fps,
        "frame_allowance": result.frame_allowance,
        "unique_count": result.frame_count,
        "effective_fps": result.effective_fps,
        "budget_reduced": result.budget_reduced,
        "duplicate_reductions": result.duplicate_reductions,
        "encoded_bytes": result.encoded_bytes,
        "base64_bytes": result.base64_bytes,
        "wire_bytes": result.wire_bytes,
        "frames": [
            {"timestamp": frame.timestamp, "identity": frame.source_identity,
             "original": frame.original_dimensions, "transmitted": frame.transmitted_dimensions,
             "png_sha256": hashlib.sha256(frame.png_bytes).hexdigest(),
             "png_bytes": frame.encoded_bytes, "base64_bytes": frame.base64_bytes}
            for frame in result.frames],
    }


def main():
    file = VideoFromFile(io.BytesIO(video_bytes(pattern=True)))
    cases = {
        "file": file,
        "vfr_nonzero_origin": VideoFromFile(io.BytesIO(video_bytes(pts=(4, 5, 8, 10), pattern=True))),
        "trim_crop": VideoFromFile(io.BytesIO(video_bytes(pattern=True)),
                                  start_time=.5, duration=1, crop=(2, 2, 16, 12)),
        "tensor": tensor_video(count=12),
        "composed": VideoFromList([file, VideoFromFile(io.BytesIO(video_bytes(rate=1)))]),
    }
    results = {}
    for name, source in cases.items():
        first = snapshot(prepare_video(source, VideoSettings(), available_frames=3))
        second = snapshot(prepare_video(source, VideoSettings(), available_frames=3))
        assert first == second, name
        results[name] = {"repetitions": 2, "matching": True, **first}
    root = Path(__file__).resolve().parents[1]
    destination = root / "docs/development/video-support/evidence/phase-01/video-determinism.json"
    destination.write_text(json.dumps({
        "scope": "Same immutable synthetic sources/settings/budgets, same qualified host environment; timings excluded",
        "results": results,
    }, indent=2), encoding="utf-8")
    print(f"Determinism: {len(results)} source cases, two matching preparations each.")


if __name__ == "__main__":
    main()
