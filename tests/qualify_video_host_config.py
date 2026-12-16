"""Read-only installed-host audit; no server startup or inference.

Run with the host interpreter from the repository root. Source hashes establish
the qualification baseline; Phase 0 did not preserve hashes for comparison.
"""

import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
from types import ModuleType
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
HOST = Path(os.environ.get("COMFYUI_TEST_ROOT", str(Path.home() / "ComfyUI")))
EVIDENCE = ROOT / "docs/development/video-support/evidence/phase-01"


def main():
    sys.path.insert(0, str(HOST))
    from comfy_api.latest import io
    from comfy_api.latest._input_impl.video_types import (
        VideoFromFile, VideoFromComponents, VideoFromList,
    )
    from comfyui_version import __version__

    versions = {"ComfyUI": __version__, "Python": platform.python_version()}
    for name in ("av", "torch", "numpy", "Pillow", "comfyui-frontend-package"):
        versions[name] = importlib.metadata.version(name)
    expected = {
        "ComfyUI": "0.45.6", "Python": "3.13.7", "av": "17.1.0",
        "torch": "2.12.1+cu130", "numpy": "2.4.6", "Pillow": "12.3.0",
        "comfyui-frontend-package": "1.58.5",
    }
    assert versions == expected, (versions, expected)
    assert io.Video.io_type == "VIDEO"
    assert [cls.__name__ for cls in (VideoFromFile, VideoFromComponents, VideoFromList)] == [
        "VideoFromFile", "VideoFromComponents", "VideoFromList"]
    package = ModuleType("video_host_config_fixture")
    package.__path__ = [str(ROOT)]
    with patch.dict(sys.modules, {package.__name__: package}):
        video = importlib.import_module(package.__name__ + ".nodes.video_config").LLMVideoConfig
        model = importlib.import_module(package.__name__ + ".nodes.config").LLMModelConfig
        v, m = video.define_schema(), model.define_schema()
        assert len(v.inputs) == 16 and len(v.outputs) == 1
        assert v.outputs[0].io_type == "LLM_VIDEO_CONFIG"
        assert m.inputs[-1].id == "video_config" and m.inputs[-1].optional
        assert m.inputs[-1].io_type == v.outputs[0].io_type
        original = video.execute().result[0]
        left, right = (model.execute(video_config=original).result[0] for _ in range(2))
        left["video_config"]["target_frames"] = 1
        assert right["video_config"]["target_frames"] == original["target_frames"] == 128
        assert "video_config" not in model.execute().result[0]
        schemas = {
            "LLMVideoConfig": [{"name": field.id, "type": field.io_type, **field.as_dict()}
                               for field in v.inputs],
            "LLMModelConfig": [{"name": field.id, "type": field.io_type, **field.as_dict()}
                               for field in m.inputs],
        }
    paths = ["comfy_api/latest/_io.py", "comfy_api/latest/_input/video_types.py",
             "comfy_api/latest/_input_impl/video_types.py", "comfy_extras/nodes_video.py"]
    report = {
        "versions": versions,
        "phase_00_version_comparison": "exact match",
        "source_sha256": {path: hashlib.sha256((HOST / path).read_bytes()).hexdigest()
                          for path in paths},
        "source_comparison_limit": "Phase 0 retained no source hashes; interfaces re-audited directly.",
        "schema_check": "actual host io classes, offline; running-host registration remains a separate gate",
        "schemas": schemas,
        "transform_audit": [
            "File stores lazy start/duration/crop; negative start requires raw duration.",
            "get_stream_source mutates BytesIO cursor; preparation must avoid this accessor for shared streams.",
            "Host crop is normalized in displayed coordinates after per-frame counterclockwise rotation.",
            "File metadata duration/frame-count accessors have unrestricted fallback branches; do not call.",
            "Components get_components returns stored tensor references; no whole-video CPU transfer is required.",
            "List constructor encodes non-file inputs; service must not trigger further aggregate encoding.",
            "ABC metadata methods may materialize; classify concrete implementation first.",
        ],
    }
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "host-compatibility.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"versions": versions, "offline_schema": "passed",
                      "evidence": "host-compatibility.json"}, indent=2))


if __name__ == "__main__":
    main()
