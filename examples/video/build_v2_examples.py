"""Build the documented importable V2 video workflow examples from one graph."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "v2"
BASE = json.loads((ROOT / "custom-sampling.json").read_text(encoding="utf-8"))
CONFIG = next(node for node in BASE["nodes"] if node["type"] == "LLMVideoConfig")
FIELDS = (
    ("mode", "COMBO", "auto"),
    ("sampling", "COMBO", "smart_adaptive"),
    ("sample_fps", "FLOAT", 2.0),
    ("interval_seconds", "FLOAT", 5.0),
    ("target_frames", "INT", 128),
    ("minimum_fps", "FLOAT", 0.1),
    ("maximum_fps", "FLOAT", 2.0),
    ("scene_sensitivity", "FLOAT", 0.5),
    ("motion_sensitivity", "FLOAT", 0.5),
    ("remove_duplicates", "BOOLEAN", True),
    ("context_overflow", "COMBO", "reduce_frames"),
    ("max_resolution", "INT", 768),
    ("min_resolution", "INT", 256),
    ("start_time", "FLOAT", 0.0),
    ("end_time", "FLOAT", -1.0),
    ("frame_timestamps", "BOOLEAN", True),
)
SCENARIOS = {
    "smart-adaptive": ("smart_adaptive", "reduce_frames"),
    "all-frames": ("all_frames", "error"),
    "sparse-interval": ("fixed_interval", "reduce_frames"),
    "fixed-fps": ("fixed_fps", "error"),
    "uniform-count": ("uniform_count", "reduce_frames"),
    "scene-detection": ("scene_detection", "reduce_frames"),
    "motion-adaptive": ("adaptive_motion", "reduce_frames"),
    "resolution-reduction": ("all_frames", "reduce_resolution"),
    "balanced-overflow": ("smart_adaptive", "balanced"),
}


def main():
    OUTPUT.mkdir(exist_ok=True)
    for filename, (sampling, overflow) in SCENARIOS.items():
        graph = json.loads(json.dumps(BASE))
        node = next(n for n in graph["nodes"] if n["type"] == "LLMVideoConfig")
        values = {name: default for name, _, default in FIELDS}
        values.update(sampling=sampling, context_overflow=overflow,
                      max_resolution=0 if filename == "all-frames" else 768,
                      remove_duplicates=sampling in ("scene_detection", "adaptive_motion", "smart_adaptive"))
        node["inputs"] = [
            {"localized_name": name, "name": name, "type": kind,
             "widget": {"name": name}, "link": None}
            for name, kind, _ in FIELDS
        ]
        node["widgets_values_named"] = values
        node["widgets_values"] = [values[name] for name, _, _ in FIELDS]
        # Keep Model Config clear of Generate's actual installed height and
        # leave room for its Live Stats extension.
        model_config = next(n for n in graph["nodes"] if n["type"] == "LLMModelConfig")
        model_config["pos"] = [320, 780]
        load_video = next(n for n in graph["nodes"] if n["type"] == "LoadVideo")
        load_video["widgets_values_named"]["file"] = "SELECT_INPUT_VIDEO"
        graph["extra"]["ds"]["offset"] = [180, 60]
        (OUTPUT / f"{filename}.json").write_text(
            json.dumps(graph, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    template_path = ROOT.parent.parent / "example_workflows" / "10-sampled-video.json"
    template = json.loads(template_path.read_text(encoding="utf-8"))
    node = next(n for n in template["nodes"] if n["type"] == "LLMVideoConfig")
    values = {name: default for name, _, default in FIELDS}
    node["inputs"] = [
        {"localized_name": name, "name": name, "type": kind,
         "widget": {"name": name}, "link": None}
        for name, kind, _ in FIELDS
    ]
    node["widgets_values_named"] = values
    node["widgets_values"] = [values[name] for name, _, _ in FIELDS]
    serialized = json.dumps(template, indent=2, ensure_ascii=False).replace(
        '"scale": 0.6,', '"scale": 0.60,')
    template_path.write_text(serialized + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
