"""Strict, current video preparation settings."""

import math
from copy import deepcopy
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class VideoSettings:
    mode: str = "auto"
    sampling: str = "smart_adaptive"
    sample_fps: float = 2.0
    interval_seconds: float = 5.0
    target_frames: int = 128
    minimum_fps: float = 0.1
    maximum_fps: float = 2.0
    scene_sensitivity: float = 0.5
    motion_sensitivity: float = 0.5
    remove_duplicates: bool | None = None
    context_overflow: str = "reduce_frames"
    max_resolution: int = 768
    min_resolution: int = 256
    start_time: float = 0.0
    end_time: float = -1.0
    frame_timestamps: bool = True

    def as_dict(self):
        return asdict(self)


DEFAULT_SETTINGS = VideoSettings()
_METHODS = ("all_frames", "fixed_fps", "fixed_interval", "uniform_count",
            "scene_detection", "adaptive_motion", "smart_adaptive")


def resolve_video_config(value=None):
    if value is None:
        value = DEFAULT_SETTINGS.as_dict()
    elif isinstance(value, VideoSettings):
        value = value.as_dict()
    if not isinstance(value, dict):
        raise ValueError("Invalid LLM Video Config: expected an object.")
    if set(value) not in (set(DEFAULT_SETTINGS.as_dict()),
                          set(DEFAULT_SETTINGS.as_dict()) - {"remove_duplicates"}):
        raise ValueError("Invalid LLM Video Config: unexpected or missing settings. Recreate obsolete configuration nodes.")
    value = dict(value)
    value.setdefault("remove_duplicates", None)
    for name, choices in (("mode", ("auto", "native", "sampled_frames")),
                          ("sampling", _METHODS),
                          ("context_overflow", ("error", "reduce_frames", "reduce_resolution", "balanced"))):
        if type(value[name]) is not str or value[name] not in choices:
            raise ValueError(f"Video {name} must be one of: {', '.join(choices)}.")
    method = value["sampling"]
    defaults = DEFAULT_SETTINGS.as_dict()
    active_fields = {
        "sample_fps": method == "fixed_fps",
        "interval_seconds": method == "fixed_interval",
        "target_frames": method == "uniform_count",
        "minimum_fps": method in ("scene_detection", "adaptive_motion", "smart_adaptive"),
        "maximum_fps": method in ("scene_detection", "adaptive_motion", "smart_adaptive"),
        "scene_sensitivity": method in ("scene_detection", "smart_adaptive"),
        "motion_sensitivity": method in ("adaptive_motion", "smart_adaptive"),
        "min_resolution": value["context_overflow"] in ("balanced", "reduce_resolution"),
    }
    for name, active in active_fields.items():
        if not active:
            value[name] = defaults[name]
    if method == "all_frames":
        value["remove_duplicates"] = False
    if value["remove_duplicates"] is None:
        value["remove_duplicates"] = method in ("scene_detection", "adaptive_motion", "smart_adaptive")
    # Inactive sensitivities do not participate in validation or downstream
    # ranking. Normalize them before numeric validation, including stale values
    # from saved workflows.
    for name in ("frame_timestamps", "remove_duplicates"):
        if type(value[name]) is not bool:
            raise ValueError(f"Video {name} must be a boolean.")
    # Only active values and common settings reach numeric validation.
    numeric = ("sample_fps", "interval_seconds", "minimum_fps", "maximum_fps",
               "scene_sensitivity", "motion_sensitivity", "start_time", "end_time")
    for name in numeric:
        number = value[name]
        try:
            valid = type(number) in (int, float) and math.isfinite(number)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"Video {name} must be a finite number.")
        value[name] = float(number)
    for name in ("target_frames", "max_resolution", "min_resolution"):
        if type(value[name]) is not int:
            raise ValueError(f"Video {name} must be an integer.")
    if method == "fixed_fps" and value["sample_fps"] <= 0:
        raise ValueError("Video sample_fps must be positive.")
    if method == "fixed_interval" and value["interval_seconds"] <= 0:
        raise ValueError("Video interval_seconds must be positive.")
    if method == "uniform_count" and value["target_frames"] < 1:
        raise ValueError("Video target_frames must be positive.")
    adaptive = method in ("scene_detection", "adaptive_motion", "smart_adaptive")
    if adaptive and not 0 < value["minimum_fps"] <= value["maximum_fps"]:
        raise ValueError("Video minimum_fps and maximum_fps must be positive and ordered.")
    for name, active in (("scene_sensitivity", method in ("scene_detection", "smart_adaptive")),
                         ("motion_sensitivity", method in ("adaptive_motion", "smart_adaptive"))):
        if active and not 0 <= value[name] <= 1:
            raise ValueError(f"Video {name} must be between zero and one.")
    if value["max_resolution"] < 0:
        raise ValueError("Video max_resolution must be nonnegative.")
    if value["context_overflow"] in ("balanced", "reduce_resolution"):
        if value["min_resolution"] <= 0 or (value["max_resolution"] and
                                            value["min_resolution"] > value["max_resolution"]):
            raise ValueError("Video min_resolution must be positive and not exceed max_resolution.")
    if value["start_time"] < 0 or (value["end_time"] != -1 and value["end_time"] <= value["start_time"]):
        raise ValueError("Video start_time and end_time must define an ordered segment.")
    return VideoSettings(**value)


def copy_model_settings(value):
    if value is not None and not isinstance(value, dict):
        raise ValueError("Invalid LLM Model Config.")
    result = dict(value or {})
    if "video_config" in result:
        result["video_config"] = deepcopy(result["video_config"])
    return result
