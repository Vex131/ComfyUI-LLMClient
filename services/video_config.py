"""Strict, current video preparation settings."""

import math
from copy import deepcopy
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class VideoSettings:
    mode: str = "auto"
    sampling: str = "fixed_fps"
    sampling_unit: str = "fps"
    sample_fps: float = 2.0
    interval_seconds: float = 5.0
    target_frames: int = 128
    remove_duplicates: bool = False
    context_overflow: str = "reduce_frames"
    max_megapixels: float = 0.5
    min_megapixels: float = 0.05
    start_time: float = 0.0
    end_time: float = -1.0
    frame_timestamps: bool = True
    calibrate_frame_tokens: bool = False
    include_audio: bool = False

    def as_dict(self):
        return asdict(self)


DEFAULT_SETTINGS = VideoSettings()
_METHODS = ("all_frames", "fixed_fps", "uniform_count")


def resolve_video_config(value=None):
    if value is None:
        value = DEFAULT_SETTINGS.as_dict()
    elif isinstance(value, VideoSettings):
        value = value.as_dict()
    if not isinstance(value, dict):
        raise ValueError("Invalid LLM Video Config: expected an object.")
    required = set(DEFAULT_SETTINGS.as_dict()) - {"calibrate_frame_tokens", "include_audio"}
    if not required <= set(value) <= set(DEFAULT_SETTINGS.as_dict()):
        raise ValueError("Invalid LLM Video Config: unexpected or missing settings. Recreate obsolete configuration nodes.")
    value = dict(value)
    value.setdefault("calibrate_frame_tokens", False)
    value.setdefault("include_audio", False)
    for name, choices in (("mode", ("auto", "native", "sampled_frames")),
                          ("sampling", _METHODS),
                          ("sampling_unit", ("fps", "interval_seconds")),
                          ("context_overflow", ("error", "reduce_frames", "reduce_resolution", "balanced"))):
        if type(value[name]) is not str or value[name] not in choices:
            raise ValueError(f"Video {name} must be one of: {', '.join(choices)}.")
    method = value["sampling"]
    defaults = DEFAULT_SETTINGS.as_dict()
    active_fields = {
        "sample_fps": method == "fixed_fps" and value["sampling_unit"] == "fps",
        "interval_seconds": method == "fixed_fps" and value["sampling_unit"] == "interval_seconds",
        "target_frames": method == "uniform_count",
        "min_megapixels": value["context_overflow"] in ("balanced", "reduce_resolution"),
    }
    for name, active in active_fields.items():
        if not active:
            value[name] = defaults[name]
    if method == "all_frames":
        value["remove_duplicates"] = False
    if method != "fixed_fps":
        value["sampling_unit"] = defaults["sampling_unit"]
    for name in ("frame_timestamps", "remove_duplicates", "calibrate_frame_tokens", "include_audio"):
        if type(value[name]) is not bool:
            raise ValueError(f"Video {name} must be a boolean.")
    # Only active values and common settings reach numeric validation.
    numeric = ("sample_fps", "interval_seconds", "start_time", "end_time",
               "max_megapixels", "min_megapixels")
    for name in numeric:
        number = value[name]
        try:
            valid = type(number) in (int, float) and math.isfinite(number)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"Video {name} must be a finite number.")
        value[name] = float(number)
    for name in ("target_frames",):
        if type(value[name]) is not int:
            raise ValueError(f"Video {name} must be an integer.")
    if value["sample_fps"] <= 0:
        raise ValueError("Video sample_fps must be positive.")
    if value["interval_seconds"] <= 0:
        raise ValueError("Video interval_seconds must be positive.")
    if method == "uniform_count" and value["target_frames"] < 1:
        raise ValueError("Video target_frames must be positive.")
    if value["max_megapixels"] < 0 or 0 < value["max_megapixels"] < 1e-6:
        raise ValueError("Video max_megapixels must be zero or at least one pixel.")
    if value["context_overflow"] in ("balanced", "reduce_resolution"):
        if value["min_megapixels"] < 1e-6 or (value["max_megapixels"] and
                                               value["min_megapixels"] > value["max_megapixels"]):
            raise ValueError("Video min_megapixels must be at least one pixel and not exceed max_megapixels.")
    if value["start_time"] < 0 or (value["end_time"] != -1 and value["end_time"] <= value["start_time"]):
        raise ValueError("Video start_time and end_time must define an ordered segment.")
    return VideoSettings(**value)


def copy_model_settings(value):
    if value is not None and not isinstance(value, dict):
        raise ValueError("Invalid LLM Model Config.")
    result = dict(value or {})
    if "video_config" in result:
        result["video_config"] = deepcopy(result["video_config"])
    if "image_config" in result:
        from .image_config import resolve_image_config
        if result["image_config"] is None:
            raise ValueError("Invalid nested LLM Image Config.")
        result["image_config"] = resolve_image_config(deepcopy(result["image_config"])).as_dict()
    if "audio_config" in result:
        from .audio_config import resolve_audio_config
        if result["audio_config"] is None:
            raise ValueError("Invalid nested LLM Audio Config.")
        result["audio_config"] = resolve_audio_config(deepcopy(result["audio_config"])).as_dict()
    return result
