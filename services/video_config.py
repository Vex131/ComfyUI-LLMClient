"""Shared, strict video preparation settings; no media or execution state."""

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class VideoSettings:
    mode: str = "auto"
    sampling: str = "uniform"
    sample_fps: float = 2.0
    max_frames: int = 32
    max_resolution: int = 768
    start_time: float = 0.0
    end_time: float = -1.0
    frame_timestamps: bool = True

    def as_dict(self):
        """Return a fresh public socket value, never a shared dictionary."""
        return asdict(self)


DEFAULT_SETTINGS = VideoSettings()


def resolve_video_config(value=None):
    """Resolve defaults or validate a complete untrusted socket value.

    Missing settings in an explicitly supplied object are errors, not implicit
    migrations. Only absence of the entire config requests automatic defaults.
    Revalidate even VideoSettings instances supplied by internal callers.
    """
    if value is None:
        value = DEFAULT_SETTINGS.as_dict()
    elif isinstance(value, VideoSettings):
        value = value.as_dict()
    if not isinstance(value, dict) or set(value) != set(DEFAULT_SETTINGS.as_dict()):
        raise ValueError("Invalid LLM Video Config: expected all eight settings and no unexpected keys.")
    for name, choices in (("mode", ("auto", "native", "sampled_frames")),
                          ("sampling", ("uniform", "fixed_fps"))):
        if type(value[name]) is not str or value[name] not in choices:
            raise ValueError(f"Video {name} must be one of: {', '.join(choices)}.")
    normalized = dict(value)
    for name, low, high in (("max_frames", 1, 32), ("max_resolution", 64, 4096)):
        number = value[name]
        if type(number) is not int or not low <= number <= high:
            raise ValueError(f"Video {name} must be an integer from {low} to {high}.")
    for name in ("sample_fps", "start_time", "end_time"):
        number = value[name]
        try:
            valid = type(number) in (int, float) and math.isfinite(number)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"Video {name} must be a finite number, not a boolean.")
        normalized[name] = float(number)
    if not 0.1 <= normalized["sample_fps"] <= 30.0:
        raise ValueError("Video sample_fps must be from 0.1 to 30.0.")
    if normalized["start_time"] < 0:
        raise ValueError("Video start_time must be nonnegative on the logical timeline.")
    if normalized["end_time"] != -1.0 and normalized["end_time"] <= normalized["start_time"]:
        raise ValueError("Video end_time must be -1.0 or greater than start_time.")
    if type(value["frame_timestamps"]) is not bool:
        raise ValueError("Video frame_timestamps must be a boolean.")
    return VideoSettings(**normalized)


def copy_model_settings(value):
    """Copy Model Config and isolate its only newly introduced nested setting."""
    if value is not None and not isinstance(value, dict):
        raise ValueError("Invalid LLM Model Config.")
    result = dict(value or {})
    if "video_config" in result:
        if result["video_config"] is None:
            raise ValueError("Invalid nested LLM Video Config.")
        result["video_config"] = resolve_video_config(result["video_config"]).as_dict()
    return result
