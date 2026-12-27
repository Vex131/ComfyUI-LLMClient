"""Direct audio preparation policy, independent of retrieval configuration."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class AudioSettings:
    max_duration: float = 120.0
    channels: str = "preserve"

    def as_dict(self):
        return asdict(self)


def resolve_audio_config(value=None):
    if value is None:
        return AudioSettings()
    if isinstance(value, AudioSettings):
        return value
    if not isinstance(value, dict) or set(value) != {"max_duration", "channels"}:
        raise ValueError("Invalid LLM Audio Config.")
    duration = value["max_duration"]
    if (type(duration) not in (int, float) or not math.isfinite(duration)
            or not 0 < duration <= 3600):
        raise ValueError("Audio max_duration must be finite and within 0–3600 seconds.")
    if value["channels"] not in ("preserve", "mono"):
        raise ValueError("Audio channels must be preserve or mono.")
    return AudioSettings(float(duration), value["channels"])
