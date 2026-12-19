"""Strict settings for explicit IMAGE preparation."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ImageSettings:
    max_resolution: int = -1
    image_labels: bool = True

    def as_dict(self):
        return asdict(self)


DEFAULT_SETTINGS = ImageSettings()


def resolve_image_config(value=None):
    if value is None:
        return DEFAULT_SETTINGS
    if isinstance(value, ImageSettings):
        value = value.as_dict()
    if not isinstance(value, dict) or set(value) != set(DEFAULT_SETTINGS.as_dict()):
        raise ValueError("Invalid LLM Image Config: unexpected or missing settings.")
    value = dict(value)
    if type(value["max_resolution"]) is not int or value["max_resolution"] == 0 or value["max_resolution"] < -1:
        raise ValueError("Image max_resolution must be -1 or a positive integer.")
    if type(value["image_labels"]) is not bool:
        raise ValueError("Image image_labels must be a boolean.")
    return ImageSettings(**value)
