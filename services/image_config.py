"""Strict settings for explicit IMAGE preparation."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class ImageSettings:
    max_megapixels: float = 0.0
    image_labels: bool = True
    include_metadata: bool = True

    def as_dict(self):
        return asdict(self)


DEFAULT_SETTINGS = ImageSettings()


def resolve_image_config(value=None):
    if value is None:
        return DEFAULT_SETTINGS
    if isinstance(value, ImageSettings):
        value = value.as_dict()
    if isinstance(value, dict):
        # Existing saved configurations predate the metadata setting; include
        # metadata unless a workflow explicitly disabled it.
        value = dict(value)
        value.setdefault("include_metadata", True)
    if not isinstance(value, dict) or set(value) != set(DEFAULT_SETTINGS.as_dict()):
        raise ValueError("Invalid LLM Image Config: unexpected or missing settings. Recreate obsolete configuration nodes.")
    value = dict(value)
    limit = value["max_megapixels"]
    try:
        valid = (type(limit) in (int, float) and math.isfinite(limit)
                 and (limit == 0 or limit >= 0.000001))
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("Image max_megapixels must be zero (original size) or a finite number of at least 0.000001.")
    value["max_megapixels"] = float(limit)
    if type(value["image_labels"]) is not bool:
        raise ValueError("Image image_labels must be a boolean.")
    if type(value["include_metadata"]) is not bool:
        raise ValueError("Image include_metadata must be a boolean.")
    return ImageSettings(**value)
