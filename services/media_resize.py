"""Shared pixel-area sizing for images and sampled video frames."""
import math


def fit_dimensions(width, height, max_megapixels):
    """Fit within a megapixel ceiling without upscaling or padding."""
    if max_megapixels == 0 or width * height / 1_000_000 <= max_megapixels:
        return width, height
    area = max_megapixels * 1_000_000
    pixels = max(1, math.floor(area))
    scale = math.sqrt(area / (width * height))
    # Flooring keeps the result within the area ceiling, including extreme
    # aspect ratios where one dimension must remain at least one pixel.
    return (min(width, pixels, max(1, math.floor(width * scale))),
            min(height, pixels, max(1, math.floor(height * scale))))
