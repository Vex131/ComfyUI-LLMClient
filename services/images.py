"""Bounded, deterministic ComfyUI BHWC image encoding used by Generate."""

import base64
from io import BytesIO

import numpy as np
from PIL import Image
from .media_resources import check_allocation, check_payload



def encode_batch(image, settings=None, interrupt=None):
    """Return content items and metadata, never retaining or mutating input tensors.

    IMAGE is BHWC floating point in [0,1]. Grayscale, RGB and RGBA are
    supported. PNG preserves the previous uint8 truncation semantics.
    """
    settings = settings or {}
    labels = settings.get("image_labels", True)
    if not isinstance(labels, bool):
        raise ValueError("image_labels must be a boolean.")
    shape = getattr(image, "shape", ())
    if len(shape) != 4:
        raise ValueError("IMAGE must be a [batch, height, width, channels] tensor.")
    count, height, width, channels = map(int, shape)
    if count < 1 or height < 1 or width < 1:
        raise ValueError("IMAGE batch and spatial dimensions must be nonempty.")
    if channels not in (1, 3, 4):
        raise ValueError("IMAGE supports 1, 3 or 4 channels; got {}.".format(channels))
    check_allocation(width * height * channels * 4, "individual image conversion", copies=3)
    dtype = getattr(image, "dtype", None)
    if dtype is None or not (
            getattr(dtype, "is_floating_point", False) or getattr(dtype, "kind", None) == "f"):
        raise ValueError("IMAGE must use a floating-point dtype.")
    parts, metadata, total = [], [], 0
    for index in range(count):
        if interrupt:
            interrupt()
        tensor = image[index]
        # Transfer only the current image, not the complete GPU batch.
        if hasattr(tensor, "detach"):
            import torch
            tensor = tensor.detach().to(device="cpu", dtype=torch.float32)
        array = tensor.numpy() if hasattr(tensor, "numpy") else np.asarray(tensor)
        if array.dtype.kind != "f" or not np.isfinite(array).all():
            raise ValueError("Image {} must contain finite floating-point values.".format(index + 1))
        if array.min() < 0 or array.max() > 1:
            raise ValueError("Image {} values must be in [0, 1].".format(index + 1))
        array = (array * 255.0).astype("uint8")
        picture = Image.fromarray(array[:, :, 0] if channels == 1 else array)
        buffer = BytesIO()
        picture.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        size = len(encoded)
        total += size
        check_payload(total, "encoded image payload")
        if labels and count > 1:
            parts.append({"type": "text", "text": "Image {}".format(index + 1)})
        parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}})
        metadata.append({"original": [width, height], "transmitted": list(picture.size),
                         "encoded_bytes": size})
        del tensor, array, picture, buffer
    if interrupt:
        interrupt()
    return parts, metadata


def user_content(prompt, image, settings, vision, models, model_id, interrupt=None):
    if image is None:
        return prompt, []
    if vision not in ("auto", "enabled", "disable"):
        raise ValueError("Unknown vision override; use current vision settings.")
    if vision == "disable":
        raise ValueError("Vision override is set to 'disable' but an image is connected.")
    model = next((entry for entry in models if entry.get("id") == model_id), {})
    if vision == "auto" and model.get("vision") is False:
        raise ValueError("Selected model '{}' does not support image input. Select a vision-capable model or verify the provider metadata.".format(model_id))
    count = int(image.shape[0]) if len(getattr(image, "shape", ())) == 4 else 0
    known_limit = model.get("max_images")
    if isinstance(known_limit, int) and not isinstance(known_limit, bool) and count > known_limit:
        raise ValueError("Selected model permits {} images; received {}. Select another model or reduce the batch.".format(
            known_limit, count))
    parts, metadata = encode_batch(image, settings, interrupt)
    return [{"type": "text", "text": prompt}] + parts, metadata
