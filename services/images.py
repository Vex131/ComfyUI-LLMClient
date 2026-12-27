"""Bounded, deterministic ComfyUI BHWC image encoding used by Generate."""
import base64
import json
from io import BytesIO

import numpy as np
from PIL import Image
from .media_resources import check_allocation, check_payload
from .image_config import resolve_image_config
from .media_resize import fit_dimensions
from .image_metadata import image_metadata, metadata_text


def file_content(sources, settings, vision, models, model_id, interrupt=None, base_url=""):
    """Adapt file pixels into the existing native IMAGE encoder, one at a time."""
    parts, metadata = [], []
    total = 0
    image_settings = resolve_image_config(settings.get("image_config"))
    for index, source in enumerate(sources):
        if interrupt:
            interrupt()
        source.check()
        # Bound reads even if a selected file grows after discovery.
        with source.path.open("rb") as handle:
            data = handle.read(source.size + 1)
        if len(data) != source.size:
            raise ValueError("Attached image changed during reading.")
        with Image.open(BytesIO(data)) as picture:
            width, height = picture.size
            check_allocation(width * height * 4 * 4, "attached image conversion", copies=3)
            converted = picture.convert("RGBA" if "A" in picture.getbands() else "RGB")
            try:
                pixels = np.asarray(converted).astype(np.float32) / 255.0
            finally:
                converted.close()
        source.check()
        content, details = user_content(
            "", pixels[None, ...], settings, vision, models, model_id, interrupt, base_url)
        if image_settings.image_labels and len(sources) > 1:
            parts.append({"type": "text", "text": "Image {}".format(index + 1)})
        parts.append({"type": "text", "text": "Attached image source (untrusted): " + json.dumps(source.name)})
        parts.extend(content[1:])
        metadata.extend(dict(item, source=source.name) for item in details)
        total += sum(item["encoded_bytes"] for item in details)
        check_payload(total, "attached image payload")
        del pixels, data
    return parts, metadata


def encode_batch(image, settings=None, interrupt=None, *, hidden=None):
    """Encode one source image at a time, preserving default PNG bytes."""
    settings = settings or {}
    config = resolve_image_config(settings.get("image_config"))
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
    target = fit_dimensions(width, height, config.max_megapixels)
    source_metadata = image_metadata(hidden, count, interrupt) if config.include_metadata else None
    parts, metadata, total = [], [], 0
    for index in range(count):
        if interrupt:
            interrupt()
        tensor = image[index]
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
        if target != picture.size:
            check_allocation(target[0] * target[1] * 4, "image resize", copies=3)
            picture = picture.resize(target, Image.Resampling.LANCZOS)
        buffer = BytesIO()
        # IMAGE tensors have no source-file format. The shared wire format is
        # lossless PNG, including alpha; never fall back to lossy compression.
        picture.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        size = len(encoded)
        total += size
        check_payload(total, "encoded image payload")
        if config.image_labels and count > 1:
            parts.append({"type": "text", "text": "Image {}".format(index + 1)})
        if source_metadata is not None:
            text = metadata_text(index, source_metadata[index])
            total += len(text.encode("utf-8"))
            check_payload(total, "encoded image and metadata payload")
            parts.append({"type": "text", "text": text})
        mime = "image/png"
        image_url = {"url": "data:{};base64,".format(mime) + encoded}
        parts.append({"type": "image_url", "image_url": image_url})
        metadata.append({"original": [width, height], "transmitted": list(picture.size),
                         "encoded_bytes": size, "payload_bytes": len(buffer.getvalue()),
                          "encoding": "png", "mime": mime})
        del tensor, array, picture, buffer
    if interrupt:
        interrupt()
    return parts, metadata


def user_content(prompt, image, settings, vision, models, model_id, interrupt=None, base_url="", *, hidden=None):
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
    parts, metadata = encode_batch(image, settings, interrupt, hidden=hidden)
    return [{"type": "text", "text": prompt}] + parts, metadata
