"""Explicitly injected local extraction adapters; no provider is inferred."""

CAPABILITIES = {"ocr": "image", "caption": "image", "transcript": "audio"}


def validate_adapters(adapters):
    if not isinstance(adapters, dict) or set(adapters) - set(CAPABILITIES):
        raise ValueError("Invalid local extraction adapters.")
    for adapter in adapters.values():
        identity = getattr(adapter, "identity", None)
        if not callable(adapter) or not isinstance(identity, str) or not 1 <= len(identity) <= 256:
            raise ValueError("Local extraction adapters require a stable identity.")
    return dict(adapters)


def run(adapter, prepared, byte_limit):
    text = adapter(prepared)
    if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > byte_limit:
        raise ValueError("Invalid or oversized local extraction output.")
    return text
