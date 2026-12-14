"""Sanitized observations for sampled-media session qualification."""

import base64
import hashlib
import json
from datetime import datetime, timezone


def image_parts(messages):
    """Return canonical image_url parts in message/content order."""
    return [
        part for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if isinstance(part, dict) and part.get("type") == "image_url"
    ]


def media_observation(messages):
    """Describe exact image payloads without retaining their Base64 strings."""
    ordered = []
    for part in image_parts(messages):
        url = part["image_url"]["url"]
        prefix, encoded = url.split(",", 1)
        raw = base64.b64decode(encoded, validate=True)
        ordered.append({
            "part": part,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "png_bytes": len(raw),
            "base64_bytes": len(encoded),
            "url_prefix": prefix,
        })
    canonical = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    return {
        "ordered_png_sha256": [item["sha256"] for item in ordered],
        "media": [{key: value for key, value in item.items() if key != "part"}
                  for item in ordered],
        "canonical_messages_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "canonical_messages_bytes": len(canonical.encode("utf-8")),
    }


def sanitized_parts(messages):
    """Preserve exact text and image-part structure while omitting media bytes."""
    sanitized = []
    for message in messages:
        item = dict(message)
        content = message.get("content")
        if isinstance(content, list):
            item["content"] = []
            for part in content:
                if part.get("type") != "image_url":
                    item["content"].append(part)
                    continue
                url = part["image_url"]["url"]
                prefix, encoded = url.split(",", 1)
                raw = base64.b64decode(encoded, validate=True)
                item["content"].append({
                    "type": "image_url",
                    "image_url": {
                        "url_prefix": prefix,
                        "png_sha256": hashlib.sha256(raw).hexdigest(),
                        "png_bytes": len(raw),
                        "base64_bytes": len(encoded),
                    },
                })
        sanitized.append(item)
    return sanitized


def timestamp():
    """UTC timestamp for evidence records; never part of the request."""
    return datetime.now(timezone.utc).isoformat()
