"""Request bounds, advertised image limits and native JSON capability policy."""
import json
import re
from urllib.parse import urlsplit
from .transport import normalize_root
try:
    from ..services.images import MAX_REQUEST_BYTES
except ImportError:
    from services.images import MAX_REQUEST_BYTES


def validate_request_size(payload, *, maximum=MAX_REQUEST_BYTES):
    size = 0
    for chunk in json.JSONEncoder().iterencode(payload):
        size += len(chunk.encode("utf-8"))
        if size > maximum:
            raise ValueError("LLM provider request exceeds the maximum serialized request size.")


def model_image_limit(base_url, model_id):
    """Return the reliable advertised image limit, if one is available."""
    try:
        try:
            from .. import config
        except ImportError:
            import config
        root = normalize_root(base_url)
        candidates = [base_url, root, root + "/", root.removesuffix("/v1"),
                      root.removesuffix("/v1") + "/"]
        if root.startswith("http://"):
            candidates.extend(candidate.removeprefix("http://") for candidate in candidates[1:])
        models = []
        for candidate in dict.fromkeys(candidates):
            entries = config.cached_models(candidate)
            if isinstance(entries, list):
                match = next((entry for entry in entries if isinstance(entry, dict)
                              and entry.get("id") == model_id), None)
                if match is not None:
                    models = [match]
                    break
    except (ImportError, OSError, ValueError, TypeError):
        return None
    if not isinstance(model_id, str) or not isinstance(models, list):
        return None
    model = next((entry for entry in models
                  if isinstance(entry, dict) and entry.get("id") == model_id), None)
    limit = model.get("max_images") if model else None
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1_000_000:
        return None
    return limit


def validate_image_limit(base_url, payload, strict=True):
    """Check the selected model's advertised limit across the complete request."""
    limit = model_image_limit(base_url, payload.get("model"))
    if limit is None:
        return True
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return True
    count = sum(1 for message in messages
                if isinstance(message, dict) and isinstance(message.get("content"), list)
                for part in message["content"]
                if isinstance(part, dict) and part.get("type") == "image_url")
    if count > limit:
        if not strict:
            return False
        raise ValueError("Selected model permits {} images per request; received {}. "
                         "Select another model or reduce images in the conversation.".format(limit, count))
    return True


def json_response_format(schema):
    if schema.schema is None:
        return {"type": "json_object"}
    if not schema.native_numbers_exact:
        raise ValueError("Schema numbers cannot be represented exactly in native JSON payloads; use local enforcement.")
    return {"type": "json_schema", "json_schema": {
        "name": "response", "strict": True, "schema": schema.schema}}


def native_schema_compatible(schema):
    def compatible(node):
        if set(node) - {"type", "properties", "required", "additionalProperties",
                        "items", "enum", "description", "title"}:
            return False
        if node.get("type") not in ("object", "array", "string", "integer",
                                     "number", "boolean", "null"):
            return False
        if node.get("type") == "object":
            properties = node.get("properties", {})
            if node.get("additionalProperties") is not False or set(node.get("required", [])) != set(properties):
                return False
            if not all(compatible(child) for child in properties.values()):
                return False
        if "items" in node and not compatible(node["items"]):
            return False
        return node.get("type") != "array" or "items" in node
    return schema.native_numbers_exact and schema.schema.get("type") == "object" and compatible(schema.schema)


def use_native_json(schema, enforcement, base_url, model):
    if not schema or enforcement == "local":
        return False
    if not schema.native_numbers_exact:
        if enforcement == "native":
            raise ValueError("Schema numbers cannot be represented exactly in native JSON payloads; use local enforcement.")
        return False
    host = (urlsplit(base_url).hostname or "").lower()
    if enforcement == "native":
        if host == "api.openai.com" and schema.schema is not None and not native_schema_compatible(schema):
            raise ValueError("JSON Schema is incompatible with OpenAI native structured output; use local enforcement.")
        # Unknown OpenAI-compatible endpoints may implement these wire formats;
        # explicit native mode asks them directly and propagates their rejection.
        return True
    known = bool(re.fullmatch(
        r"(?:gpt-4o(?:-mini)?|gpt-4o-2024-(?:08-06|11-20)|"
        r"gpt-4o-mini-2024-07-18|gpt-4\.1(?:-mini|-nano)?|"
        r"gpt-5(?:-mini|-nano)?|o1|o3(?:-mini)?|o4-mini)", model))
    return (host == "api.openai.com" and known
            and (schema.schema is None or native_schema_compatible(schema)))


def build_chat_payload(model: str, messages: list, sampling: dict = None, seed: int = -1) -> dict:
    payload = {"model": model, "messages": messages}
    if sampling:
        if sampling.get("temperature", -1) >= 0:
            payload["temperature"] = sampling["temperature"]
        if sampling.get("top_p", -1) >= 0:
            payload["top_p"] = sampling["top_p"]
        if sampling.get("top_k", -1) >= 0:
            payload["top_k"] = sampling["top_k"]
        max_output = sampling.get("max_output_tokens", sampling.get("max_tokens", -1))
        if max_output >= 0:
            payload["max_tokens"] = max_output
        if sampling.get("reasoning_effort") and sampling["reasoning_effort"] != "default":
            payload["reasoning_effort"] = sampling["reasoning_effort"]
    if seed >= 0:
        payload["seed"] = seed
    return payload
