"""Request bounds, advertised image limits and native JSON capability policy."""
import json
import math
import re
try:
    from ..services.media_resources import check_payload
except ImportError:
    from services.media_resources import check_payload
from urllib.parse import urlsplit
from .transport import normalize_root
def validate_request_size(payload, *, maximum=None):
    size = 0
    for chunk in json.JSONEncoder().iterencode(payload):
        size += len(chunk.encode("utf-8"))
        if maximum is not None and size > maximum:
            raise ValueError("Provider restriction: request exceeds the maximum serialized request size "
                             "advertised or explicitly configured for this provider.")
    check_payload(size, "serialized provider request")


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
        raise ValueError("Provider restriction: selected model permits {} images per request; received {}. "
                         "Select another model or reduce images in the conversation.".format(limit, count))
    return True


def model_request_limit(base_url, model_id):
    """Use only an explicit provider-advertised request byte restriction."""
    try:
        try:
            from .. import config
        except ImportError:
            import config
        entries = config.cached_models(base_url)
        value = next((item.get("max_request_bytes") for item in entries
                      if isinstance(item, dict) and item.get("id") == model_id), None)
        return value if type(value) is int and value > 0 else None
    except (ImportError, OSError, ValueError, TypeError):
        return None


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
        limits = {"temperature": (0.0, 4.0), "top_p": (0.0, 1.0), "top_k": (-1, 1000),
                  "min_p": (0.0, 1.0), "repetition_penalty": (0.01, 10.0),
                  "frequency_penalty": (-2.0, 2.0), "presence_penalty": (-2.0, 2.0)}
        explicit_state = "sampling_defaults" in sampling
        defaults = sampling.get("sampling_defaults", [])
        if (not isinstance(defaults, list) or any(not isinstance(name, str) or name not in limits
                                                 for name in defaults)
                or len(set(defaults)) != len(defaults)):
            raise ValueError("sampling_defaults must be a list of distinct sampling field names.")
        for name, (minimum, maximum) in limits.items():
            if name not in sampling or name in defaults:
                continue
            value = sampling[name]
            if not explicit_state and name in ("temperature", "top_p", "top_k"):
                # Preserve legacy direct model_config dictionaries' sentinel behavior.
                if value >= 0:
                    payload[name] = value
                continue
            if (type(value) not in (int, float) or not minimum <= value <= maximum
                    or not math.isfinite(value) or (name == "top_k" and type(value) is not int)):
                raise ValueError(f"{name} must be a finite number between {minimum} and {maximum}.")
            payload[name] = value
        max_output = sampling.get("max_output_tokens", -1)
        if max_output >= 0:
            payload["max_tokens"] = max_output
        if sampling.get("reasoning_effort") and sampling["reasoning_effort"] != "default":
            payload["reasoning_effort"] = sampling["reasoning_effort"]
    if seed >= 0:
        payload["seed"] = seed
    return payload
