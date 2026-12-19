"""The documented inclusive Chat Completions usage representation."""
from ..state import _valid_count
from .usage import CompletedInputContract


def complete_input(usage):
    """Validate raw aliases before normalization; invalid/unknown is not zero."""
    if not isinstance(usage, dict):
        return None
    prompt, completion, total = (usage.get(k) for k in
                                 ("prompt_tokens", "completion_tokens", "total_tokens"))
    if not all(_valid_count(v) for v in (prompt, completion, total)) or total != prompt + completion:
        return None
    details = usage.get("prompt_tokens_details")
    if details is not None and not isinstance(details, dict):
        return None
    details = details or {}
    def group(names):
        return [source[key] for source in (usage, details) for key in names if key in source]
    reads = group(("cached_tokens", "prompt_cache_hit_tokens", "cache_read_input_tokens"))
    writes = group(("cache_write_tokens", "cache_created_input_tokens", "cache_creation_input_tokens"))
    for values in (reads, writes):
        if any(not _valid_count(v) or v > prompt for v in values) or len(set(values)) > 1:
            return None
    if not reads:
        return None
    write = writes[0] if writes else 0
    if reads[0] + write > prompt:
        return None
    for name, expected in (("input_tokens", prompt), ("output_tokens", completion)):
        if name in usage and (not _valid_count(usage[name]) or usage[name] != expected):
            return None
    for value in group(("prompt_cache_miss_tokens", "noncached_input_tokens")):
        if not _valid_count(value) or value + reads[0] + write != prompt:
            return None
    breakdown = [details[name] for name in ("text_tokens", "image_tokens", "audio_tokens") if name in details]
    if any(not _valid_count(v) for v in breakdown) or sum(breakdown) > prompt:
        return None
    return {"occupied": prompt, "cached": reads[0], "output": completion}


def completed_contract():
    return CompletedInputContract(
        "openai-chat-inclusive-v1", True, True, "prompt_tokens",
        "prompt_tokens_details.cached_tokens", "openai-chat",
        ("Model/processor replacement without revision is not detectable.",), complete_input)
