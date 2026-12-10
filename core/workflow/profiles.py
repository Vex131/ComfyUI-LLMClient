"""Offline, curated prompting profiles.

Manual matching uses whole aliases, case-insensitively, ignoring punctuation.
Inference searches only the basename for explicit, boundary-separated markers;
ambiguous matches are rejected. Architecture matching applies the same
conservative marker rule to whole metadata architecture strings, whose format
varies between trainers. A filename or metadata match is a hint, not proof of
model architecture. Only the packaged manifest is read, never arbitrary user
paths.
"""

import copy
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlparse

_MANIFEST = Path(__file__).resolve().parents[2] / "resources" / "workflow_profiles" / "manifest.json"
_MAX_BYTES = 65536
_MAX_PROFILES = 64


def _normal(value):
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _text(value, limit=1000):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= limit and not any(
        ord(c) < 32 for c in value
    )


def _valid(profile):
    if not isinstance(profile, dict) or set(profile) != {
        "id", "name", "revision", "aliases", "filename_markers", "guidance", "sources"
    }:
        return False
    if not all(_text(profile[k], 100) for k in ("id", "name", "revision")):
        return False
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", profile["id"]):
        return False
    for key, maximum, item_limit in (
        ("aliases", 32, 100), ("filename_markers", 16, 100),
        ("guidance", 16, 1000), ("sources", 8, 500),
    ):
        values = profile[key]
        if not isinstance(values, list) or not 1 <= len(values) <= maximum:
            return False
        if not all(_text(value, item_limit) for value in values):
            return False
    if any(not _normal(value) for value in profile["aliases"] + profile["filename_markers"]):
        return False
    return all(urlparse(url).scheme == "https" and bool(urlparse(url).hostname) for url in profile["sources"])


def load_profiles():
    """Return valid curated records keyed by ID; malformed data is ignored."""
    try:
        with _MANIFEST.open("rb") as stream:
            raw = stream.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            return {}
        manifest = json.loads(raw)
        if not isinstance(manifest, dict) or set(manifest) != {"schema_version", "profiles"}:
            return {}
        records = manifest["profiles"]
        if manifest["schema_version"] != 1 or not isinstance(records, list) or len(records) > _MAX_PROFILES:
            return {}
        result = {}
        duplicates = set()
        for profile in records:
            if _valid(profile):
                key = profile["id"]
                if key in result:
                    duplicates.add(key)
                else:
                    result[key] = profile
        for key in duplicates:
            result.pop(key, None)
        return copy.deepcopy(result)
    except (OSError, ValueError, TypeError, RecursionError):
        return {}


def match_profile(family_or_name, *, inferred=False, architecture=False):
    """Match a whole explicit alias, or conservatively infer from a basename.

    ``architecture`` conservatively matches boundary-separated family markers
    anywhere in a full metadata architecture string. Training metadata names
    base models in varying formats ('stable-diffusion-xl-v1-base/lora',
    'sdxl_base_v1-0', 'ponyDiffusionV6XL'); unknown and ambiguous strings are
    rejected like the other modes.
    """
    if not isinstance(family_or_name, str) or not family_or_name.strip() or len(family_or_name) > 1024:
        return None
    if architecture:
        query = _normal(family_or_name)
    else:
        name = family_or_name.replace("\\", "/").rsplit("/", 1)[-1] if inferred else family_or_name
        query = _normal(name)
    if not query:
        return None
    hits = []
    for profile in load_profiles().values():
        # LTX-Video 2 is an alias for the newer line, not the legacy model.
        if (inferred or architecture) and profile["id"] == "ltx-video" and re.search(
                r"(?<![a-z0-9])ltx video 2(?![a-z0-9])", query):
            continue
        if (inferred or architecture) and profile["id"] == "hunyuan-video" and re.search(
                r"(?<![a-z0-9])hunyuan\s*video\s+(?:1\s+5|2)(?![a-z0-9])", query
        ):
            continue
        if architecture:
            terms = [profile["id"], profile["name"], *profile["aliases"], *profile["filename_markers"]]
        elif inferred:
            terms = profile["filename_markers"]
        else:
            terms = [profile["id"], profile["name"], *profile["aliases"]]
        if inferred or architecture:
            matched = any(re.search(r"(?<![a-z0-9])" + re.escape(_normal(term)) + r"(?![a-z0-9])", query)
                          for term in terms)
        else:
            matched = any(query == _normal(term) for term in terms)
        if matched:
            hits.append(profile)
    if len(hits) != 1:
        return None
    result = hits[0]
    if architecture:
        result["match"] = {"kind": "architecture", "confidence": "inferred"}
    else:
        result["match"] = {"kind": "filename" if inferred else "exact",
                           "confidence": "inferred" if inferred else "explicit"}
    return result


def profiles_revision():
    """Stable digest over all valid profile content, including each revision."""
    data = json.dumps(load_profiles(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()
