"""Shared local asset indexing and metadata; no node or agent dependency."""

import json
import os
import threading
from datetime import datetime
from importlib import import_module

import folder_paths

CATEGORY_MAP = {
    "checkpoints": ["checkpoints"],
    "diffusion_models": ["diffusion_models", "unet"],
    "loras": ["loras"],
    "embeddings": ["embeddings"],
    "clip": ["clip"],
    "text_encoders": ["text_encoders"],
    "vae": ["vae"],
    "controlnet": ["controlnet"],
    "upscale_models": ["upscale_models"],
}

SIDECAR_EXTS = (".txt", ".md", ".json")
SIDECAR_CHARS = 4000
METADATA_VALUE_CHARS = 700
LIST_LIMIT = 250
SEARCH_PAGE_SIZE = 25
SEARCH_MAX_PAGE_SIZE = 50
INDEX_BATCH_SIZE = 50
INDEX_TEXT_CHARS = 32000
_index = {}
_index_lock = threading.Lock()


def _all_source_categories() -> list:
    sources = []
    for cats in CATEGORY_MAP.values():
        for cat in cats:
            if cat not in sources:
                sources.append(cat)
    return sources


def list_assets(category: str = "all") -> str:
    if category in (None, "", "all"):
        cats = _all_source_categories()
    elif category in CATEGORY_MAP:
        cats = CATEGORY_MAP[category]
    else:
        return "Unknown category '{}'. Use 'all' or one of: {}.".format(
            category, ", ".join(sorted(CATEGORY_MAP))
        )
    rows = []
    total = 0
    seen = set()
    for cat in cats:
        try:
            names = folder_paths.get_filename_list(cat)
        except KeyError:
            continue
        for name in names:
            path = folder_paths.get_full_path(cat, name)
            if not path or path.lower() in seen:
                continue
            seen.add(path.lower())
            try:
                stat = os.stat(path)
            except OSError:
                continue
            total += 1
            rows.append("{} | {} | {:.1f} MB | modified {}".format(
                cat, name, stat.st_size / 1_000_000,
                datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d"),
            ))
    if not total:
        return "No model files found in scope: {}.".format(category)
    if len(rows) > LIST_LIMIT:
        rows = rows[:LIST_LIMIT] + ["... {} more not shown; narrow the category.".format(total - LIST_LIMIT)]
    return "{} assets:\n".format(total) + "\n".join(rows)


def _find_asset(category: str, name: str):
    if category == "unet":
        try:
            return "unet", folder_paths.get_full_path("unet", name)
        except KeyError:
            return None, None
    if category and category != "all" and category not in CATEGORY_MAP:
        return None, None
    cats = CATEGORY_MAP.get(category, _all_source_categories()) if category else _all_source_categories()
    for cat in cats:
        try:
            path = folder_paths.get_full_path(cat, name)
        except KeyError:
            path = None
        if path:
            return cat, path
    return None, None


def _signature(path):
    paths = [path] + [os.path.splitext(path)[0] + ext for ext in SIDECAR_EXTS]
    result = []
    for item in paths:
        try:
            stat = os.stat(item)
            result.append((stat.st_mtime_ns, stat.st_size))
        except OSError:
            result.append(None)
    return tuple(result)


def _index_text(path):
    """Read bounded metadata and sidecars; contents are untrusted search data."""
    sources = []
    incomplete = False
    if path.lower().endswith(".safetensors"):
        try:
            from safetensors import safe_open
            with safe_open(path, framework="pt") as handle:
                metadata = handle.metadata() or {}
            text = json.dumps(metadata, ensure_ascii=False)
            incomplete |= len(text) > INDEX_TEXT_CHARS
            sources.append(("embedded metadata", text[:INDEX_TEXT_CHARS]))
        except Exception:
            incomplete = True
    for ext in SIDECAR_EXTS:
        sidecar = os.path.splitext(path)[0] + ext
        if os.path.isfile(sidecar):
            try:
                with open(sidecar, "r", encoding="utf-8", errors="replace") as handle:
                    text = handle.read(INDEX_TEXT_CHARS + 1)
                incomplete |= len(text) > INDEX_TEXT_CHARS
                sources.append((os.path.basename(sidecar), text[:INDEX_TEXT_CHARS]))
            except OSError:
                incomplete = True
    return sources, incomplete


def workflow_identity(category, name):
    """Reuse the asset index, returning only recognized model-family hints.

    Embedded/sidecar declarations are untrusted claims, never verified identity
    or prompting instructions. No card text or paths leave this function.
    """
    match_profile = import_module(__package__.removesuffix("services") + "core.workflow.profiles").match_profile

    if category not in CATEGORY_MAP:
        return {}
    # Require a registered relative filename, not an arbitrary filesystem path.
    if not isinstance(name, str) or name.startswith(("/", "\\")) or ":" in name \
            or any(part in ("", ".", "..") for part in name.replace("\\", "/").split("/")):
        return {}
    cat, path = None, None
    for source in CATEGORY_MAP[category]:
        try:
            registered = next((item for item in folder_paths.get_filename_list(source)
                               if item.replace("\\", "/") == name.replace("\\", "/")), None)
            if registered is not None:
                cat, path = source, folder_paths.get_full_path(source, registered)
                break
        except KeyError:
            continue
    if not path:
        return {}
    try:
        signature = _signature(path)
        key = os.path.normcase(path)
        with _index_lock:
            cached = _index.get(key)
            if cached is None or cached[1] != signature:
                sources, partial = _index_text(path)
                cached = (cat, signature, sources, partial)
                _index[key] = cached
            sources = list(cached[2])
        hints = set()
        allowed = ("modelspec.architecture", "ss_base_model_version", "base_model", "architecture")
        for _, text in sources:
            try:
                metadata = json.loads(text)
            except (ValueError, TypeError):
                continue
            if not isinstance(metadata, dict):
                continue
            for field in allowed:
                value = metadata.get(field)
                profile = match_profile(value)
                if profile:
                    hints.add(profile["name"])
        if len(hints) == 1:
            return {"family_hint": hints.pop(), "source": "untrusted_asset_metadata"}
    except (OSError, ValueError, TypeError):
        pass
    return {}


def search_assets(category="all", query="", offset=0, limit=SEARCH_PAGE_SIZE):
    """Search filenames and an incrementally built, process-local metadata index."""
    if category == "unet":
        category = "diffusion_models"
    if category in (None, "", "all"):
        cats = _all_source_categories()
    elif category in CATEGORY_MAP:
        cats = CATEGORY_MAP[category]
    else:
        return "Unknown category '{}'. Use 'all' or one of: {}.".format(
            category, ", ".join(sorted(CATEGORY_MAP)))
    try:
        offset = max(0, int(offset))
        limit = min(SEARCH_MAX_PAGE_SIZE, max(1, int(limit)))
    except (TypeError, ValueError):
        return "Invalid offset or limit: use integers."
    query = str(query or "").strip()
    terms = query.casefold().split()
    records = []
    seen = set()
    for cat in cats:
        try:
            names = folder_paths.get_filename_list(cat)
        except KeyError:
            continue
        for name in names:
            path = folder_paths.get_full_path(cat, name)
            if not path or os.path.normcase(path) in seen:
                continue
            try:
                stat = os.stat(path)
            except OSError:
                continue
            seen.add(os.path.normcase(path))
            records.append((cat, name, path, stat))
    records.sort(key=lambda row: (row[0], row[1].casefold(), row[1]))
    results = []
    pending = 0
    incomplete = 0
    with _index_lock:
        # Remove stale entries within this scope, including files that disappeared.
        live = {os.path.normcase(row[2]) for row in records}
        for key in list(_index):
            if _index[key][0] in cats and key not in live:
                del _index[key]
        budget = INDEX_BATCH_SIZE
        for cat, name, path, stat in records:
            key = os.path.normcase(path)
            signature = _signature(path)
            cached = _index.get(key)
            if cached is None or cached[1] != signature:
                if budget:
                    sources, partial = _index_text(path)
                    cached = (cat, signature, sources, partial)
                    _index[key] = cached
                    budget -= 1
                else:
                    cached = None
                    pending += 1
            sources = cached[2] if cached else []
            incomplete += int(bool(cached and cached[3]))
            combined = " ".join([name] + [text for _, text in sources]).casefold()
            if not all(term in combined for term in terms):
                continue
            match_source = "filename"
            snippet = name
            if terms and not all(term in name.casefold() for term in terms):
                for source, text in sources:
                    lower = text.casefold()
                    positions = [lower.find(term) for term in terms if term in lower]
                    if positions:
                        pos = min(positions)
                        match_source = source
                        snippet = text[max(0, pos - 60):pos + 120].replace("\n", " ")
                        break
            results.append({"category": cat, "name": name, "size_bytes": stat.st_size,
                            "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d"),
                            "match_source": match_source, "snippet": snippet})
    return json.dumps({
        "query": query, "matches": len(results), "offset": offset,
        "next_offset": offset + limit if offset + limit < len(results) else None,
        "index_complete": pending == 0, "index_pending": pending,
        "metadata_incomplete": incomplete,
        "note": ("Metadata search is incomplete; repeat from offset 0 to index more files."
                 if pending else "Results reflect locally available indexed text, not semantic search.")
                + (" Some metadata was unreadable or truncated." if incomplete else ""),
        "results": results[offset:offset + limit],
    }, ensure_ascii=False)


def get_asset_details(category: str, name: str) -> str:
    cat, path = _find_asset(category or "all", name)
    if not path:
        return "Not found: '{}' (category '{}'). Call list_local_models first and use exact names.".format(
            name, category or "all"
        )
    stat = os.stat(path)
    parts = [
        "# {} (category: {})".format(name, cat),
        "path: {}".format(path),
        "size: {:.1f} MB | modified {}".format(
            stat.st_size / 1_000_000, datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d")
        ),
    ]
    if path.lower().endswith(".safetensors"):
        try:
            from safetensors import safe_open
            with safe_open(path, framework="pt") as handle:
                metadata = handle.metadata() or {}
        except Exception as exc:
            metadata = {}
            parts.append("(safetensors metadata unavailable: {})".format(exc))
        triggers = {k: v for k, v in metadata.items() if "trigger" in k.lower()}
        if triggers:
            parts.append("trigger words:")
            for key, value in sorted(triggers.items()):
                parts.append("  {} = {}".format(key, str(value)[:METADATA_VALUE_CHARS]))
        for key in sorted(metadata):
            if key in triggers:
                continue
            value = str(metadata[key])
            if len(value) > METADATA_VALUE_CHARS:
                value = value[:METADATA_VALUE_CHARS] + "...[truncated]"
            parts.append("{}: {}".format(key, value))
        if not metadata:
            parts.append("(no embedded safetensors metadata)")
    else:
        parts.append("(metadata is only readable from .safetensors files)")
    stem = path.rsplit(".", 1)[0]
    for ext in SIDECAR_EXTS:
        sidecar = stem + ext
        if not os.path.isfile(sidecar):
            continue
        try:
            with open(sidecar, "r", encoding="utf-8", errors="replace") as handle:
                body = handle.read(SIDECAR_CHARS)
        except OSError as exc:
            parts.append("sidecar {} unreadable: {}".format(os.path.basename(sidecar), exc))
            continue
        parts.append("--- sidecar {} ---".format(os.path.basename(sidecar)))
        parts.append(body)
    return "\n".join(parts)
