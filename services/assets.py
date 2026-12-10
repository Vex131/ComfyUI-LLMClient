"""Shared local asset indexing and metadata; no node or agent dependency."""

import json
import math
import os
import threading
import time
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
# First use indexes the whole scope: a search waits this long for indexing so
# it does not return partial results on the first call. The deadline is a
# guard for pathologically large libraries only; once it expires, repeated
# calls finish the index incrementally and report index_complete false.
INDEX_WAIT_SECONDS = 120
INDEX_TEXT_CHARS = 32000
# A match that comes only from embedded training tag-frequency tables is
# dataset evidence, not an author claim about the model. Require a minimum
# occurrence count so single-image tagger artifacts cannot pose as traits.
TAG_MATCH_MIN_COUNT = 2
TAG_MATCH_MIN_RATIO = 0.02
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
    """Read bounded metadata and sidecars; contents are untrusted search data.

    Embedded safetensors metadata is stored in two parts: curated text with
    the training tag tables stripped, plus a compact tag-count summary. That
    keeps tag-table strength filtering working even when metadata is too
    large to index whole.
    """
    sources = []
    incomplete = False
    if path.lower().endswith(".safetensors"):
        try:
            from safetensors import safe_open
            with safe_open(path, framework="pt") as handle:
                metadata = handle.metadata() or {}
            tags, dataset_images = _training_tag_tables(metadata)
            curated = _curated_metadata_text(metadata)
            incomplete |= len(curated) > INDEX_TEXT_CHARS
            sources.append(("embedded metadata", curated[:INDEX_TEXT_CHARS]))
            if tags:
                summary = json.dumps({"dataset_images": dataset_images,
                                      "tags": {tag: [count, field]
                                               for tag, count, field in tags.values()}},
                                     ensure_ascii=False)
                incomplete |= len(summary) > INDEX_TEXT_CHARS
                sources.append(("training_tags", summary[:INDEX_TEXT_CHARS]))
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


def _parse_metadata_value(value):
    """Best-effort parse of a metadata value that is usually a JSON string."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return None
    return value


def _training_tag_tables(metadata):
    """Merge kohya-style training tag-frequency tables into one map.

    Returns (tags, dataset_images). ``tags`` maps the casefolded tag to
    (original tag, count, source field); the duplicate table inside
    ``ss_datasets`` contributes its maximum count, never a sum.
    ``dataset_images`` is the training image count or None.
    """
    tags = {}
    dataset_images = None

    def absorb(table, field):
        if not isinstance(table, dict):
            return
        for group in table.values():
            if not isinstance(group, dict):
                continue
            for tag, count in group.items():
                try:
                    count = int(count)
                except (TypeError, ValueError):
                    continue
                if count <= 0:
                    continue
                key = str(tag).casefold()
                current = tags.get(key)
                if current is None or count > current[1]:
                    tags[key] = (str(tag), count, field)

    absorb(_parse_metadata_value(metadata.get("ss_tag_frequency")), "ss_tag_frequency")
    datasets = _parse_metadata_value(metadata.get("ss_datasets"))
    if isinstance(datasets, list):
        for entry in datasets:
            if not isinstance(entry, dict):
                continue
            if dataset_images is None:
                try:
                    dataset_images = int(entry.get("num_train_images"))
                except (TypeError, ValueError):
                    dataset_images = None
            absorb(_parse_metadata_value(entry.get("tag_frequency")), "ss_datasets.tag_frequency")
    if dataset_images is None:
        try:
            dataset_images = int(metadata.get("ss_num_train_images"))
        except (TypeError, ValueError):
            dataset_images = None
    return tags, dataset_images


def _curated_metadata_text(metadata):
    """Serialize metadata without training tag tables.

    Tag frequencies are auto-tagger statistics about the training corpus,
    not author claims about the model; removing them lets search judge
    tag-only matches separately from curated text.
    """
    stripped = {}
    for key, value in metadata.items():
        if key == "ss_tag_frequency":
            continue
        if key == "ss_datasets":
            datasets = _parse_metadata_value(value)
            if isinstance(datasets, list):
                datasets = [
                    {k: v for k, v in entry.items() if k != "tag_frequency"}
                    if isinstance(entry, dict) else entry
                    for entry in datasets
                ]
                value = json.dumps(datasets, ensure_ascii=False)
        stripped[key] = value
    return json.dumps(stripped, ensure_ascii=False)


def _tag_match_floor(dataset_images):
    """Minimum tag occurrences for a tag-table-only match to count."""
    floor = TAG_MATCH_MIN_COUNT
    if dataset_images:
        floor = max(floor, math.ceil(TAG_MATCH_MIN_RATIO * dataset_images))
    return floor


def _match_terms(name, sources, terms):
    """Classify search terms as strong or weak matches.

    A term is strong when it appears in the filename, a sidecar, or the
    curated embedded metadata. Otherwise it may only match via the compact
    training tag summary, and then only counts at or above
    ``_tag_match_floor``. Returns (matched, detail): ``detail`` carries tag
    provenance (field, tag, count, dataset size) for every weak-only term so
    callers can judge evidence strength. An unparseable tag summary simply
    contributes no tags, so tag-only terms fail instead of leaking unvetted.
    """
    name_cf = name.casefold()
    curated_cf = ""
    sidecar_cf = []
    tags = {}
    dataset_images = None
    for source, text in sources:
        if source == "embedded metadata":
            curated_cf = text.casefold()
        elif source == "training_tags":
            try:
                summary = json.loads(text)
            except (ValueError, TypeError):
                summary = None
            if isinstance(summary, dict):
                images = summary.get("dataset_images")
                dataset_images = images if isinstance(images, int) else None
                raw_tags = summary.get("tags")
                if isinstance(raw_tags, dict):
                    for tag, info in raw_tags.items():
                        if isinstance(info, list) and len(info) == 2:
                            try:
                                count = int(info[0])
                            except (TypeError, ValueError):
                                continue
                            tags[str(tag).casefold()] = (str(tag), count, str(info[1]))
        else:
            sidecar_cf.append(text.casefold())
    floor = _tag_match_floor(dataset_images)
    detail = []
    for term in terms:
        if term in name_cf or term in curated_cf or any(term in low for low in sidecar_cf):
            continue
        best = None
        for key, (tag, count, field) in tags.items():
            if term in key and (best is None or count > best[1]):
                best = (tag, count, field)
        if best is None or best[1] < floor:
            return False, detail
        detail.append({"term": term, "source": "training_tag_frequency",
                       "field": best[2], "tag": best[0], "count": best[1],
                       "dataset_images": dataset_images, "min_count": floor})
    return True, detail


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
                profile = match_profile(value, architecture=True)
                if profile:
                    hints.add(profile["name"])
        if len(hints) == 1:
            return {"family_hint": hints.pop(), "source": "untrusted_asset_metadata"}
    except (OSError, ValueError, TypeError):
        pass
    return {}


def search_assets(category="all", query="", offset=0, limit=SEARCH_PAGE_SIZE):
    """Search filenames and an incrementally built, process-local metadata index.

    Matches sourced only from embedded training tag-frequency tables are
    dataset evidence, not author claims: rare tags are filtered and survivors
    report ``match_detail`` with training counts (see ``_match_terms``).
    """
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
    # Index the whole scope up front so the first search returns complete
    # results instead of failing on first use. File reads run outside the
    # lock so concurrent searches and workflow identity lookups are not
    # stalled while indexing runs; the deadline only guards pathologically
    # large libraries, where repeated calls finish the index incrementally.
    deadline = time.monotonic() + INDEX_WAIT_SECONDS
    for cat, name, path, stat in records:
        key = os.path.normcase(path)
        signature = _signature(path)
        with _index_lock:
            cached = _index.get(key)
            if cached is not None and cached[1] != signature:
                cached = None  # changed on disk; needs re-reading
        if cached is None and time.monotonic() < deadline:
            sources, partial = _index_text(path)
            with _index_lock:
                current = _index.get(key)
                if current is not None and current[1] == signature:
                    cached = current  # another caller indexed it meanwhile
                else:
                    cached = (cat, signature, sources, partial)
                    _index[key] = cached
        if cached is None:
            pending += 1
        sources = cached[2] if cached else []
        incomplete += int(bool(cached and cached[3]))
        combined = " ".join([name] + [text for _, text in sources]).casefold()
        if not all(term in combined for term in terms):
            continue
        match_detail = []
        if terms:
            matched, match_detail = _match_terms(name, sources, terms)
            if not matched:
                continue
        match_source = "filename"
        snippet = name
        if terms and not all(term in name.casefold() for term in terms):
            # Prefer human-readable context; the tag summary is a last
            # resort so strong matches show the text that made them strong.
            ordered = ([s for s in sources if s[0] != "training_tags"]
                       + [s for s in sources if s[0] == "training_tags"])
            for source, text in ordered:
                lower = text.casefold()
                positions = [lower.find(term) for term in terms if term in lower]
                if positions:
                    pos = min(positions)
                    match_source = source
                    snippet = text[max(0, pos - 60):pos + 120].replace("\n", " ")
                    break
        row = {"category": cat, "name": name, "size_bytes": stat.st_size,
               "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d"),
               "match_source": match_source, "snippet": snippet}
        if match_detail:
            row["match_detail"] = match_detail
        results.append(row)
    note = ("Metadata search is incomplete; repeat from offset 0 to index more files."
            if pending else "Results reflect locally available indexed text, not semantic search.")
    if incomplete:
        note += " Some metadata was unreadable or truncated."
    if any("match_detail" in row for row in results):
        note += " match_detail marks results evidenced only by training tag data."
    return json.dumps({
        "query": query, "matches": len(results), "offset": offset,
        "next_offset": offset + limit if offset + limit < len(results) else None,
        "index_complete": pending == 0, "index_pending": pending,
        "metadata_incomplete": incomplete,
        "note": note,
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
