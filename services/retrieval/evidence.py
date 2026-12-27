"""Shared rank-based evidence selection; incompatible model scores never mix."""
import json
import math


def _text_evidence(row, collection_id):
    provenance = row.get("provenance", {})
    citation = {key: row[key] for key in (
        "document_id", "document_revision", "passage_id", "page", "section", "start", "end",
        "index_id", "index_revision") if key in row}
    citation["collection_id"] = collection_id
    asset_id = provenance.get("asset_id")
    if asset_id:
        citation.update(asset_id=asset_id, source_revision=provenance["source_revision"])
    return {
        "evidence_id": "text:" + str(row.get("passage_id", row.get("id"))),
        "collection_id": collection_id, "modality": "text",
        "evidence_type": {"ocr": "ocr_text", "caption": "generated_image_caption"}.get(
            provenance.get("derivative_type"), provenance.get("derivative_type", "original_extracted_text")),
        "generated": provenance.get("generated", False), "citation": citation,
        # Text is in the backwards-compatible results array, not duplicated here.
        "text_reference": row.get("passage_id", row.get("id")),
        "rerank_score": row.get("rerank_score"),
    }


def _media_evidence(row, collection_id):
    matches = row.get("matches", [])
    event = ""
    if row["kind"] in ("audio", "video"):
        event = ":" + json.dumps([match.get("timestamp") for match in matches], separators=(",", ":"))
    evidence = {
        "evidence_id": "media:" + row["asset_id"] + ":" + row["source_revision"] + event,
        "collection_id": collection_id, "modality": row.get("logical_modality", row["kind"]),
        "evidence_type": ("sampled_video_frame" if row.get("logical_modality") == "video" else
                          {"image": "image", "video": "sampled_video_frame",
                           "audio": "audio_segment"}[row["kind"]]),
        "generated": False,
        "citation": {"collection_id": collection_id, "asset_id": row["asset_id"],
                     "source_revision": row["source_revision"]},
        "media_reference": {"collection_id": collection_id, "asset_id": row["asset_id"],
                            "source_revision": row["source_revision"], "kind": row["kind"],
                             "matches": matches},
    }
    if row.get("logical_modality") == "video":
        evidence["native_provenance"] = row.get("native_provenance", [])
    return evidence


def select_evidence(text_rows, media_rows, *, collection_id, limit=5,
                    context_bytes=16000, context_tokens=None, token_count=None,
                    media_limit=4, max_duration=120.0, base=None, intent="mixed"):
    """RRF of text and media ranked lists, one final serialized evidence budget.

    Raw model similarities are provenance only. Primary hits precede expanded
    text neighbors. Distinct non-overlapping events are preserved when supplied
    as separate candidates. Text tokens use the caller's explicit counter;
    serialized bytes are a transport bound, not provider token usage.
    """
    for value in (limit, context_bytes, media_limit):
        if type(value) is not int or value < 0:
            raise ValueError("invalid evidence budget")
    if context_tokens is not None and (
            type(context_tokens) is not int or context_tokens < 0 or not callable(token_count)):
        raise ValueError("text token budget requires a counter")
    if type(max_duration) not in (int, float) or not math.isfinite(max_duration) or max_duration < 0:
        raise ValueError("invalid duration budget")
    if intent not in ("mixed", "text", "image", "audio", "video"):
        raise ValueError("invalid retrieval intent")
    ranked = {}
    for channel, rows in (("text", text_rows), ("media", media_rows)):
        for rank, row in enumerate(rows, 1):
            evidence = (_text_evidence(row, collection_id) if channel == "text"
                        else _media_evidence(row, collection_id))
            key = evidence["evidence_id"]
            # Still-image derivatives describe one revision of one asset.
            # Group their support without collapsing distinct temporal events
            # in an audio recording or video.
            provenance = row.get("provenance", {})
            if channel == "media" and row["kind"] == "image":
                key = "image:" + row["asset_id"] + ":" + row["source_revision"]
            elif channel == "text" and provenance.get("modality") == "image":
                key = "image:" + provenance["asset_id"] + ":" + provenance["source_revision"]
            if key not in ranked:
                ranked[key] = {"row": row, "evidence": evidence, "channel": channel,
                               "score": 0.0, "ranks": [], "supports": []}
            ranked[key]["score"] += 1 / (60 + rank)
            ranked[key]["ranks"].append({"channel": channel, "rank": rank})
            if all(item[1]["evidence_id"] != evidence["evidence_id"] for item in ranked[key]["supports"]):
                ranked[key]["supports"].append((channel, evidence, row))
    ordered = sorted(ranked.values(), key=lambda hit: (
        all(bool(item[2].get("expanded")) for item in hit["supports"]),
        -hit["score"], hit["evidence"]["evidence_id"]))
    output = dict(base or {}, results=[], media=[], evidence=[])
    output["selection"] = {
        "method": "reciprocal_rank_fusion",
        "omitted": sum(len(hit["supports"]) for hit in ordered),
        "text_tokens": 0, "token_measurement": "caller_text_counter",
        "media_duration": 0.0, "serialized_byte_limit": context_bytes,
        "coverage": "selected_evidence_only",
    }
    selection = output["selection"]

    def fits():
        return len(json.dumps(output, ensure_ascii=False, allow_nan=False).encode("utf-8")) <= context_bytes

    def admit(item, hit, primary=None):
        channel, evidence, row = item
        text = row.get("text", "") if channel == "text" else ""
        needed = token_count(text) if context_tokens is not None and text else 0
        seconds = row.get("duration", 0.0) if channel == "media" else 0.0
        if type(needed) is not int or needed < 0:
            raise ValueError("invalid evidence token count")
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("invalid evidence duration")
        if ((channel == "media" and len(output["media"]) >= media_limit)
                or selection["media_duration"] + seconds > max_duration
                or (context_tokens is not None
                    and selection["text_tokens"] + needed > context_tokens)):
            return None
        evidence = dict(evidence)
        if primary is None:
            evidence.update(rank_provenance=hit["ranks"], fusion_score=hit["score"])
            output["evidence"].append(evidence)
        else:
            primary.setdefault("supporting_evidence", []).append(evidence)
        rows = output["results" if channel == "text" else "media"]
        rows.append(row)
        selection["omitted"] -= 1
        selection["text_tokens"] += needed
        selection["media_duration"] += seconds
        if not fits():
            rows.pop()
            selection["omitted"] += 1
            selection["text_tokens"] -= needed
            selection["media_duration"] -= seconds
            if primary is None:
                output["evidence"].pop()
            else:
                primary["supporting_evidence"].pop()
                if not primary["supporting_evidence"]:
                    del primary["supporting_evidence"]
            return None
        return evidence

    pending = []
    for hit in ordered:
        if len(output["evidence"]) >= limit:
            continue
        # Primary admission is global: captions cannot consume another hit's
        # budget before that primary has been considered.
        supports = sorted(hit["supports"], key=lambda item: (
            item[0] != ("text" if intent == "text" else "media"),))
        primary = admit(supports[0], hit)
        if primary is not None:
            pending.append((primary, hit, supports[1:]))
    for primary, hit, supports in pending:
        for support in supports:
            admit(support, hit, primary)
    if not fits():
        raise ValueError("Evidence byte budget is too small for response metadata.")
    return output
