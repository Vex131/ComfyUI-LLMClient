"""Exact bounded-page semantic search, FTS5 and reciprocal-rank fusion."""
import heapq
import json
import math
import re
import struct
import functools
import os

from .indexing import _pack, _vectors


def _snapshot(function):
    @functools.wraps(function)
    def wrapped(store, *args, **kwargs):
        owned = not store.db.in_transaction
        if owned:
            store.db.execute("BEGIN")
        try:
            result = function(store, *args, **kwargs)
            if owned:
                store.db.commit()
            return result
        except BaseException:
            if owned:
                store.db.rollback()
            raise
    return wrapped


def _unpack(blob, dimensions):
    if not isinstance(blob, (bytes, bytearray, memoryview)) or not isinstance(dimensions, int) or dimensions < 1 or dimensions > 65536 or len(blob) != dimensions * 4:
        raise ValueError("corrupt embedding vector")
    vector = struct.unpack("<%sf" % dimensions, blob)
    if not all(math.isfinite(v) for v in vector) or not any(vector):
        raise ValueError("corrupt embedding vector")
    return vector


@_snapshot
def search(store, owner, collection_id, query, mode="hybrid", limit=5, embed=None,
           model=None, device="CPU", dimensions=None, source=None, document_id=None,
           page=None, neighbors=0, candidate_limit=100, page_size=256,
           lexical_candidates=None, semantic_candidates=None, exact_phrase=False,
           relevance_threshold=None, context_bytes=None, context_tokens=None,
           token_count=None, passage_limit=None, index_id=None, rerank=None,
              rerank_candidates=None, diagnostics=None, primary_only=False,
              excluded_document_ids=()):
    """Search current ready revision. Threshold is cosine similarity, never RRF.

    Context budgets cover returned hits and their neighbors together; passages
    that do not fit are omitted, not truncated. `score` is cosine in semantic
    mode and RRF otherwise; explicit score/rank fields are always present.
    """
    if mode not in ("lexical", "semantic", "hybrid") or not isinstance(query, str):
        raise ValueError("invalid search")
    lexical_candidates = candidate_limit if lexical_candidates is None else lexical_candidates
    semantic_candidates = candidate_limit if semantic_candidates is None else semantic_candidates
    for value, maximum in ((limit, 1000), (candidate_limit, 1000), (page_size, 1000),
                           (lexical_candidates, 1000), (semantic_candidates, 1000)):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
            raise ValueError("invalid search bounds")
    if not isinstance(neighbors, int) or isinstance(neighbors, bool) or not 0 <= neighbors <= 5:
        raise ValueError("invalid search bounds")
    if rerank_candidates is None:
        rerank_candidates = min(candidate_limit, 256)
    if type(rerank_candidates) is not int or not 1 <= rerank_candidates <= 256:
        raise ValueError("invalid rerank bounds")
    for value in (context_bytes, context_tokens, passage_limit):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise ValueError("invalid context budget")
    if context_tokens is not None and not callable(token_count):
        raise ValueError("context token counter required")
    if relevance_threshold is not None:
        if mode == "lexical" or isinstance(relevance_threshold, bool) or not isinstance(relevance_threshold, (int, float)) or not math.isfinite(relevance_threshold) or not -1 <= relevance_threshold <= 1:
            raise ValueError("invalid semantic relevance threshold")
    col = store._collection(owner, collection_id)
    build = store.db.execute("SELECT * FROM builds WHERE id=? AND collection_id=? AND state='ready'",
                             (index_id or col["active_build"], collection_id)).fetchone()
    if not build or build["revision"] != col["revision"]:
        raise RuntimeError("collection has no current ready index")
    identity = json.loads(build["identity"])
    if mode != "lexical" and (embed is None or model != identity[0] or dimensions != identity[1]):
        raise ValueError("query embedding identity mismatch")
    filters, params = ["ch.build_id=?"], [build["id"]]
    for name, value in (("source", source), ("document_id", document_id), ("page", page)):
        if value is not None:
            filters.append("ch.%s=?" % name)
            params.append(value)
    if excluded_document_ids:
        excluded = sorted(set(excluded_document_ids))
        if len(excluded) > 10000 or any(not isinstance(value, str) for value in excluded):
            raise ValueError("Invalid excluded document scope.")
        filters.append("ch.document_id NOT IN (" + ",".join("?" for _ in excluded) + ")")
        params.extend(excluded)
    where = " AND ".join(filters)
    lexical = []
    if mode != "semantic":
        terms = re.findall(r"\w+", query, flags=re.UNICODE)
        if terms:
            expression = ('"' + query.replace('"', '""') + '"') if exact_phrase else " OR ".join('"%s"' % t for t in terms[:64])
            # BM25 statistics are scoped to this immutable build. Retain the
            # reconstructable RAM index across queries, never write search state
            # into the authoritative database.
            from .lexical_cache import scoped_index
            database = store.db if store.path == ":memory:" else os.path.normcase(os.path.realpath(store.path))
            with scoped_index((database, owner, collection_id, build["id"], "fts-v1"),
                              store.db.execute("SELECT id,text FROM chunks WHERE build_id=?", (build["id"],))) as scoped:
                eligible = {r[0] for r in store.db.execute("SELECT ch.id FROM chunks ch WHERE " + where, params)}
                for ident, text in scoped.execute(
                        "SELECT rowid,text FROM passages WHERE passages MATCH ? ORDER BY bm25(passages),rowid",
                        (expression,)):
                    if ident in eligible and (not exact_phrase or query.casefold() in text.casefold()):
                        lexical.append(ident)
                        if len(lexical) >= lexical_candidates:
                            break
    semantic = []
    semantic_scores = {}
    if mode != "lexical":
        response = embed(model, [query], purpose="query", device=device, dimensions=dimensions, cancel=None)
        actual = response.get("identity", response.get("revision"))
        actual = str(actual) if actual is not None else None
        if actual != build["fingerprint"]:
            raise ValueError("query embedding model revision mismatch")
        packed, dim = _pack(_vectors(response, 1)[0])
        q = _unpack(packed, dim)
        qnorm = math.sqrt(sum(x*x for x in q))
        heap = []
        after = 0
        while True:
            rows = store.db.execute("SELECT ch.id,ch.vector,ch.dimensions,ch.text FROM chunks ch WHERE " + where +
                                    " AND ch.id>? ORDER BY ch.id LIMIT ?", params + [after, page_size]).fetchall()
            if not rows:
                break
            for row in rows:
                if exact_phrase and query.casefold() not in row["text"].casefold():
                    continue
                vector = _unpack(row["vector"], row["dimensions"])
                if len(vector) != len(q):
                    raise ValueError("embedding dimensions mismatch")
                norm = math.sqrt(sum(x*x for x in vector))
                score = sum(a*b for a, b in zip(q, vector)) / (qnorm * norm)
                if relevance_threshold is not None and score < relevance_threshold:
                    continue
                item = (score, -row["id"])
                if len(heap) < semantic_candidates:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
            after = rows[-1]["id"]
        ranked = sorted(heap, reverse=True)
        semantic = [-item[1] for item in ranked]
        semantic_scores = {-ident: score for score, ident in ranked}
    scores, lexical_ranks = {}, {}
    for ranking in (lexical, semantic):
        for rank, ident in enumerate(ranking, 1):
            scores[ident] = scores.get(ident, 0) + 1 / (60 + rank)
    lexical_ranks.update((ident, rank) for rank, ident in enumerate(lexical, 1))
    if relevance_threshold is not None:
        scores = {ident: score for ident, score in scores.items() if ident in semantic_scores}
    columns = "id,document_id,document_revision,passage_id,ordinal,source,page,start,end,text,section,section_id"
    candidates = []
    for ident in sorted(scores, key=lambda i: (-scores[i], i)):
        row = dict(store.db.execute("SELECT " + columns + " FROM chunks WHERE id=?", (ident,)).fetchone())
        row.update(semantic_score=semantic_scores.get(ident), lexical_rank=lexical_ranks.get(ident),
                   fusion_score=scores[ident], score=semantic_scores[ident] if mode == "semantic" else scores[ident])
        candidates.append(row)
    # Media text is not an independent authoritative document. Verify selected
    # candidates against their original revision before reranking or delivery.
    # This is bounded by ranked candidates, not every source in the collection.
    source_status = {}
    if candidates and store.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='retrieval_media_assets'").fetchone():
        from .multimodal import MultimodalService
        source_status = MultimodalService(store).validate_document_sources(
            owner, collection_id, [row["document_id"] for row in candidates])
    if diagnostics is not None:
        diagnostics["stale_media_documents"] = sum(value is None for value in source_status.values())
        diagnostics["source_coverage"] = (
            "incomplete_stale_sources" if diagnostics["stale_media_documents"] else "selected_sources_verified")
    candidates = [row for row in candidates if source_status.get(row["document_id"], {}) is not None]
    if rerank is not None and candidates:
        if not callable(rerank):
            raise ValueError("invalid reranker")
        candidates = candidates[:rerank_candidates]
        ranking = rerank(query, [row["text"] for row in candidates])
        ranked = ranking.get("results") if isinstance(ranking, dict) else None
        if not isinstance(ranked, list) or len(ranked) != len(candidates):
            raise ValueError("invalid reranker output")
        ordered, seen = [], set()
        for item in ranked:
            if (not isinstance(item, dict) or type(item.get("index")) is not int
                    or not 0 <= item["index"] < len(candidates) or item["index"] in seen
                    or type(item.get("relevance_score")) not in (int, float)):
                raise ValueError("invalid reranker output")
            try:
                score = float(item["relevance_score"])
            except (OverflowError, ValueError):
                raise ValueError("invalid reranker output") from None
            if not math.isfinite(score):
                raise ValueError("invalid reranker output")
            seen.add(item["index"])
            ordered.append(dict(candidates[item["index"]], rerank_score=score))
        candidates = ordered
    for row in candidates:
        row["provenance"] = source_status.get(
            row["document_id"], {"derivative_type": "original_extracted_text", "generated": False})
    if primary_only:
        # A verifier shortlist is independent of the final generation budget.
        if diagnostics is not None:
            diagnostics.update(ranked_primary_candidates=len(candidates),
                               verification_shortlist_limit=limit,
                               verification_shortlist_returned=min(limit, len(candidates)),
                               verification_shortlist_omitted=max(0, len(candidates) - limit))
        return candidates[:limit]
    return finalize_results(
        store, owner, collection_id, candidates, limit=limit, neighbors=neighbors,
        context_bytes=context_bytes, context_tokens=context_tokens, token_count=token_count,
        passage_limit=passage_limit, index_id=build["id"])


@_snapshot
def finalize_results(store, owner, collection_id, candidates, *, limit=5, neighbors=0,
                     context_bytes=None, context_tokens=None, token_count=None,
                     passage_limit=None, index_id=None, assessments=None):
    """Budget accepted primaries first, then expand authoritative contextual rows.

    This also fences asynchronous verification against source/index replacement.
    No retrieval, reranking or verification inference is repeated here.
    """
    collection = store._collection(owner, collection_id)
    build_id = index_id or collection["active_build"]
    build = store.db.execute(
        "SELECT * FROM builds WHERE id=? AND collection_id=? AND state='ready'",
        (build_id, collection_id)).fetchone()
    if (not build or build["revision"] != collection["revision"]
            or build_id != collection["active_build"]):
        raise RuntimeError("Evidence index changed during selection.")
    if type(limit) is not int or not 1 <= limit <= 1000 or type(neighbors) is not int or not 0 <= neighbors <= 5:
        raise ValueError("invalid selection bounds")
    for value in (context_bytes, context_tokens, passage_limit):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("invalid context budget")
    if context_tokens is not None and not callable(token_count):
        raise ValueError("context token counter required")
    columns = "id,document_id,document_revision,passage_id,ordinal,source,page,start,end,text,section,section_id"
    authoritative = []
    for candidate in candidates:
        original = store.db.execute(
            "SELECT " + columns + " FROM chunks WHERE id=? AND build_id=?",
            (candidate["id"], build_id)).fetchone()
        if original is None or any(candidate.get(key) != original[key] for key in original.keys()):
            raise RuntimeError("Evidence source changed during selection.")
        authoritative.append({key: value for key, value in candidate.items() if key != "neighbors"})
    source_status = {}
    if authoritative and store.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='retrieval_media_assets'").fetchone():
        from .multimodal import MultimodalService
        source_status = MultimodalService(store).validate_document_sources(
            owner, collection_id, [row["document_id"] for row in authoritative])
    used_bytes = used_tokens = used_passages = 0
    def fits(text):
        nonlocal used_bytes, used_tokens, used_passages
        size = len(text.encode("utf-8"))
        tokens = token_count(text) if context_tokens is not None else 0
        if type(tokens) is not int or tokens < 0:
            raise ValueError("invalid context token count")
        if ((context_bytes is not None and used_bytes + size > context_bytes)
                or (context_tokens is not None and used_tokens + tokens > context_tokens)
                or (passage_limit is not None and used_passages >= passage_limit)):
            return False
        used_bytes += size
        used_tokens += tokens
        used_passages += 1
        return True
    result = []
    # Discarded primaries never trigger expansion or consume neighbour budgets.
    for row in authoritative:
        if len(result) >= limit:
            break
        if source_status.get(row["document_id"], {}) is not None and fits(row["text"]):
            result.append(row)
    seen = {row["id"] for row in result}
    returned = {row["id"]: row for row in result}
    if neighbors:
        for row in result:
            row["neighbors"] = []
            for near in store.db.execute("SELECT " + columns + """ FROM chunks WHERE build_id=?
                AND document_id=? AND document_revision=? AND page=? AND section_id=? AND ordinal BETWEEN ? AND ?
                AND id!=? ORDER BY ordinal""", (build_id, row["document_id"], row["document_revision"], row["page"],
                row["section_id"], row["ordinal"] - neighbors, row["ordinal"] + neighbors, row["id"])):
                near = dict(near)
                # Neighbors belong to the same verified source document.
                if source_status.get(near["document_id"], {}) is None:
                    continue
                if near["id"] in seen:
                    row.setdefault("related_passage_ids", []).append(near["passage_id"])
                    continue
                if near["id"] not in seen and fits(near["text"]):
                    seen.add(near["id"])
                    near["relationship"] = {"type": "neighbor", "primary_id": row["id"],
                                            "primary_passage_id": row["passage_id"],
                                            "ordinal_offset": near["ordinal"] - row["ordinal"]}
                    near["evidence_role"] = "context"
                    near["verification"] = dict((assessments or {}).get(
                        near["id"], {"status": "not_assessed"}))
                    if near["id"] in (assessments or {}):
                        near["independently_assessed"] = True
                    row["neighbors"].append(near)
                    returned[near["id"]] = near
    for row in returned.values():
        row["provenance"] = source_status.get(
            row["document_id"], {"derivative_type": "original_extracted_text", "generated": False})
    return result
