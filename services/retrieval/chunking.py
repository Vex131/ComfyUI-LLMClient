"""Page-aware deterministic chunks with exact character provenance."""
import hashlib
import re

_HEADING = re.compile(r"(?m)^#{1,6}[ \t]+[^\n]*")
_BREAK = re.compile(r"\n[ \t]*\n|(?<=[.!?])\s+|\s+")
_NONSPACE = re.compile(r"\S")


def chunk_document(pages, token_count, max_tokens, overlap_tokens=0,
                   target_chars=None, overlap_chars=0):
    """Return page-local ranges, stable content passage IDs and heading sections.

    Counts are checked on every emitted chunk; the callback may include special
    tokens. Chunks never cross a page or a Markdown heading boundary.
    """
    if (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
            or isinstance(overlap_tokens, bool) or not isinstance(overlap_tokens, int) or not 0 <= overlap_tokens < max_tokens
            or (target_chars is not None and (isinstance(target_chars, bool) or not isinstance(target_chars, int) or target_chars < 1))
            or isinstance(overlap_chars, bool) or not isinstance(overlap_chars, int) or overlap_chars < 0
            or (target_chars is not None and overlap_chars >= target_chars)):
        raise ValueError("invalid chunk limits")
    def count(value):
        result = token_count(value)
        if isinstance(result, bool) or not isinstance(result, int) or result < 0:
            raise ValueError("invalid token count")
        return result
    chunks = []
    for number, item in enumerate(pages, 1):
        page = item.get("page", number) if isinstance(item, dict) else number
        text = item["text"] if isinstance(item, dict) else item
        if not isinstance(text, str):
            raise ValueError("page text must be a string")
        headings = list(_HEADING.finditer(text))
        spans = []
        previous = 0
        section = ""
        for heading in headings:
            if heading.start() > previous:
                spans.append((previous, heading.start(), section))
            previous = heading.start()
            section = heading.group().strip()
        spans.append((previous, len(text), section))
        for begin, stop, section in spans:
            start = begin
            while start < stop and _NONSPACE.search(text, start, stop):
                cap = min(stop, start + target_chars) if target_chars else stop
                # Binary search bounds callback work; always check the final
                # prefix, even for non-monotonic tokenizers.
                lo, hi = start + 1, cap
                best = start
                while lo <= hi:
                    mid = (lo + hi) // 2
                    if count(text[start:mid]) <= max_tokens:
                        best, lo = mid, mid + 1
                    else:
                        hi = mid - 1
                if best == start:
                    raise ValueError("one character exceeds token limit")
                end = best
                if best < stop:
                    choices = [m for m in _BREAK.finditer(text, start, best) if m.end() > start]
                    floor = start + max(1, (best - start) // 2)
                    for kind in ("paragraph", "sentence", "space"):
                        candidates = [m.end() for m in choices if m.end() >= floor and
                                      ((kind == "paragraph" and "\n" in m.group())
                                       or (kind == "sentence" and m.start() > start and text[m.start()-1] in ".!?")
                                       or kind == "space")]
                        if candidates:
                            end = candidates[-1]
                            break
                part = text[start:end]
                if count(part) > max_tokens:
                    raise ValueError("chunk exceeds token limit")
                digest = hashlib.sha256((str(page) + ":" + str(start) + ":" + str(end) + ":" + part).encode("utf-8")).hexdigest()
                if part.strip():
                    chunks.append({"text": part, "page": page, "start": start, "end": end,
                                   "section": section, "section_id": "%s:%s" % (page, begin),
                                   "passage_id": digest})
                if end >= stop:
                    break
                next_start = max(start + max(1, (end - start + 1) // 2), end - overlap_chars) if overlap_chars else end
                if overlap_tokens:
                    candidate = end
                    while candidate > start + 1 and count(text[candidate-1:end]) <= overlap_tokens:
                        candidate -= 1
                    next_start = max(start + max(1, (end - start + 1) // 2), min(next_start, candidate))
                    if overlap_chars:
                        next_start = max(next_start, end - overlap_chars)
                start = next_start
    return chunks
