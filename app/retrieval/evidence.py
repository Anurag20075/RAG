"""Final evidence checks after ranking, without embedding or rewriting stored text."""
import re

from app.core.config import CHUNK_SIZE, OVERLAP
from .index import snapshot
from .service import Hit
from .tokenizer import query_terms, terms

_NUMBER = r"\d+(?:\.\d+)*(?![\w]|\.\d)"
_RELEASE = re.compile(
    rf"\b(?P<name>[A-Za-z][\w+#-]*)\s+(?:(?:version|release)\s+|v)?(?P<num>{_NUMBER})",
    re.I,
)
_END = re.compile(r"[.!?](?:\s+|$)")


def _version_checks(query):
    for match in _RELEASE.finditer(query):
        name, number = match.groups()
        if name.lower() in {"version", "release"}:
            yield re.compile(rf"\b(?:version\s+|release\s+|v){re.escape(number)}(?!\w|\.\d)", re.I)
        elif (name[0].isupper() or re.search(r"\b(?:version|release|v\d)", match[0], re.I)
              or re.search(r"\b(?:features?|release|upgrade|version|new in)\b", query, re.I)):
            if name.lower() in {"list", "give", "show", "name", "top", "first", "last", "in", "for", "of"}:
                continue
            yield re.compile(
                rf"\b{re.escape(name)}\s+(?:(?:version|release)\s+|v)?{re.escape(number)}(?!\w|\.\d)",
                re.I,
            )


def _continuation(hit, rows, allowed):
    meta = hit.metadata
    if not meta.get("source"):
        return None
    suffix = hit.text[-OVERLAP:]
    found = None
    for key, (text, other) in rows.items():
        if key == hit.key or (allowed is not None and key not in allowed):
            continue
        if not text.startswith(suffix) or len(text) <= OVERLAP:
            continue
        if any(meta.get(k) != other.get(k) for k in ("document_id", "source", "page_number")):
            continue
        pos = meta.get("chunk_index")
        if pos is not None and (not isinstance(pos, int) or other.get("chunk_index") != pos + 1):
            continue
        if found is not None:
            return None  # Ambiguous legacy overlap.
        found = Hit(key, text, other, None)
    return found


def finalize(collection, query, hits, limit, chunk_ids=None):
    """Use at most one continuation, inside the original passage budget."""
    chosen = hits[:limit]
    if not chosen:
        return []
    words = query_terms(query) & {full for full, _ in terms(query)}
    if OVERLAP and limit > 1:
        for i, hit in enumerate(chosen):
            if len(hit.text) != CHUNK_SIZE:
                continue
            tail = _END.split(hit.text.rstrip())[-1]
            if not any(full in words for full, _ in terms(tail)):
                continue
            following = _continuation(hit, snapshot(collection).rows,
                                      set(chunk_ids) if chunk_ids is not None else None)
            if following is None or any(x.key == following.key for x in chosen):
                continue
            if len(chosen) == limit:
                if i == limit - 1:
                    continue
                retained = {full for x in chosen[:-1] for full, _ in terms(x.text)}
                if any(full in words - retained for full, _ in terms(chosen[-1].text)):
                    continue
                chosen.pop()
            chosen.insert(i + 1, following)
            break

    for check in _version_checks(query):
        if not any(check.search(x.text) for x in chosen):
            return []
    return chosen
