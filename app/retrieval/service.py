"""Scores are squared L2 distances in dense mode and relevance scores otherwise."""
from dataclasses import dataclass
import math

from app.core.config import BM25_CANDIDATE_K, DENSE_CANDIDATE_K, RRF_K
from .fusion import rrf
from .index import snapshot


@dataclass(frozen=True)
class Hit:
    key: str
    text: str
    metadata: dict
    score: float | None  # Continuations have no independent retrieval score.


def dense_hits(results, cutoff):
    def column(name):
        return results[name][0] if results.get(name) else []

    documents = column("documents")
    ids = column("ids") if "ids" in results else [str(i) for i in range(len(documents))]
    for key, text, distance, meta in zip(ids, documents, column("distances"),
                                        column("metadatas"), strict=True):
        if not isinstance(text, str) or not text.strip():
            continue
        if not isinstance(distance, (float, int)) or not math.isfinite(distance):
            continue
        if not 0 <= distance <= cutoff or not isinstance(meta, dict) or not meta.get("source"):
            continue
        yield Hit(key, text, meta, distance)


def search(collection, query, mode, limit, cutoff, embed, index=None, *, chunk_ids=None):
    if chunk_ids is not None:
        count = len(chunk_ids)
    else:
        count = len(index.rows) if mode == "bm25" and index is not None else collection.count()
    if not count or limit <= 0:
        return []
    if mode not in ("dense", "bm25", "hybrid"):
        raise ValueError("Invalid retrieval mode")
    if mode != "bm25":
        if collection.configuration["hnsw"]["space"] != "l2":
            raise ValueError("Retrieval cutoff requires a squared L2 index.")
        depth = limit if mode == "dense" else max(limit, DENSE_CANDIDATE_K)
        result = collection.query(query_embeddings=[embed(query)], n_results=min(count, depth),
                                  **({"ids": chunk_ids} if chunk_ids is not None else {}),
                                  include=["documents", "distances", "metadatas"])
        dense = list(dense_hits(result, cutoff))
        if chunk_ids is not None:
            allowed = set(chunk_ids)
            dense = [hit for hit in dense if hit.key in allowed]
        if mode == "dense":
            return dense[:limit]

    index = index if index is not None else snapshot(collection)
    if chunk_ids is not None:
        index = index.subset(chunk_ids)
    lexical = index.engine.search(query, max(limit, BM25_CANDIDATE_K))
    if mode == "bm25":
        return [Hit(key, *index.rows[key], score) for key, score in lexical[:limit]]

    # Only evidence admitted by its own retriever gets a vote.
    rows = {hit.key: (hit.text, hit.metadata) for hit in dense}
    keyword_ids = [key for key, _ in lexical]
    ranked = rrf([rows, keyword_ids], RRF_K)
    rows.update((key, index.rows[key]) for key in keyword_ids)
    return [Hit(key, *rows[key], score) for key, score in ranked[:limit]]
