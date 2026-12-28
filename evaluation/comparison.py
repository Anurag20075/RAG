"""Local retrieval comparisons. No provider clients, checkpoint writes or generation."""
from contextlib import ExitStack, closing
import json
import math
import re
import sqlite3
from statistics import median
from time import perf_counter
import tracemalloc
from uuid import uuid4

from app.core.config import (MAX_L2_DISTANCE, RRF_K, DENSE_CANDIDATE_K, BM25_CANDIDATE_K,
                    BM25_K1, BM25_B)
from app.retrieval.index import KeywordIndex
from app.retrieval.bm25 import MIN_COVERAGE
from app.retrieval.service import search
from .cache import valid, vector_key
from .metrics import offline_encoder, ranking_metrics
from .runner import fixtures, select
from .settings import STATE

METHODS = ("dense", "bm25", "hybrid")


def cached_vectors(path, kind, texts):
    """Use an immutable database only while the Phase 7 writer is idle."""
    if not path.is_file():
        return {}
    if any(path.with_name(path.name + suffix).exists() for suffix in ("-wal", "-journal")):
        raise RuntimeError("Close active evaluation writers before comparing")
    vectors = {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for text in texts:
            row = db.execute("SELECT value FROM results WHERE key=?",
                             (vector_key(kind, text),)).fetchone()
            if row:
                value = json.loads(row[0])
                if valid(value):
                    vectors[text] = value
    return vectors


def summarize_method(rows):
    times = sorted(r["ms"] for r in rows)
    result = ranking_metrics(rows)
    result.update(median_ms=round(median(times), 4) if times else None,
                  p95_ms=round(times[math.ceil(.95 * len(times)) - 1], 4) if times else None)
    for name, pattern in (("identifier", r"\b[A-Z]+-[A-Z]+-\d+\b"),
                          ("abbreviation", r"\b[A-Z]{2,}\b")):
        subset = [r for r in rows if re.search(pattern, r["question"]) and r["expected_page"]]
        result[name] = {"count": len(subset), "hit@3": ranking_metrics(subset)["hit@3"]}
    return result


def compare(cfg, guides=False, split="holdout", methods=METHODS, path=STATE):
    if cfg.mode not in ("offline", "cached") or not set(methods) <= set(METHODS):
        raise ValueError("Comparison is local only")
    data, texts, _ = fixtures(guides)
    cases = select(data, split, cfg.questions)
    questions = [q for _, q, _, _ in cases]
    need_dense = any(m != "bm25" for m in methods)
    report = dict(mode=cfg.mode, dataset="guides" if guides else "synthetic",
                  stage="retrieval", selected=len(cases), chunks=len(texts),
                  provider_requests=0, status="complete", calibration=[], holdout=[],
                  settings=dict(cutoff=MAX_L2_DISTANCE, dense_depth=DENSE_CANDIDATE_K,
                                bm25_depth=BM25_CANDIDATE_K, rrf_k=RRF_K,
                                k1=BM25_K1, b=BM25_B, min_coverage=MIN_COVERAGE))
    if not need_dense:
        report["vectors"] = "none"
    elif cfg.mode == "cached":
        report["vectors"] = "cached Gemini"
        docs = cached_vectors(path, "document", texts.values())
        queries = cached_vectors(path, "query", questions)
        report["missing_chunks"] = sum(t not in docs for t in texts.values())
        report["missing_queries"] = sum(q not in queries for q in questions)
        cases = [case for case in cases if not report["missing_chunks"] and case[1] in queries]
    else:
        report["vectors"] = "simulated word overlap"
        encode = offline_encoder(texts.values())
        docs = {t: encode(t) for t in texts.values()}
        queries = {q: encode(q) for q in questions}

    report["paired"] = len(cases)
    if len(cases) != report["selected"]:
        report["status"] = "partial"
    if not cases:
        report["reason"] = "No complete cached corpus and query pairs"
        return report

    rows = [(str(key), text, {"source": str(key), "label": key}) for key, text in texts.items()]
    index = None
    if any(m != "dense" for m in methods):
        tracing = tracemalloc.is_tracing()
        if not tracing:
            tracemalloc.start()
        try:
            start = perf_counter()
            index = KeywordIndex(rows)
            report["bm25_build_ms"] = round((perf_counter() - start) * 1000, 3)
            if not tracing:
                report["bm25_peak_python_bytes"] = tracemalloc.get_traced_memory()[1]
        finally:
            if not tracing:
                tracemalloc.stop()

    with ExitStack() as stack:
        collection = None
        if need_dense:
            import chromadb
            from chromadb.config import Settings
            db = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
            collection = db.create_collection("comparison-" + uuid4().hex, embedding_function=None)
            stack.callback(db.delete_collection, collection.name)
            collection.add(ids=[key for key, _, _ in rows], documents=list(texts.values()),
                           metadatas=[m for _, _, m in rows],
                           embeddings=[docs[t] for t in texts.values()])

        for name, question, expected, _ in cases:
            for method in methods:
                def retrieve(cutoff):
                    hits = search(collection, question, method, 3, cutoff,
                                  queries.__getitem__ if need_dense else None, index)
                    return [hit.metadata["label"] for hit in hits]

                raw = retrieve(math.inf)  # Warm up and diagnose the effect of the dense gate.
                start = perf_counter()
                sources = retrieve(MAX_L2_DISTANCE)
                elapsed = (perf_counter() - start) * 1000
                report[name].append(dict(method=method, question=question, expected_page=expected,
                                         sources=sources, no_dense_cutoff=raw, ms=elapsed))

    report["summary"] = {}
    for name in ("calibration", "holdout"):
        if not report[name]:
            continue
        report["summary"][name] = {}
        for method in methods:
            subset = [r for r in report[name] if r["method"] == method]
            metrics = summarize_method(subset)
            metrics["no_dense_cutoff"] = ranking_metrics(
                [dict(r, sources=r["no_dense_cutoff"]) for r in subset])
            report["summary"][name][method] = metrics
    return report
