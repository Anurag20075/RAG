"""Run as a standalone process. Only --live calls the configured providers."""
import argparse
import csv
from contextlib import ExitStack
import json
import math
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

GUIDES = {"J": "java_concepts_guide.pdf", "R": "RAG System Evaluation Guide.pdf"}


def pdf_cases():
    data = {"calibration": [], "holdout": []}
    with Path(__file__).with_name("pdf_questions.psv").open(encoding="utf8") as file:
        for row in csv.DictReader(file, delimiter="|"):
            data[row["split"]].append((row["question"], row["evidence"].split() or None,
                                       row["fact"] or None))
    return data


def labels(row):
    expected = row["expected_page"]
    return set(expected) if isinstance(expected, list) else {expected}


def matches(fact, text):
    normalize = lambda value: " ".join(value.lower().split())
    return bool(re.search(r"(?<!\w)" + re.escape(normalize(fact)) + r"(?!\w)", normalize(text)))


def write_pdf(path, pages):
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(612, 792)
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 10 Tf 30 750 Td <" + text.encode("ascii").hex().encode() + b"> Tj ET")
        page[NameObject("/Contents")] = stream
    writer.write(str(path))


def offline_encoder(pages):
    # Deterministic test double. Never uses answer labels.
    def tokens(text):
        return set(re.findall(r"\w+", text.lower())) - {"the", "is", "a", "for", "in", "at", "from"}

    vocabulary = sorted(set.union(*(tokens(p) for p in pages)))

    def encode(text):
        words = tokens(text)
        vector = [float(word in words) for word in vocabulary]
        vector.append(float(not any(vector)))
        norm = math.sqrt(sum(vector))
        return [x / norm for x in vector]

    return encode


def accepted(row, cutoff):
    return [page for page, distance in row["neighbors"] if distance <= cutoff]


def retrieval(rows, cutoff):
    positive = [r for r in rows if r["expected_page"] is not None]
    negative = [r for r in rows if r["expected_page"] is None]
    hits = [len(labels(r).intersection(accepted(r, cutoff))) for r in positive]
    rejected = sum(not accepted(r, cutoff) for r in negative)
    return {"recall@3": mean(n / len(labels(r)) for n, r in zip(hits, positive)),
            "hit@3": mean(bool(n) for n in hits), "precision@3": sum(hits) / (3 * len(positive)),
            "unsupported_rejection": rejected / len(negative)}


def calibrate(rows, current):
    candidates = {0.0, current, *(d for r in rows for _, d in r["neighbors"])}

    def score(cutoff):
        metrics = retrieval(rows, cutoff)
        return (metrics["recall@3"] + metrics["unsupported_rejection"],
                -abs(current - cutoff), -cutoff)

    return max(candidates, key=score)


def summarize(rows):
    positive = [r for r in rows if r["expected_page"] is not None]
    negative = [r for r in rows if r["expected_page"] is None]
    return {
        "supported_fact_rate": mean(r["supported_fact"] for r in positive),
        "source_hit_rate": mean(bool(labels(r).intersection(r["sources"])) for r in positive),
        "unsupported_fallback_rate": mean(r["fallback"] for r in negative),
        "false_fallback_rate": mean(r["fallback"] for r in positive),
        "mean_question_ms": round(mean(r["ms"] for r in rows), 2),
    }


def run(live=False, guides=False):
    import chromadb
    from chromadb.config import Settings
    import pdf_service
    import rag_service as rag

    from config import UPLOAD_DIR
    data = pdf_cases() if guides else json.loads(Path(__file__).with_name("evaluation.json").read_text())
    paths = [UPLOAD_DIR / name for name in GUIDES.values()] if guides else []
    pages = ([pdf_service.extract_text_from_pdf(str(p)) for p in paths if not live]
             if guides else data["pages"])
    aliases = {}

    def key(m):
        if not guides:
            return m["page_number"]
        return f'{aliases[m["document_id"]]}{m["page_number"]}:{m["chunk_index"]}'
    db = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    collection = db.create_collection("eval-" + uuid4().hex, embedding_function=None)
    cutoff = rag.MAX_L2_DISTANCE
    with ExitStack() as stack:
        stack.callback(db.delete_collection, collection.name)
        if not guides:
            path = Path(stack.enter_context(TemporaryDirectory())) / "fixture.pdf"
            write_pdf(path, pages)
            paths.append(path)
        for service in (pdf_service, rag):
            stack.enter_context(patch.object(service, "get_collection", return_value=collection))
        if not live:
            encode = offline_encoder(pages)
            stack.enter_context(patch.object(pdf_service, "embed_documents",
                                             lambda texts: list(map(encode, texts))))
            stack.enter_context(patch.object(rag, "embed_query", encode))
            stack.enter_context(patch.object(rag, "generate_answer",
                lambda prompt, **kw: json.loads(prompt)["excerpts"][0]))

        start = perf_counter()
        for path in paths:
            upload = pdf_service.process_pdf(str(path))
            if guides:
                aliases[upload["document_id"]] = next(k for k,v in GUIDES.items() if v == path.name)
        ingestion_ms = round(1000 * (perf_counter() - start), 2)
        if not guides and upload["chunks_created"] != len(pages):
            raise ValueError("Expected one indexed chunk per fixture page")
        indexed = collection.get(include=["metadatas", "documents"])
        evidence = {key(m): text for m, text in zip(indexed["metadatas"], indexed["documents"])}
        if guides:
            for _, expected, fact in data["calibration"] + data["holdout"]:
                for label in expected or []:
                    if not matches(fact, evidence.get(label, "")):
                        raise ValueError(f"Evidence mismatch at {label}: {fact}")

        raw = []
        query = collection.query

        def observe(**kwargs):
            result = query(**kwargs)
            raw[:] = [(key(m), d) for m, d in zip(
                result["metadatas"][0], result["distances"][0], strict=True)]
            return result

        stack.enter_context(patch.object(collection, "query", observe))
        report = {"mode": "live" if live else "offline simulation", "ingestion_ms": ingestion_ms,
                  "current_cutoff": cutoff, "documents": GUIDES if guides else "synthetic",
                  "chunks": len(evidence)}
        for split in ("calibration", "holdout"):
            rows = []
            for question, expected, fact in data[split]:
                start = perf_counter()
                result = rag.ask_question(question)
                elapsed = round(1000 * (perf_counter() - start), 2)
                sources = [key(m) for m in result["sources"]]
                answer = result["answer"]
                supported = bool(fact and matches(fact, answer) and any(
                    label in sources and matches(fact, evidence[label])
                    for label in (expected if guides else [expected])))
                rows.append(dict(question=question, expected_page=expected, neighbors=raw.copy(),
                                 sources=sources, answer=answer, fallback=answer == rag.FALLBACK,
                                 supported_fact=supported, ms=elapsed))
            report[split] = rows
        candidate = calibrate(report["calibration"], cutoff)
        held = report["holdout"]
        report["summary"] = {**summarize(held), "current": retrieval(held, cutoff),
                             "unfiltered": retrieval(held, math.inf),
                             "candidate_cutoff": candidate, "candidate": retrieval(held, candidate)}
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Send selected text to Gemini and Groq")
    parser.add_argument("--guides", action="store_true", help="Evaluate the two labeled upload PDFs")
    parser.add_argument("--details", action="store_true", help="Include per-question results")
    args = parser.parse_args()
    try:
        report = run(args.live, args.guides)
    except Exception as exc:
        raise SystemExit(f"Evaluation failed ({type(exc).__name__}). Check provider and local settings.") from None
    if not args.details:
        del report["calibration"], report["holdout"]
    print(json.dumps(report, indent=2))
