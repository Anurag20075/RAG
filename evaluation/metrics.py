import csv
import json
import math
from pathlib import Path
import re
from statistics import mean

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

GUIDES = {"J": "java_concepts_guide.pdf", "R": "RAG System Evaluation Guide.pdf"}


def pdf_cases():
    data = {"calibration": [], "holdout": []}
    with (Path(__file__).resolve().parents[1] / "pdf_questions.psv").open(encoding="utf8") as file:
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


def average(values):
    values = list(values)
    return mean(values) if values else None


def ranking_metrics(rows):
    """Score final chunk IDs, independent of the retrieval score scale."""
    positive = [r for r in rows if r["expected_page"] is not None]
    negative = [r for r in rows if r["expected_page"] is None]
    ranks = [[i for i, key in enumerate(r["sources"][:3], 1) if key in labels(r)]
             for r in positive]
    return {
        "answerable": len(positive), "unsupported": len(negative),
        "hit@3": average(bool(hits) for hits in ranks),
        "mrr@3": average(1 / hits[0] if hits else 0 for hits in ranks),
        "recall@3": average(len(hits) / len(labels(r)) for hits, r in zip(ranks, positive)),
        "precision@3": average(len(hits) / 3 for hits in ranks),
        "unsupported_rejection": average(not r["sources"] for r in negative),
    }


def retrieval(rows, cutoff):
    positive = [r for r in rows if r["expected_page"] is not None]
    negative = [r for r in rows if r["expected_page"] is None]
    hits = [len(labels(r).intersection(accepted(r, cutoff))) for r in positive]
    rejected = sum(not accepted(r, cutoff) for r in negative)
    return {"recall@3": average(n / len(labels(r)) for n, r in zip(hits, positive)),
            "hit@3": average(bool(n) for n in hits), "precision@3": sum(hits) / (3 * len(positive)) if positive else None,
            "unsupported_rejection": rejected / len(negative) if negative else None}


def calibrate(rows, current):
    if len({r["expected_page"] is None for r in rows}) < 2:
        return None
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
        "supported_fact_rate": average(r["supported_fact"] for r in positive),
        "source_hit_rate": average(bool(labels(r).intersection(r["sources"])) for r in positive),
        "unsupported_fallback_rate": average(r["fallback"] for r in negative),
        "false_fallback_rate": average(r["fallback"] for r in positive),
        "mean_question_ms": round(mean(r["ms"] for r in rows), 2) if rows else None,
    }
