import re
from collections import Counter, defaultdict
from heapq import nsmallest
from math import log1p

from .tokenizer import query_terms, tokenize

MIN_COVERAGE = 0.60


class BM25:
    """Posting lists keyed by term. Text and metadata stay in the caller's snapshot."""

    def __init__(self, documents, k1=1.5, b=0.75):
        self.postings = defaultdict(dict)
        lengths = {}
        for key, text in documents:
            counts = Counter(tokenize(text))
            lengths[key] = sum(counts.values())
            for term, count in counts.items():
                self.postings[term][key] = count
        self.size = len(lengths)
        average = sum(lengths.values()) / max(1, self.size) or 1
        self.norm = {key: k1 * (1 - b + b * length / average)
                     for key, length in lengths.items()}
        self.k1 = k1

    def search(self, query, limit):
        terms = query_terms(query)
        scores = defaultdict(float)
        matches = Counter()
        for term in sorted(terms):
            posting = self.postings.get(term)
            if not posting:
                continue
            df = len(posting)
            idf = log1p((self.size - df + 0.5) / (df + 0.5))
            for key, tf in posting.items():
                scores[key] += idf * tf * (self.k1 + 1) / (tf + self.norm[key])
                matches[key] += 1

        # Coverage is independent of BM25 magnitude. Exact codes can stand alone.
        identifiers = {t for t in terms if any(c in t for c in ".-_+#")}
        codes = {t for t in identifiers if any(c.isdigit() for c in t)}
        if re.search(r"\bstand(?:s)? for\b", query, re.I):
            identifiers.update(t.casefold() for t in re.findall(r"\b[A-Z]{2,}\b", query))
        if codes:
            # Similar codes often share several components. Require a full code match.
            scores = {key: score for key, score in scores.items()
                      if any(key in self.postings.get(t, {}) for t in codes)}
        eligible = (key for key in scores if matches[key] >= max(min(2, len(terms)), MIN_COVERAGE * len(terms))
                    or any(key in self.postings.get(t, {}) for t in identifiers))
        best = nsmallest(limit, eligible, key=lambda key: (-scores[key], key))
        return [(key, scores[key]) for key in best]
