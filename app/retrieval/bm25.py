import re
from collections import Counter, defaultdict
from heapq import nsmallest
from math import log1p

from .tokenizer import query_terms, terms as token_groups, tokenize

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
        # Split identifiers must not count as several independent rare words.
        full_words = {full for full, _ in token_groups(query)}
        for word in full_words & terms:
            if (word.isalpha() and word not in self.postings
                    and len(word) > 4 and word.endswith("s")):
                for variant in (word[:-1], word[:-1] + "ed"):
                    if variant in self.postings:
                        terms.remove(word)
                        terms.add(variant)
                        full_words.add(variant)
                        break
        # Comparison questions often describe each alternative in a separate chunk.
        comparisons = set()
        if re.search(r"\b(?:compare|difference|versus|vs)\b", query, re.I):
            comparisons = {word.casefold() for word in re.findall(
                r"\b(?:[A-Za-z]+[a-z][A-Z][A-Za-z]*|[A-Z]{2,})\b", query)}
        scores = defaultdict(float)
        matches = Counter()
        selective = Counter()
        for term in sorted(terms):
            posting = self.postings.get(term)
            if not posting:
                continue
            df = len(posting)
            idf = log1p((self.size - df + 0.5) / (df + 0.5))
            for key, tf in posting.items():
                scores[key] += idf * tf * (self.k1 + 1) / (tf + self.norm[key])
                matches[key] += 1
                if term in full_words and df * 5 <= self.size:
                    selective[key] += 1

        # Coverage is independent of BM25 magnitude. Exact codes can stand alone.
        identifiers = {t for t in terms if any(c in t for c in ".-_+#")}
        codes = {t for t in identifiers if any(c.isdigit() for c in t)}
        if re.search(r"\bstand(?:s)? for\b", query, re.I):
            identifiers.update(t.casefold() for t in re.findall(r"\b[A-Z]{2,}\b", query))
        if codes:
            # Similar codes often share several components. Require a full code match.
            scores = {key: score for key, score in scores.items()
                      if any(key in self.postings.get(t, {}) for t in codes)}
        required = max(min(2, len(terms)), MIN_COVERAGE * len(terms))

        def supported(key):
            if matches[key] >= required:
                return True
            if any(key in self.postings.get(t, {}) for t in identifiers | comparisons):
                return True
            # Long questions can contain filler. Require two uncommon terms
            # and at least a third of the query before relaxing coverage.
            return (len(terms) >= 5 and selective[key] >= 2
                    and matches[key] * 3 >= len(terms))

        eligible = (key for key in scores if supported(key))
        best = nsmallest(limit, eligible, key=lambda key: (-scores[key], key))
        return [(key, scores[key]) for key in best]
