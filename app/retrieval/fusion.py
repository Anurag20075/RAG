from collections import defaultdict


def rrf(rankings, k=60):
    """Each unique ID contributes once per ranked list. Break ties by ID."""
    if k <= 0:
        raise ValueError("RRF_K must be positive")
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
