"""Keep identifiers intact and also index useful component terms."""
import re
import unicodedata

_TOKEN = re.compile(r"\bo\s*\(\s*log\s+n\s*\)|\w+(?:[.\-]\w+)*(?:\+\+|#)?", re.I)
_BOUNDARY = re.compile(r"[._-]|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_STOP = frozenset("""
a an and are as at be by can could did do does for from give how i in into is it
me of on or please should tell that the their this to was what when where which
who why will with would you your explain describe name according guide document
""".split())


def terms(text):
    """Yield the full form and its variants once per occurrence."""
    normalized = unicodedata.normalize("NFKC", text)
    for match in _TOKEN.finditer(normalized):
        raw = match.group()
        full = " ".join(raw.casefold().split())
        parts = _BOUNDARY.split(raw.rstrip("+#"))
        yield full, tuple(dict.fromkeys([full, *(p.casefold() for p in parts if p)]))


def tokenize(text):
    return [token for _, variants in terms(text) for token in variants]


def query_terms(text):
    return {term for term in tokenize(text) if term not in _STOP}
