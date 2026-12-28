from contextlib import contextmanager
from threading import RLock

from app.core.config import BM25_B, BM25_K1
from .bm25 import BM25

index_lock = RLock()
# Serialize ingestion and deletion without blocking readers during embedding.
write_lock = RLock()
_owner = None
_snapshot = None


class KeywordIndex:
    def subset(self, keys):
        return KeywordIndex((key, *self.rows[key]) for key in keys if key in self.rows)

    def __init__(self, rows):
        self.rows = {key: (text, meta) for key, text, meta in rows
                     if isinstance(text, str) and text.strip()
                     and isinstance(meta, dict) and meta.get("source")}
        self.engine = BM25(((key, row[0]) for key, row in self.rows.items()), BM25_K1, BM25_B)

    @classmethod
    def load(cls, collection):
        def batches():
            for offset in range(0, collection.count(), 500):
                page = collection.get(include=["documents", "metadatas"], offset=offset, limit=500)
                yield from zip(page["ids"], page["documents"], page["metadatas"], strict=True)
        return cls(batches())


def snapshot(collection):
    global _owner, _snapshot
    with index_lock:
        if _owner is not collection or _snapshot is None:
            _snapshot = KeywordIndex.load(collection)
            _owner = collection
        return _snapshot


@contextmanager
def updating(collection):
    """Keep builds outside the write/rollback interval. Old readers can finish."""
    global _owner, _snapshot
    with index_lock:
        try:
            yield
        finally:
            if _owner is collection:
                _owner = _snapshot = None
