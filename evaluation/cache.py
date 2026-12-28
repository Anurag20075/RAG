import hashlib
import json
import math
import sqlite3
from threading import RLock

from app.core.config import EMBEDDING_MODEL, EMBEDDING_DIMENSION, CHROMA_DB_PATH, COLLECTION_NAME


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def vector_key(kind, text):
    return digest("gemini-v1", EMBEDDING_MODEL, EMBEDDING_DIMENSION, kind, text)


def valid(vector):
    return (isinstance(vector, list) and len(vector) == EMBEDDING_DIMENSION
            and all(isinstance(x, (int, float)) and math.isfinite(x) for x in vector))


class Store:
    def __init__(self, path=None, preview=False):
        self.lock = RLock()
        if path and not preview:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(":memory:" if preview or not path else path,
                                  check_same_thread=False, isolation_level=None)
        if preview and path and path.exists():
            source = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
            try:
                source.backup(self.db)
            finally:
                source.close()
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS results(key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS attempts(
                provider TEXT, started REAL, reserved INTEGER, actual INTEGER, status TEXT);
            CREATE TABLE IF NOT EXISTS cooldown(provider TEXT PRIMARY KEY, until REAL);
        """)

    def get(self, key):
        with self.lock:
            row = self.db.execute("SELECT value FROM results WHERE key=?", (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def put(self, key, value):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO results VALUES (?,?)",
                            (key, json.dumps(value, allow_nan=False)))


def existing_vectors(wanted):
    """Read compatible Chroma insert records without opening a writable client.

    The local queue may be pruned. Missing or unverified records are cache misses.
    """
    from array import array
    path = CHROMA_DB_PATH / "chroma.sqlite3"
    if not wanted or not path.is_file():
        return {}
    found = {}
    try:
        db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        try:
            for identity, text in wanted.items():
                row = db.execute("""
                    SELECT q.vector,q.metadata FROM embeddings_queue q
                    JOIN embeddings e ON e.embedding_id=q.id AND e.seq_id=q.seq_id
                    JOIN segments s ON s.id=e.segment_id
                    JOIN collections c ON c.id=s.collection
                    WHERE c.name=? AND c.dimension=? AND q.id=? AND q.encoding='FLOAT32'
                """, (COLLECTION_NAME, EMBEDDING_DIMENSION, identity)).fetchone()
                if not row or not row[0]:
                    continue
                meta = json.loads(row[1] or "{}")
                if (meta.get("chroma:document") != text or
                        meta.get("document_id") != identity.split(":")[0] or
                        meta.get("embedding_model", EMBEDDING_MODEL) != EMBEDDING_MODEL):
                    continue
                values = array("f", row[0]).tolist()
                if valid(values):
                    found[vector_key("document", text)] = values
        finally:
            db.close()
    except (sqlite3.Error, ValueError, TypeError):
        pass
    return found
