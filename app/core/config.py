"""Process settings. Environment variables take precedence over project .env."""
import math
import os
from functools import cache, wraps
from threading import Lock
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def lazy_resource(factory):
    """Create a shared client only once, even on concurrent first requests."""
    lock = Lock()
    cached = cache(factory)

    @wraps(factory)
    def get():
        with lock:
            return cached()

    return get


def source_name(path: Path) -> str:
    """Avoid exposing configured absolute storage paths to API callers."""
    if path.parent == UPLOAD_DIR:
        return str(Path("uploads") / path.name)
    return str(path)


def positive_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        raise ValueError(f"{name} must be a positive integer.") from None
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def storage_path(name: str, default: str) -> Path:
    value = os.getenv(name, default).strip()
    if not value:
        raise ValueError(f"{name} cannot be empty.")
    return (ROOT / value).resolve()


UPLOAD_DIR = storage_path("UPLOAD_DIR", "uploads")
CHROMA_DB_PATH = storage_path("CHROMA_DB_PATH", "chroma_db")
CONVERSATION_DB_PATH = storage_path("CONVERSATION_DB_PATH", "conversations.sqlite3")
HISTORY_TURNS = positive_int("HISTORY_TURNS", 5)
HISTORY_MAX_CHARS = positive_int("HISTORY_MAX_CHARS", 4000)
COLLECTION_NAME = "neurostack_docs"
MAX_UPLOAD_BYTES = positive_int("MAX_UPLOAD_BYTES", 10485760)
MAX_PDF_PAGES = positive_int("MAX_PDF_PAGES", 200)
MAX_PDF_CHARACTERS = positive_int("MAX_PDF_CHARACTERS", 500000)
MAX_PDF_CHUNKS = positive_int("MAX_PDF_CHUNKS", 1200)
MAX_QUESTION_LENGTH = positive_int("MAX_QUESTION_LENGTH", 2000)
MAX_CONCURRENT_UPLOADS = positive_int("MAX_CONCURRENT_UPLOADS", 2)
WRITE_BATCH_SIZE = positive_int("WRITE_BATCH_SIZE", 128)
EMBEDDING_WORKERS = positive_int("EMBEDDING_WORKERS", 4)
PROVIDER_TIMEOUT_SECONDS = positive_int("PROVIDER_TIMEOUT_SECONDS", 30)
PROVIDER_ATTEMPTS = positive_int("PROVIDER_ATTEMPTS", 3)

# Keep index-compatible settings fixed until an explicit migration.
CHUNK_SIZE = 500
OVERLAP = 50
EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIMENSION = 768
MODEL = "openai/gpt-oss-20b"
# Provisional squared L2 cutoff for the current Java index.
MAX_L2_DISTANCE = float(os.getenv("MAX_L2_DISTANCE", "0.45"))
if not math.isfinite(MAX_L2_DISTANCE) or MAX_L2_DISTANCE < 0:
    raise ValueError("MAX_L2_DISTANCE must be finite and nonnegative.")

RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "dense").strip().lower()
if RETRIEVAL_MODE not in {"dense", "bm25", "hybrid"}:
    raise ValueError("RETRIEVAL_MODE must be dense, bm25 or hybrid.")
RETRIEVAL_TOP_K = positive_int("RETRIEVAL_TOP_K", 3)
_rerank = os.getenv("RERANK_ENABLED", "false").strip().lower()
if _rerank not in {"true", "false"}:
    raise ValueError("RERANK_ENABLED must be true or false.")
RERANK_ENABLED = _rerank == "true"
RERANK_CANDIDATE_K = positive_int("RERANK_CANDIDATE_K", 10)
DENSE_CANDIDATE_K = positive_int("DENSE_CANDIDATE_K", 10)
BM25_CANDIDATE_K = positive_int("BM25_CANDIDATE_K", 10)
RRF_K = positive_int("RRF_K", 60)
BM25_K1 = float(os.getenv("BM25_K1", "1.5"))
BM25_B = float(os.getenv("BM25_B", "0.75"))
if not math.isfinite(BM25_K1) or BM25_K1 <= 0 or not 0 <= BM25_B <= 1:
    raise ValueError("BM25 requires a positive finite k1 and b between zero and one.")
