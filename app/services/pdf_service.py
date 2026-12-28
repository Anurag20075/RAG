from pypdf import PdfReader
from pypdf.errors import PdfReadError
from pathlib import Path
from hashlib import sha256
from uuid import uuid4

from app.services.embedding_service import embed_documents
from app.database.chroma import get_collection
from app.retrieval.index import updating, write_lock
from app.core.config import (
    CHUNK_SIZE, OVERLAP, WRITE_BATCH_SIZE, MAX_PDF_PAGES,
    MAX_PDF_CHARACTERS, MAX_PDF_CHUNKS, source_name,
)



class PreserveSourceError(RuntimeError):
    """The database may already reference the newly uploaded file."""


class InvalidPDF(ValueError):
    """Only use fixed, client-safe messages."""


class PDFLimitExceeded(InvalidPDF):
    pass


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP
) -> list[str]:
    """
    Split text into overlapping chunks.
    """

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Require 0 <= overlap < chunk_size")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        chunks.append(text[start:end])
        if end >= len(text):
            break

        start += chunk_size - overlap

    return chunks


def _read_pdf(pdf_path: str) -> tuple[str, list[tuple[int, str]]]:

    pages = []
    length = 0
    with open(pdf_path, "rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise InvalidPDF("Invalid PDF header.")
        stream.seek(0)
        digest = sha256()
        while block := stream.read(65536):
            digest.update(block)
        stream.seek(0)
        try:
            reader = PdfReader(stream)
            if reader.is_encrypted:
                raise InvalidPDF("Encrypted PDFs are not supported.")
            if len(reader.pages) > MAX_PDF_PAGES:
                raise PDFLimitExceeded("PDF page limit exceeded.")
            for number, page in enumerate(reader.pages, start=1):
                text = page.extract_text()
                if text:
                    length += len(text) + int(bool(pages))
                    if length > MAX_PDF_CHARACTERS:
                        raise PDFLimitExceeded("PDF text limit exceeded.")
                    pages.append((number, text))
        except InvalidPDF:
            raise
        except (PdfReadError, ValueError, IndexError, KeyError, RecursionError) as exc:
            raise InvalidPDF("Could not read PDF.") from exc

    return digest.hexdigest(), pages


def extract_text_from_pdf(pdf_path: str) -> str:
    _, pages = _read_pdf(pdf_path)
    return "\n".join(text for _, text in pages).strip()


def process_pdf(pdf_path: str) -> dict:
    document_id, chunks, page_numbers = prepare_pdf(pdf_path)
    # Serialize check and insert in the local server, including concurrent retries.
    with write_lock:
        return _index_document(source_name(Path(pdf_path)), document_id, chunks, page_numbers)


def prepare_pdf(pdf_path: str):
    """Validate and chunk without indexing or calling a provider."""
    document_id, pages = _read_pdf(pdf_path)
    chunks = []
    page_numbers = []
    for number, text in pages:
        parts = chunk_text(text.strip())
        chunks.extend(parts)
        page_numbers.extend([number] * len(parts))
        if len(chunks) > MAX_PDF_CHUNKS:
            raise PDFLimitExceeded("PDF chunk limit exceeded.")
    if not chunks:
        raise InvalidPDF("No text could be extracted from the PDF.")

    return document_id, chunks, page_numbers


def _index_document(path, document_id, chunks, page_numbers):
    collection = get_collection()
    prefix = f"{document_id}:pages-v1:{CHUNK_SIZE}:{OVERLAP}"
    ids = [f"{prefix}:{i}" for i in range(len(chunks))]
    existing = collection.get(ids=ids, include=["metadatas"])
    found = set(existing["ids"])
    missing = [i for i, key in enumerate(ids) if key not in found]
    source = existing["metadatas"][0]["source"] if found else path

    if missing:
        documents = [chunks[i] for i in missing]
        embeddings = embed_documents(documents)
        if len(embeddings) != len(documents):
            raise ValueError("Embedding count does not match chunk count.")
        attempt = uuid4().hex
        metadata = [
            {
                "source": source,
                "document_id": document_id,
                "page_number": page_numbers[i],
                "chunk_index": i,
                "ingestion_attempt": attempt,
            }
            for i in missing
        ]
        with updating(collection):
            try:
                for start in range(0, len(missing), WRITE_BATCH_SIZE):
                    batch = slice(start, start + WRITE_BATCH_SIZE)
                    collection.add(
                        ids=[ids[i] for i in missing[batch]],
                        documents=documents[batch],
                        embeddings=embeddings[batch],
                        metadatas=metadata[batch],
                    )
            except Exception:
                # A failed add can leave partial records. Never delete earlier chunks.
                try:
                    collection.delete(where={"ingestion_attempt": attempt})
                except Exception as exc:
                    raise PreserveSourceError("Could not confirm rollback") from exc
                raise

    try:
        count = collection.count()
        documents_count = _document_count(collection, count)
    except Exception as exc:
        if source == path:
            raise PreserveSourceError("Indexed but count unavailable") from exc
        raise

    return {
        "success": True,
        "message": "PDF processed successfully." if missing else "PDF already indexed.",
        "filename": source,
        "document_id": document_id,
        "duplicate": not missing,
        "chunks_created": len(missing),
        "documents_in_db": count,
        "total_chunks_in_db": count,
        "total_documents_in_db": documents_count,
    }


def _document_count(collection, count: int) -> int:
    """Count fingerprints, using source paths for pre-fingerprint records."""
    identities = set()
    for offset in range(0, count, 500):
        page = collection.get(include=["metadatas"], limit=500, offset=offset)
        for row in page["metadatas"]:
            if row and (row.get("document_id") or row.get("source")):
                identities.add(row.get("document_id") or row["source"])
    return len(identities)
