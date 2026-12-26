from pypdf import PdfReader
from pypdf.errors import PdfReadError
import os
import uuid

from embedding_service import embed_documents
from chroma import collection

MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "200"))
MAX_PDF_CHARACTERS = int(os.getenv("MAX_PDF_CHARACTERS", "500000"))
MAX_PDF_CHUNKS = int(os.getenv("MAX_PDF_CHUNKS", "1200"))


class InvalidPDF(ValueError):
    """Only use fixed, client-safe messages."""


class PDFLimitExceeded(InvalidPDF):
    pass


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50
) -> list[str]:
    """
    Split text into overlapping chunks.
    """

    if overlap >= chunk_size:
        raise ValueError(
            "overlap must be smaller than chunk_size"
        )

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        chunks.append(text[start:end])

        start += chunk_size - overlap

    return chunks


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract all text from a PDF file.
    """

    pages = []
    length = 0
    with open(pdf_path, "rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise InvalidPDF("Invalid PDF header.")
        stream.seek(0)
        try:
            reader = PdfReader(stream)
            if reader.is_encrypted:
                raise InvalidPDF("Encrypted PDFs are not supported.")
            if len(reader.pages) > MAX_PDF_PAGES:
                raise PDFLimitExceeded("PDF page limit exceeded.")
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    length += len(text) + int(bool(pages))
                    if length > MAX_PDF_CHARACTERS:
                        raise PDFLimitExceeded("PDF text limit exceeded.")
                    pages.append(text)
        except InvalidPDF:
            raise
        except (PdfReadError, ValueError, IndexError, KeyError, RecursionError) as exc:
            raise InvalidPDF("Could not read PDF.") from exc

    return "\n".join(pages).strip()


def process_pdf(pdf_path: str) -> dict:
    """
    Complete PDF ingestion pipeline.

    Steps:
    1. Extract text from PDF
    2. Chunk the text
    3. Generate embeddings
    4. Store chunks in ChromaDB

    Returns:
        Dictionary containing ingestion statistics.
    """

    # Step 1: Extract text
    text = extract_text_from_pdf(pdf_path)

    if not text:
        raise InvalidPDF(
            "No text could be extracted from the PDF."
        )

    # Step 2: Create chunks
    chunks = chunk_text(text)
    if len(chunks) > MAX_PDF_CHUNKS:
        raise PDFLimitExceeded("PDF chunk limit exceeded.")

    # Step 3: Generate embeddings
    embeddings = embed_documents(chunks)

    # Step 4: Generate unique IDs
    ids = [
        str(uuid.uuid4())
        for _ in chunks
    ]

    # Step 5: Create metadata
    metadatas = [
        {
            "source": pdf_path,
            "chunk_index": i
        }
        for i in range(len(chunks))
    ]

    # Step 6: Store in ChromaDB
    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return {
        "success": True,
        "message": "PDF processed successfully.",
        "filename": pdf_path,
        "chunks_created": len(chunks),
        "documents_in_db": collection.count()
    }
