from pypdf import PdfReader
import uuid

from embedding_service import embed_documents
from chroma import collection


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

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:
        extracted_text = page.extract_text()

        if extracted_text:
            text += extracted_text + "\n"

    return text.strip()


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
        raise ValueError(
            "No text could be extracted from the PDF."
        )

    # Step 2: Create chunks
    chunks = chunk_text(text)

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