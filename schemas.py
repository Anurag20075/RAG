from config import MAX_QUESTION_LENGTH
from pydantic import BaseModel, Field, StringConstraints
from typing import Annotated, List, Optional


class SourceMetadata(BaseModel):
    source: str
    document_id: Optional[str] = None
    page_number: Optional[int] = None
    chunk_index: Optional[int] = None


DocumentId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    indexed_pages: list[int]
    chunk_count: int


class DocumentDeletion(BaseModel):
    document_id: str
    chunks_deleted: int
    file_status: str


class QuestionRequest(BaseModel):
    document_ids: Optional[list[DocumentId]] = Field(default=None, min_length=1)
    question: Annotated[str, StringConstraints(
        strip_whitespace=True, min_length=1,
        max_length=MAX_QUESTION_LENGTH
    )]


class QuestionResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceMetadata]


class UploadResponse(BaseModel):
    document_id: str
    duplicate: bool
    success: bool
    message: str
    filename: str
    chunks_created: int
    documents_in_db: int  # Legacy chunk count
    total_chunks_in_db: int
    total_documents_in_db: int
