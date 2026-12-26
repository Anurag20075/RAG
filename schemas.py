from config import MAX_QUESTION_LENGTH
from pydantic import BaseModel, StringConstraints
from typing import Annotated, List, Optional


class SourceMetadata(BaseModel):
    source: str
    document_id: Optional[str] = None
    page_number: Optional[int] = None
    chunk_index: Optional[int] = None


class QuestionRequest(BaseModel):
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
