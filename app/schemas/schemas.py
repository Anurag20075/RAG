from app.core.config import MAX_QUESTION_LENGTH
from uuid import UUID
from pydantic import BaseModel, Field, StringConstraints
from typing import Literal, Annotated, List, Optional


class SourceMetadata(BaseModel):
    source: str
    text: Optional[str] = None
    score: Optional[float] = None
    retrieval_mode: Optional[str] = None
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


Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class DocumentScope(BaseModel):
    document_ids: Optional[list[DocumentId]] = Field(default=None, min_length=1)


class ConversationCreate(DocumentScope):
    title: Optional[Title] = None


class ConversationRename(BaseModel):
    title: Title


class ConversationSummary(DocumentScope):
    conversation_id: UUID
    title: str
    created_at: str
    updated_at: str
    turn_count: int


class QuestionRequest(DocumentScope):
    retrieval_mode: Optional[Literal["dense", "bm25", "hybrid"]] = None
    rerank: Optional[bool] = None
    conversation_id: Optional[UUID] = None
    question: Annotated[str, StringConstraints(
        strip_whitespace=True, min_length=1,
        max_length=MAX_QUESTION_LENGTH
    )]


class QuestionResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceMetadata]


class Exchange(QuestionResponse):
    created_at: str


class ConversationHistory(ConversationSummary):
    turns: list[Exchange]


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
