from pydantic import BaseModel
from typing import List, Optional


class SourceMetadata(BaseModel):
    source: str
    chunk_index: Optional[int] = None


class QuestionRequest(BaseModel):
    question: str


class QuestionResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceMetadata]


class UploadResponse(BaseModel):
    success: bool
    message: str
    filename: str
    chunks_created: int
    documents_in_db: int