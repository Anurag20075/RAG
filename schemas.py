import os
from pydantic import BaseModel, StringConstraints
from typing import Annotated, List, Optional


class SourceMetadata(BaseModel):
    source: str
    chunk_index: Optional[int] = None


class QuestionRequest(BaseModel):
    question: Annotated[str, StringConstraints(
        strip_whitespace=True, min_length=1,
        max_length=int(os.getenv("MAX_QUESTION_LENGTH", "2000"))
    )]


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
