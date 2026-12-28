from uuid import UUID

from fastapi import APIRouter, HTTPException

from app.database.chroma import get_collection
from app.schemas.schemas import (
    ConversationCreate, ConversationHistory, ConversationRename, ConversationSummary,
)
from app.services import conversation_service as conversations
from app.services.document_service import DocumentMissing, selected_chunks

router = APIRouter()


@router.post("/conversations", response_model=ConversationSummary, status_code=201)
def create_conversation(request: ConversationCreate = ConversationCreate()):
    if request.document_ids:
        try:
            selected_chunks(get_collection(), request.document_ids)
        except DocumentMissing as exc:
            raise HTTPException(404, "Document not found.") from exc
    return conversations.create(request.title, request.document_ids)


@router.get("/conversations", response_model=list[ConversationSummary])
def list_conversations():
    return conversations.summaries()


@router.get("/conversations/{conversation_id}", response_model=ConversationHistory)
def conversation_history(conversation_id: UUID):
    return conversations.history(str(conversation_id))


@router.patch("/conversations/{conversation_id}", response_model=ConversationSummary)
def rename_conversation(conversation_id: UUID, request: ConversationRename):
    return conversations.rename(str(conversation_id), request.title)


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: UUID):
    conversations.delete(str(conversation_id))
