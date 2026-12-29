from functools import partial

from fastapi import APIRouter, HTTPException

from app.schemas.schemas import QuestionRequest, QuestionResponse
from app.services import conversation_service as conversations
from app.services.document_service import DocumentMissing
from app.services.rag_service import ask_question

router = APIRouter()


@router.post(
    "/ask",
    response_model=QuestionResponse
)
def ask(request: QuestionRequest):

    try:
        answer = ask_question
        if request.retrieval_mode is not None or request.rerank is not None:
            answer = partial(ask_question, mode=request.retrieval_mode, rerank_enabled=request.rerank)
        if request.conversation_id is not None:
            return conversations.ask(str(request.conversation_id), request.question,
                                     request.document_ids, answer)
        if request.document_ids is None:
            return answer(request.question)
        return answer(request.question, document_ids=request.document_ids)
    except conversations.MissingConversation:
        raise
    except conversations.ConversationConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except DocumentMissing as exc:
        raise HTTPException(404, "Document not found.") from exc
    except Exception as exc:
        raise HTTPException(500, "Unable to answer question.") from exc
