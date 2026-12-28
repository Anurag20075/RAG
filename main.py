from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from config import MAX_CONCURRENT_UPLOADS, MAX_UPLOAD_BYTES, UPLOAD_DIR, source_name
import re
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from threading import BoundedSemaphore
from uuid import UUID
from fastapi.responses import JSONResponse
import conversation_service as conversations

from rag_service import ask_question
from chroma import get_collection
from document_service import DocumentMissing, delete_document, documents, selected_chunks
from pdf_service import InvalidPDF, PDFLimitExceeded, PreserveSourceError, process_pdf
from schemas import (
    ConversationCreate,
    ConversationRename,
    ConversationSummary,
    ConversationHistory,
    DocumentInfo,
    DocumentDeletion,
    QuestionRequest,
    QuestionResponse,
    UploadResponse
)

_upload_slots = BoundedSemaphore(MAX_CONCURRENT_UPLOADS)

app = FastAPI(
    title="NeuroStack API",
    description="RAG API powered by Gemini Embeddings, ChromaDB, and Groq.",
    version="1.0.0"
)


# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",   # React
        "http://localhost:5173"    # Vite
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "message": "NeuroStack API is running."
    }


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents():
    return documents(get_collection())


@app.get("/documents/{document_id}", response_model=DocumentInfo)
def document_details(document_id: str):
    try:
        return documents(get_collection(), document_id)[0]
    except DocumentMissing as exc:
        raise HTTPException(404, "Document not found.") from exc


@app.delete("/documents/{document_id}", response_model=DocumentDeletion)
def remove_document(document_id: str):
    try:
        return delete_document(get_collection(), document_id)
    except DocumentMissing as exc:
        raise HTTPException(404, "Document not found.") from exc
    except Exception as exc:
        raise HTTPException(500, "Deletion could not be confirmed. Refresh the document list.") from exc


@app.exception_handler(conversations.MissingConversation)
async def missing_conversation(request, exc):
    return JSONResponse(status_code=404, content={"detail": "Conversation not found."})


@app.post("/conversations", response_model=ConversationSummary, status_code=201)
def create_conversation(request: ConversationCreate = ConversationCreate()):
    if request.document_ids:
        try:
            selected_chunks(get_collection(), request.document_ids)
        except DocumentMissing as exc:
            raise HTTPException(404, "Document not found.") from exc
    return conversations.create(request.title, request.document_ids)


@app.get("/conversations", response_model=list[ConversationSummary])
def list_conversations():
    return conversations.summaries()


@app.get("/conversations/{conversation_id}", response_model=ConversationHistory)
def conversation_history(conversation_id: UUID):
    return conversations.history(str(conversation_id))


@app.patch("/conversations/{conversation_id}", response_model=ConversationSummary)
def rename_conversation(conversation_id: UUID, request: ConversationRename):
    return conversations.rename(str(conversation_id), request.title)


@app.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: UUID):
    conversations.delete(str(conversation_id))


@app.post(
    "/ask",
    response_model=QuestionResponse
)
def ask(request: QuestionRequest):

    try:
        if request.conversation_id is not None:
            return conversations.ask(str(request.conversation_id), request.question,
                                     request.document_ids, ask_question)
        if request.document_ids is None:
            return ask_question(request.question)
        return ask_question(request.question, document_ids=request.document_ids)
    except conversations.MissingConversation:
        raise
    except conversations.ConversationConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except DocumentMissing as exc:
        raise HTTPException(404, "Document not found.") from exc
    except Exception as exc:
        raise HTTPException(500, "Unable to answer question.") from exc


@app.post(
    "/upload",
    response_model=UploadResponse
)
def upload_pdf(
    file: UploadFile = File(...)
):

    # Leave worker capacity for questions while the local index is busy.
    if not _upload_slots.acquire(blocking=False):
        raise HTTPException(503, "Upload capacity reached. Try again later.")
    try:
        return _store_upload(file)
    finally:
        _upload_slots.release()


def _store_upload(file: UploadFile):
    name = PureWindowsPath(file.filename or "").name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "PDF upload size limit exceeded.")

    # Keep a readable suffix for source attribution. The server owns the path.
    label = re.sub(r"[^\w.-]", "_", name[:-4])[:80].strip(".") or "document"
    path = None
    remove_file = True
    try:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=UPLOAD_DIR, suffix=f"-{label}.pdf", delete=False) as output:
            path = UPLOAD_DIR / Path(output.name).name
            total = 0
            while block := file.file.read(65536):
                total += len(block)
                if total > MAX_UPLOAD_BYTES:
                    raise PDFLimitExceeded("PDF upload size limit exceeded.")
                output.write(block)

        result = process_pdf(str(path))
        remove_file = result["filename"] != source_name(path)
        return result
    except PreserveSourceError as exc:
        remove_file = False
        raise HTTPException(500, "Unable to process PDF.") from exc
    except PDFLimitExceeded as exc:
        raise HTTPException(413, str(exc)) from exc
    except InvalidPDF as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, "Unable to process PDF.") from exc
    finally:
        if path is not None and remove_file:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
