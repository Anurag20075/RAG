import re
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from threading import BoundedSemaphore

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.config import MAX_CONCURRENT_UPLOADS, MAX_UPLOAD_BYTES, UPLOAD_DIR, source_name
from app.database.chroma import get_collection
from app.schemas.schemas import DocumentDeletion, DocumentInfo, UploadResponse
from app.services.document_service import DocumentMissing, delete_document, documents
from app.services.pdf_service import InvalidPDF, PDFLimitExceeded, PreserveSourceError, process_pdf

_upload_slots = BoundedSemaphore(MAX_CONCURRENT_UPLOADS)

router = APIRouter()


@router.get("/documents", response_model=list[DocumentInfo])
def list_documents():
    return documents(get_collection())


@router.get("/documents/{document_id}", response_model=DocumentInfo)
def document_details(document_id: str):
    try:
        return documents(get_collection(), document_id)[0]
    except DocumentMissing as exc:
        raise HTTPException(404, "Document not found.") from exc


@router.delete("/documents/{document_id}", response_model=DocumentDeletion)
def remove_document(document_id: str):
    try:
        return delete_document(get_collection(), document_id)
    except DocumentMissing as exc:
        raise HTTPException(404, "Document not found.") from exc
    except Exception as exc:
        raise HTTPException(500, "Deletion could not be confirmed. Refresh the document list.") from exc


@router.post(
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
