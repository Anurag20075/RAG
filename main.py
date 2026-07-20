from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import os
import shutil

from rag_service import ask_question
from pdf_service import process_pdf
from schemas import (
    QuestionRequest,
    QuestionResponse,
    UploadResponse
)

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


@app.post(
    "/ask",
    response_model=QuestionResponse
)
def ask(request: QuestionRequest):

    try:
        response = ask_question(request.question)

        return response

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


@app.post(
    "/upload",
    response_model=UploadResponse
)
async def upload_pdf(
    file: UploadFile = File(...)
):

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    uploads_dir = "uploads"
    os.makedirs(uploads_dir, exist_ok=True)

    file_path = os.path.join(
        uploads_dir,
        file.filename
    )

    try:
        # Save uploaded PDF
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(
                file.file,
                buffer
            )

        # Process PDF
        result = process_pdf(file_path)

        return result

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing PDF: {str(e)}"
        )

    finally:
        file.file.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )