from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import conversations, documents, questions
from app.services.conversation_service import MissingConversation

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


@app.exception_handler(MissingConversation)
async def missing_conversation(request, exc):
    return JSONResponse(status_code=404, content={"detail": "Conversation not found."})


app.include_router(documents.router)
app.include_router(conversations.router)
app.include_router(questions.router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
