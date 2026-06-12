import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768


def embed_documents(texts: list[str]):
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config={
            "output_dimensionality": EMBEDDING_DIMENSION
        }
    )

    return [embedding.values for embedding in response.embeddings]


def embed_query(query: str):
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=[query],
        config={
            "output_dimensionality": EMBEDDING_DIMENSION
        }
    )

    return response.embeddings[0].values