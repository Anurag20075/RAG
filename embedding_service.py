import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIMENSION = 768


def get_embedding(text: str) -> list[float]:
    """
    Generate an embedding for a single piece of text.
    """

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config={
            "output_dimensionality": EMBEDDING_DIMENSION
        }
    )

    return response.embeddings[0].values


def embed_documents(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for multiple documents.
    """

    return [get_embedding(text) for text in texts]


def embed_query(query: str) -> list[float]:
    """
    Generate embedding for a user query.
    """

    return get_embedding(query)