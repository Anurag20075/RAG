import os
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=genai.types.HttpOptions(
        timeout=30_000,
        retry_options=genai.types.HttpRetryOptions(attempts=3, max_delay=4),
    ),
)

EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIMENSION = 768
EMBEDDING_WORKERS = 4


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

    if not response.embeddings or len(response.embeddings) != 1:
        raise ValueError("Expected one embedding per input.")
    values = response.embeddings[0].values
    if (not values or len(values) != EMBEDDING_DIMENSION
            or not all(isfinite(value) for value in values)):
        raise ValueError("Invalid embedding vector.")
    return values


def embed_documents(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for multiple documents.
    """

    # Limit queued work on failure and preserve input order within each group.
    vectors = []
    with ThreadPoolExecutor(max_workers=EMBEDDING_WORKERS) as pool:
        for start in range(0, len(texts), EMBEDDING_WORKERS):
            group = texts[start:start + EMBEDDING_WORKERS]
            vectors.extend(pool.map(get_embedding, group))
    return vectors


def embed_query(query: str) -> list[float]:
    """
    Generate embedding for a user query.
    """

    return get_embedding(query)
