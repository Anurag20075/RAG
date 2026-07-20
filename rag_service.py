from embedding_service import get_embedding
from llm_service import generate_answer
from chroma import collection


def retrieve_context(query: str, n_results: int = 3):

    query_embedding = get_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "distances", "metadatas"]
    )

    documents = results["documents"][0] if results["documents"] else []
    distances = results["distances"][0] if results["distances"] else []
    metadatas = results["metadatas"][0] if results["metadatas"] else []

    return documents, distances, metadatas


def generate_rag_answer(
    question: str,
    context_chunks: list[str]
):

    if not context_chunks:
        return (
            "I cannot find the answer "
            "in the provided documents."
        )

    context = "\n\n".join(
        f"Source Chunk:\n{chunk}"
        for chunk in context_chunks
    )

    prompt = f"""
You are NeuroStack, an AI assistant for document question answering.

Answer ONLY using the provided context.

Rules:
- Do not use outside knowledge.
- If the answer cannot be found in the context, say:
  "I cannot find the answer in the provided documents."
- Keep answers concise and accurate.

Context:
{context}

Question:
{question}

Answer:
"""

    return generate_answer(prompt)


def ask_question(
    question: str,
    n_results: int = 3
):

    chunks, distances, metadatas = retrieve_context(
        question,
        n_results
    )

    answer = generate_rag_answer(
        question,
        chunks
    )

    return {
        "question": question,
        "answer": answer,
        "sources": metadatas
    }