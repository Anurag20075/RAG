import chromadb

from embedding_service import get_embedding
from llm_service import generate_answer

CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "neurostack_docs"

# Connect to Chroma
chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
collection = chroma_client.get_collection(name=COLLECTION_NAME)


def retrieve_context(query_text: str, n_results: int = 3):
    """
    Embed the query and retrieve relevant chunks from Chroma.
    """

    query_embedding = get_embedding(query_text)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "distances", "metadatas"]
    )

    documents = results["documents"][0] if results["documents"] else []
    distances = results["distances"][0] if results["distances"] else []
    metadatas = results["metadatas"][0] if results["metadatas"] else []

    return documents, distances, metadatas


def generate_rag_answer(question: str, context_chunks: list[str]) -> str:
    """
    Build the RAG prompt and generate an answer using Groq.
    """

    if not context_chunks:
        return "I couldn't find any relevant information in the uploaded documents."

    context_str = "\n\n".join(
        [f"Source Chunk:\n{chunk}" for chunk in context_chunks]
    )

    prompt = f"""
You are NeuroStack, an AI assistant for document question answering.

Use ONLY the information contained in the provided context.

Rules:
- If the answer is not present, say:
  "I cannot find the answer in the provided documents."
- Do not use outside knowledge.
- Be concise and accurate.

Context:
{context_str}

Question:
{question}

Answer:
"""

    return generate_answer(prompt)


if __name__ == "__main__":

    user_question = (
        "Who invented Python?"
    )

    print(f"\nUser Question: {user_question}")

    print("\nRetrieving relevant context from ChromaDB...")

    retrieved_chunks, distances, metadatas = retrieve_context(
        user_question,
        n_results=3
    )

    for i, (chunk, distance) in enumerate(
        zip(retrieved_chunks, distances),
        start=1
    ):
        print(f"\n--- Retrieved Chunk {i} ---")
        print(f"Distance: {distance:.4f}")
        print(chunk[:300] + "...")

    print("\nGenerating grounded answer using Groq (Llama 3.1)...")

    answer = generate_rag_answer(
        user_question,
        retrieved_chunks
    )

    print("\n### Generated Answer ###")
    print(answer)