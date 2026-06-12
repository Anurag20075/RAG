from embedding_service import embed_documents
from chroma import collection

documents = [
    "Spring Boot allows you to build stand-alone, production-grade Spring based Applications.",
    "Matryoshka Representation Learning allows truncating embeddings to save vector database storage.",
    "To configure a database in Spring, you typically use application.properties or application.yml.",
    "Retrieval-Augmented Generation (RAG) improves LLM responses by grounding them on external data."
]
embeddings = embed_documents(documents)

ids = [f"chunk_{i}" for i in range(len(documents))]


collection.add(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=[
        {"source": "uploaded_pdf"}
        for _ in documents
    ]
)

print("Documents stored successfully!")