from embedding_service import embed_query
from chroma import collection

question = "What makes RAG improve responses?"

query_embedding = embed_query(question)

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2
)

print("\nQuestion:")
print(question)

print("\nRetrieved Documents:")

for i, doc in enumerate(results["documents"][0], start=1):
    print(f"\nResult {i}:")
    print(doc)

print("\nDistances:")
print(results["distances"][0])