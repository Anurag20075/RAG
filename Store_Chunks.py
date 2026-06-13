# from embedding_service import embed_documents
# from chroma import collection

# documents = [
#     "Spring Boot allows you to build stand-alone, production-grade Spring based Applications.",
#     "Matryoshka Representation Learning allows truncating embeddings to save vector database storage.",
#     "To configure a database in Spring, you typically use application.properties or application.yml.",
#     "Retrieval-Augmented Generation (RAG) improves LLM responses by grounding them on external data."
# ]
# embeddings = embed_documents(documents)

# ids = [f"chunk_{i}" for i in range(len(documents))]


# collection.add(
#     ids=ids,
#     documents=documents,
#     embeddings=embeddings,
#     metadatas=[
#         {"source": "uploaded_pdf"}
#         for _ in documents
#     ]
# )

# print("Documents stored successfully!")

from pypdf import PdfReader
import uuid

from embedding_service import embed_documents
from chroma import collection


def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])

        start += chunk_size - overlap

    return chunks


# ===== STEP 1: Read PDF =====
pdf_path = "java_theory_guide.pdf"   # Change this if your PDF name is different

reader = PdfReader(pdf_path)

text = ""

for page_number, page in enumerate(reader.pages):
    extracted_text = page.extract_text()

    if extracted_text:
        text += extracted_text + "\n"


# ===== STEP 2: Chunk the PDF =====
documents = chunk_text(text)

print(f"Total Chunks Created: {len(documents)}")


# ===== STEP 3: Generate Embeddings =====
embeddings = embed_documents(documents)

print(f"Total Embeddings Generated: {len(embeddings)}")


# ===== STEP 4: Create Unique IDs =====
ids = [str(uuid.uuid4()) for _ in documents]


# ===== STEP 5: Store in Chroma =====
collection.add(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=[
        {
            "source": pdf_path
        }
        for _ in documents
    ]
)


print("PDF stored successfully!")
print("Total Documents in Chroma:", collection.count())
