from pypdf import PdfReader
from embedding_service import embed_documents as generate_document_embeddings   
from chroma import collection

def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])

        start += chunk_size - overlap

    return chunks


# Read PDF
reader = PdfReader("java_theory_guide.pdf")

text = ""

for page in reader.pages:
    extracted = page.extract_text()

    if extracted:
        text += extracted + "\n"


# Create chunks
chunks = chunk_text(text)

print(f"Total Chunks: {len(chunks)}")

# Generate embeddings
embeddings = generate_document_embeddings(chunks)

print("Chunks:", len(chunks))
print("Embeddings:", len(embeddings))

# Create IDs
ids = [f"pdf_chunk_{i}" for i in range(len(chunks))]

# Store in Chroma
collection.add(
    ids=ids,
    documents=chunks,
    embeddings=embeddings,
    metadatas=[
        {"source": "java_theory_guide.pdf"}
        for _ in chunks
    ]
)

print("PDF stored successfully!")
print("Total documents in Chroma:", collection.count())

# Print first 3 chunks
for i, chunk in enumerate(chunks[:3]):
    print(f"\nChunk {i+1}:")
    print(chunk)
    print("-" * 50)