# app/db/chroma.py

import chromadb

CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "neurostack_docs"

client = chromadb.PersistentClient(
    path=CHROMA_DB_PATH
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)