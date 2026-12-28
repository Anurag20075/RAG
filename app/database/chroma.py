from app.core.config import CHROMA_DB_PATH, COLLECTION_NAME, lazy_resource


@lazy_resource
def get_collection():
    import chromadb

    client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
    return client.get_or_create_collection(name=COLLECTION_NAME)
