from ai_support_assistant.document_loader import load_documents, chunk_documents

from ai_support_assistant.vector_database import (
    init_vector_db,
    index_documents,
    client,
    COLLECTION_NAME,
)


def ingest_knowledge_base() -> None:

    init_vector_db()

    documents = load_documents()

    print("Documents loaded:", len(documents))

    chunks = chunk_documents(documents)

    print("Chunks created:", len(chunks))

    index_documents(chunks)

    print("Points stored:", client.count(COLLECTION_NAME).count)


if __name__ == "__main__":
    try:
        ingest_knowledge_base()
    finally:
        client.close()
