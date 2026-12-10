from qdrant_client import QdrantClient
import atexit
from qdrant_client.models import Distance, VectorParams, PointStruct
from uuid import uuid5, NAMESPACE_URL
from ai_support_assistant.embedding_service import embed_document, embed_query
from ai_support_assistant.config import VECTOR_PATH

# COLLECTION_NAME = "company_knowledge"
# COLLECTION_NAME = "company_knowledge_v2"
COLLECTION_NAME = "company_knowledge_v3"
SIMILARITY_THRESHOLD = 0.25

VECTOR_SIZE = 768

client = QdrantClient(path=str(VECTOR_PATH))
atexit.register(client.close)


def init_vector_db() -> None:
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


def index_documents(documents: list[dict]) -> None:
    points = []

    for document in documents:

        vector = embed_document(document["title"], document["content"])

        point_id = str(
            uuid5(NAMESPACE_URL, f"{document['source']}:{document['chunk_index']}")
        )

        points.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "title": document["title"],
                    "content": document["content"],
                    "source": document["source"],
                    "chunk_index": document["chunk_index"],
                },
            )
        )

    client.upsert(collection_name=COLLECTION_NAME, points=points)


def search_documents(
    query: str, top_k: int = 3, score_threshold: float | None = SIMILARITY_THRESHOLD
) -> list[dict]:

    query_vector = embed_query(query)

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        score_threshold=score_threshold,
        with_payload=True,
    )

    return [
        {
            "title": point.payload["title"],
            "content": point.payload["content"],
            "source": point.payload["source"],
            "chunk_index": point.payload["chunk_index"],
            "score": point.score,
        }
        for point in response.points
    ]


if __name__ == "__main__":
    try:
        init_vector_db()

        while True:
            query = input("\nYour question: ")

            if query.lower() == "exit":
                break

            results = search_documents(query, score_threshold=None)

            for result in results:
                print("\nTitle:", result["title"])
                print("Source:", result["source"])
                print("Chunk:", result["chunk_index"])
                print("Score:", result["score"])
                print("Content:", result["content"])

    finally:
        client.close()
