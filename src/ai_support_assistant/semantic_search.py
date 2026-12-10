from ai_support_assistant.embedding_service import (
    embed_document,
    embed_query,
    cosine_similarity,
)

DOCUMENTS = [
    {
        "title": "Return Policy",
        "content": "Customers can return products within 30 days and receive a full refund.",
    },
    {
        "title": "Shipping Policy",
        "content": "Orders are delivered within 3 to 5 business days.",
    },
    {
        "title": "Payment Policy",
        "content": "We accept credit cards and debit cards. Contact support if you were charged twice.",
    },
    {
        "title": "Warranty Policy",
        "content": "All electronic products have a one-year warranty.",
    },
    {
        "title": "Working Hours",
        "content": "Customer support is available Monday to Friday from 9 AM to 6 PM.",
    },
]


def index_documents(documents: list[dict]) -> list[dict]:
    indexed_documents = []

    for document in documents:
        vector = embed_document(document["title"], document["content"])

        indexed_documents.append({**document, "embedding": vector})

    return indexed_documents


def semantic_search(
    query: str, indexed_documents: list[dict], top_k: int = 3
) -> list[dict]:

    query_vector = embed_query(query)

    results = []

    for document in indexed_documents:
        score = cosine_similarity(query_vector, document["embedding"])

        results.append(
            {"title": document["title"], "content": document["content"], "score": score}
        )

    results.sort(key=lambda item: item["score"], reverse=True)

    return results[:top_k]


if __name__ == "__main__":
    indexed_documents = index_documents(DOCUMENTS)

    print("Documents indexed:", len(indexed_documents))

    while True:
        query = input("\nYour question: ")

        if query.lower() == "exit":
            break

        results = semantic_search(query, indexed_documents, top_k=3)

        for result in results:
            print(f"\nTitle: {result['title']}")
            print(f"Score: {result['score']:.4f}")
            print(f"Content: {result['content']}")
