from openai import OpenAI
import math
from ai_support_assistant.config import EMBEDDING_MODEL, OPENAI_BASE_URL, OPENAI_API_KEY


client = OpenAI(
    base_url=OPENAI_BASE_URL, api_key=OPENAI_API_KEY, timeout=120.0, max_retries=0
)


def cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:

    if len(vector_a) != len(vector_b):
        raise ValueError("Vector dimensions must match")

    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))

    magnitude_a = math.sqrt(sum(a**2 for a in vector_a))

    magnitude_b = math.sqrt(sum(b**2 for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Cannot compare zero vectors")

    return dot_product / (magnitude_a * magnitude_b)


def embed_query(query: str) -> list[float]:
    return create_embedding(f"task: search result | query: {query}")


def embed_document(title: str, text: str) -> list[float]:
    return create_embedding(f"title: {title} | text: {text}")


def create_embedding(text: str) -> list[float]:
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=text)

    return response.data[0].embedding


if __name__ == "__main__":
    text = "I want a refund"

    vector1 = create_embedding(text)
    vector2 = create_embedding(text)
    vector3 = create_embedding(text)

    print("Dimensions:", len(vector1))

    print("Vector 1:", vector1[:5])
    print("Vector 2:", vector2[:5])
    print("Vector 3:", vector3[:5])

    print("Equal 1 and 2:", vector1 == vector2)
    print("Equal 2 and 3:", vector2 == vector3)

    max_difference = max(abs(a - b) for a, b in zip(vector1, vector2))

    print("Max difference:", max_difference)
