from pathlib import Path

KNOWLEDGE_BASE_PATH = Path(__file__).resolve().parent.parent / "knowledge_base"


def load_documents() -> list[dict]:
    documents = []

    for file_path in sorted(KNOWLEDGE_BASE_PATH.glob("*.txt")):
        content = file_path.read_text(encoding="utf-8")

        documents.append(
            {
                "title": file_path.stem.replace("_", " ").title(),
                "content": content,
                "source": file_path.name,
            }
        )

    return documents


def split_text(text: str, chunk_size: int = 250, chunk_overlap: int = 50) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("Invalid chunk size")

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Invalid chunk overlap")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - chunk_overlap

    return chunks


def split_text_by_paragraphs(text: str, chunk_size: int = 250) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("Invalid chunk size")

    paragraphs = [
        paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()
    ]

    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:

        candidate = f"{current_chunk}\n\n{paragraph}" if current_chunk else paragraph

        if len(candidate) <= chunk_size:
            current_chunk = candidate
        else:
            if current_chunk:
                chunks.append(current_chunk)

            current_chunk = paragraph

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def chunk_documents(documents: list[dict]) -> list[dict]:

    result = []

    for document in documents:
        chunks = split_text_by_paragraphs(document["content"])
        for index, chunk in enumerate(chunks):
            result.append(
                {
                    "title": document["title"],
                    "content": chunk,
                    "source": document["source"],
                    "chunk_index": index,
                }
            )

    return result


if __name__ == "__main__":
    documents = load_documents()
    chunks = chunk_documents(documents)

    print("Documents:", len(documents))
    print("Chunks:", len(chunks))

    for chunk in chunks:
        print("\nSource:", chunk["source"])
        print("Index:", chunk["chunk_index"])
        print("Length:", len(chunk["content"]))
        print("Content:", chunk["content"])
