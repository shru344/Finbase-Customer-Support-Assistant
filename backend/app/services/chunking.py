from typing import List, Dict


CHUNK_SIZE = 700
CHUNK_OVERLAP = 100


def create_chunks(documents: List[Dict]) -> List[Dict]:
    """
    Split extracted documents into overlapping chunks.

    Preserve source filename and page metadata.
    """

    chunks = []

    for document in documents:
        text = document["text"]
        metadata = document["metadata"]

        start = 0

        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "metadata": metadata.copy()
                })

            if end >= len(text):
                break

            start = end - CHUNK_OVERLAP

    return chunks


if __name__ == "__main__":
    from app.services.document_loader import load_documents
    from app.services.preprocessing import preprocess_text

    documents = load_documents()

    for document in documents:
        document["text"] = preprocess_text(document["text"])

    chunks = create_chunks(documents)

    print(f"Total documents: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")

    for index, chunk in enumerate(chunks[:3], start=1):
        print(f"\nChunk {index}")
        print(f"Source: {chunk['metadata']['source']}")
        print(f"Page: {chunk['metadata']['page']}")
        print(chunk["text"])
