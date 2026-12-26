from typing import List

from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"

# Load the embedding model once
embedding_model = SentenceTransformer(MODEL_NAME)


def generate_embeddings(texts: List[str]):
    """
    Convert text chunks into numerical embeddings.
    """

    if not texts:
        return []

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


if __name__ == "__main__":
    sample_texts = [
        "How can I check my savings account balance?",
        "What is the process for a UPI refund?"
    ]

    vectors = generate_embeddings(sample_texts)

    print("Number of embeddings:", len(vectors))
    print("Embedding dimensions:", vectors.shape[1])
