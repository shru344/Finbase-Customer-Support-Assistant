import os
import time
from pathlib import Path
from typing import List

import numpy as np
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings


ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(ENV_PATH)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing.")


embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=GEMINI_API_KEY
)


BATCH_SIZE = 10
DELAY_SECONDS = 7


def _normalize_embeddings(embeddings):
    vectors = np.asarray(embeddings, dtype=np.float32)

    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True
    )

    norms[norms == 0] = 1

    return vectors / norms


def generate_embeddings(texts: List[str]):

    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    all_embeddings = []

    total_batches = (
        len(texts) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for batch_number, start in enumerate(
        range(0, len(texts), BATCH_SIZE),
        start=1
    ):

        batch = texts[start:start + BATCH_SIZE]

        print(
            f"Embedding batch {batch_number}/{total_batches}..."
        )

        batch_embeddings = embedding_model.embed_documents(
            batch
        )

        all_embeddings.extend(batch_embeddings)

        if batch_number < total_batches:
            time.sleep(DELAY_SECONDS)

    return _normalize_embeddings(all_embeddings)


def generate_query_embedding(query: str):

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    embedding = embedding_model.embed_query(query)

    return _normalize_embeddings([embedding])


if __name__ == "__main__":

    sample_texts = [
        "How can I check my savings account balance?",
        "What is the process for a UPI refund?"
    ]

    vectors = generate_embeddings(sample_texts)

    print("Number of embeddings:", len(vectors))
    print("Embedding dimensions:", vectors.shape[1])

    query_vector = generate_query_embedding(
        "How can I check my account balance?"
    )

    print(
        "Query embedding dimensions:",
        query_vector.shape[1]
    )