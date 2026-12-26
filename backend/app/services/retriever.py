
import re
from pathlib import Path
from typing import List, Dict

import chromadb
from rank_bm25 import BM25Okapi

from app.services.document_loader import load_documents
from app.services.preprocessing import preprocess_text
from app.services.chunking import create_chunks
from app.services.embeddings import generate_embeddings


VECTOR_STORE_DIR = Path(__file__).resolve().parents[2] / "vector_store"
COLLECTION_NAME = "finbase_documents"


class DocumentRetriever:

    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=str(VECTOR_STORE_DIR)
        )

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME
        )

        self.bm25 = None
        self.documents_by_id = {}
        self.stored_ids = []

        self._load_bm25_index()

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    def _expand_query(self, query: str) -> str:
        """Expand customer questions with financial terminology."""

        expansions = {
            "upi": "UPI payment transfer outbound transaction",
            "transfer": "outbound payment money transfer",
            "transactions": "transaction frequency count number",
            "transaction": "transaction frequency count number",
            "daily": "per day calendar day rolling 24 hour",
            "pin reset": "UPI PIN registration cooling period",

            "interest rate": "annual interest rate percentage APR",
            "minimum balance": "minimum average balance MAB",
            "personal loan": "personal loan eligibility borrower applicant",
            "credit score": "credit bureau score CIBIL Experian",

            "minimum age": "minimum age years completed date of application",
            "age": "minimum age maximum age years eligibility",
            "eligible": "eligibility qualification requirements criteria",
            "salary": "monthly net income in-hand salary",
            "income": "monthly income salary earnings",
            "employment": "current employer work experience salaried",
            "nationality": "Indian citizen residency territorial boundaries",
            "prepayment": "part prepayment principal repayment EMI",
            "dormant": "inactive account activation 12 months 24 months",
        }

        expanded_query = query.lower()

        for term, meaning in expansions.items():
            if term in expanded_query:
                expanded_query += " " + meaning

        return expanded_query

    def _load_bm25_index(self):
        """Load indexed documents and build the BM25 keyword index."""

        data = self.collection.get(
            include=["documents", "metadatas"]
        )

        stored_ids = data["ids"]
        stored_texts = data["documents"]
        stored_metadatas = data["metadatas"]

        self.documents_by_id = {}
        self.stored_ids = stored_ids

        corpus = []

        for doc_id, text, metadata in zip(
            stored_ids,
            stored_texts,
            stored_metadatas
        ):

            self.documents_by_id[doc_id] = {
                "text": text,
                "metadata": metadata
            }

            corpus.append(self._tokenize(text))

        if corpus:
            self.bm25 = BM25Okapi(corpus)
        else:
            self.bm25 = None

    def index_documents(self):
        """Process and store PDF document chunks."""

        if self.collection.count() > 0:
            print("Documents are already indexed.")
            self._load_bm25_index()
            return

        documents = load_documents()

        for document in documents:
            document["text"] = preprocess_text(
                document["text"]
            )

        chunks = create_chunks(documents)

        texts = [chunk["text"] for chunk in chunks]

        embeddings = generate_embeddings(texts)

        ids = [
            f"chunk_{i}" for i in range(len(chunks))
        ]

        metadatas = [
            chunk["metadata"] for chunk in chunks
        ]

        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        self._load_bm25_index()

        print(f"Indexed {len(chunks)} chunks successfully.")

    def retrieve(
        self,
        query: str,
        top_k: int = 5
    ) -> List[Dict]:
        """Combine semantic and BM25 retrieval using RRF."""

        total_documents = self.collection.count()

        if total_documents == 0 or self.bm25 is None:
            return []

        candidate_k = min(
            max(top_k * 10, 50),
            total_documents
        )

        # 1. Expand query
        expanded_query = self._expand_query(query)

        # 2. Semantic vector search
        query_embedding = generate_embeddings([query])

        vector_results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=candidate_k
        )

        vector_ids = vector_results["ids"][0]
        vector_distances = vector_results["distances"][0]

        # 3. BM25 keyword search
        tokenized_query = self._tokenize(expanded_query)

        bm25_scores = self.bm25.get_scores(
            tokenized_query
        )

        bm25_ranked_indices = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True
        )[:candidate_k]

        bm25_ids = [
            self.stored_ids[i]
            for i in bm25_ranked_indices
        ]

        # 4. Reciprocal Rank Fusion
        rank_constant = 60
        BM25_WEIGHT = 2

        rrf_scores = {}

        for rank, doc_id in enumerate(
            vector_ids,
            start=1
        ):
            rrf_scores[doc_id] = (
                rrf_scores.get(doc_id, 0)
                + 1 / (rank_constant + rank)
            )

        for rank, doc_id in enumerate(
            bm25_ids,
            start=1
        ):
            rrf_scores[doc_id] = (
                rrf_scores.get(doc_id, 0)
                + BM25_WEIGHT / (rank_constant + rank)
            )

        # 5. Sort combined results
        ranked_ids = sorted(
            rrf_scores,
            key=rrf_scores.get,
            reverse=True
        )

        distance_by_id = dict(
            zip(vector_ids, vector_distances)
        )

        # 6. Return unique PDF pages
        results = []
        seen_pages = set()

        id_to_index = {
            doc_id: index
            for index, doc_id in enumerate(self.stored_ids)
        }

        for doc_id in ranked_ids:

            document = self.documents_by_id[doc_id]
            metadata = document["metadata"]

            page_key = (
                metadata["source"],
                metadata["page"]
            )

            if page_key in seen_pages:
                continue

            seen_pages.add(page_key)

            results.append({
                "text": document["text"],
                "metadata": metadata,
                "distance": distance_by_id.get(doc_id),
                "rrf_score": rrf_scores[doc_id],
                "bm25_score": float(
                    bm25_scores[id_to_index[doc_id]]
                )
            })

            if len(results) >= top_k:
                break

        return results


if __name__ == "__main__":

    retriever = DocumentRetriever()

    retriever.index_documents()

    test_queries = [
        "What is the minimum age required to apply for a FinBase personal loan?",
        "What is the minimum monthly salary required for a salaried personal loan applicant?",
        "What minimum credit score is required for a personal loan?",
        "How much can a customer transfer through UPI in a day?"
    ]

    for query in test_queries:

        print("\n" + "=" * 70)
        print("QUESTION:", query)

        results = retriever.retrieve(query, top_k=5)

        for result in results:
            print(
                "\nSource:",
                result["metadata"]["source"],
                "| Page:",
                result["metadata"]["page"]
            )
            print(
                "RRF:",
                round(result["rrf_score"], 5),
                "| BM25:",
                round(result["bm25_score"], 4)
            )
            print("Text:", result["text"][:400])
