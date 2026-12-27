import json
from pathlib import Path

from app.services.retriever import DocumentRetriever
from app.services.llm_service import generate_answer


TOP_K = 5

DATASET_PATH = Path(__file__).parent / "test_questions.json"

ABSTENTION_INDICATORS = [
    "do not contain information",
    "does not contain information",
    "not contain information",
    "do not have information",
    "does not have information",
    "don't have information",
    "do not provide information",
    "does not provide information",
    "no information about",
    "no information available",
    "information is not available",
    "cannot find information",
    "unable to provide",
    "not provided in the documents",
    "not available in the provided documents",
]


def is_abstention(answer: str) -> bool:
    """Check whether the generated answer clearly abstains."""

    if not answer:
        return True

    normalized_answer = " ".join(answer.lower().split())

    return any(
        phrase in normalized_answer
        for phrase in ABSTENTION_INDICATORS
    )


with open(DATASET_PATH, "r", encoding="utf-8-sig") as file:
    test_questions = json.load(file)


def evaluate_retrieval():
    retriever = DocumentRetriever()

    total_precision = 0
    total_recall = 0
    total_mrr = 0

    evaluated = 0
    unanswerable = 0
    correct_abstentions = 0

    print("\n========== PAGE-LEVEL RAG EVALUATION ==========\n")

    for item in test_questions:

        question = item["question"]
        expected_sources = set(item["expected_sources"])

        expected_pages = item.get("expected_pages")

        if expected_pages is not None:
            expected_pages = set(expected_pages)
        elif item.get("expected_page") is not None:
            expected_pages = {item["expected_page"]}

        results = retriever.retrieve(
            question,
            top_k=TOP_K
        )

        # Evaluate unanswerable questions.
        if not expected_sources:

            unanswerable += 1

            answer = generate_answer(
                question,
                results
            )

            abstained = is_abstention(answer)

            if abstained:
                correct_abstentions += 1

            print(f"\nQuestion {item['id']}: {question}")
            print("Question type: Unanswerable")
            print("Retrieved documents:", len(results))
            print("Generated answer:", answer)

            print(
                "Abstention result:",
                "PASS" if abstained else "FAIL"
            )

            print("-" * 60)

            continue

        # Evaluate answerable questions.
        relevant = []

        for result in results:

            metadata = result["metadata"]

            is_relevant = (
                metadata.get("source") in expected_sources
                and (
                    expected_pages is None
                    or metadata.get("page") in expected_pages
                )
            )

            relevant.append(is_relevant)

        precision = (
            sum(relevant) / len(relevant)
            if relevant else 0
        )

        # Question-level retrieval success.
        recall = 1.0 if any(relevant) else 0.0

        reciprocal_rank = 0

        for rank, is_relevant in enumerate(relevant, start=1):
            if is_relevant:
                reciprocal_rank = 1 / rank
                break

        total_precision += precision
        total_recall += recall
        total_mrr += reciprocal_rank

        evaluated += 1

        print(f"\nQuestion {item['id']}: {question}")
        print(f"Expected PDF: {sorted(expected_sources)}")

        print(
            "Expected pages:",
            sorted(expected_pages) if expected_pages else "Any page"
        )

        print("\nRetrieved pages:")

        for result, is_relevant in zip(results, relevant):

            metadata = result["metadata"]

            status = (
                "RELEVANT"
                if is_relevant
                else "NOT RELEVANT"
            )

            print(
                f"  {metadata['source']} - "
                f"Page {metadata['page']} - {status}"
            )

        print(f"\nPrecision@{TOP_K}: {precision:.2f}")
        print(f"Recall@{TOP_K}: {recall:.2f}")
        print(f"Reciprocal Rank: {reciprocal_rank:.2f}")

        print("-" * 60)

    # Final results.
    print("\n========== FINAL RAG EVALUATION ==========")

    print(f"Total questions: {len(test_questions)}")
    print(f"Answerable questions evaluated: {evaluated}")
    print(f"Unanswerable questions: {unanswerable}")

    if evaluated:

        print(
            f"Precision@{TOP_K}: "
            f"{total_precision / evaluated:.4f}"
        )

        print(
            f"Recall@{TOP_K}: "
            f"{total_recall / evaluated:.4f}"
        )

        print(
            f"MRR: "
            f"{total_mrr / evaluated:.4f}"
        )

    if unanswerable:

        abstention_accuracy = (
            correct_abstentions / unanswerable
        )

        print(
            f"Correct abstentions: "
            f"{correct_abstentions}/{unanswerable}"
        )

        print(
            f"Abstention accuracy: "
            f"{abstention_accuracy:.4f}"
        )

    print("\nEvaluation completed.")


if __name__ == "__main__":
    evaluate_retrieval()