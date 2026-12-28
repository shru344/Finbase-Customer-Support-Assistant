import re

from fastapi import APIRouter, HTTPException

from app.schemas.chat_schema import ChatRequest, ChatResponse
from app.services.retriever import DocumentRetriever
from app.services.llm_service import generate_answer, ABSTENTION_MESSAGE


router = APIRouter()

retriever = DocumentRetriever()


def initialize_retriever():
    """Initialize the document index."""
    retriever.index_documents()


def normalize_question(question: str) -> str:
    """Normalize a question for comparison."""
    return re.sub(
        r"[^\w\s]",
        "",
        question.lower()
    ).strip()


def is_greeting(question: str) -> bool:
    """Identify simple greetings without triggering RAG retrieval."""

    normalized = normalize_question(question)

    greetings = {
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "how are you",
        "hello how are you",
        "hi how are you",
        "hey how are you",
        "good morning how are you",
        "good afternoon how are you",
        "good evening how are you",
    }

    return normalized in greetings


def is_ambiguous_question(question: str) -> bool:
    """Identify vague questions that need clarification."""

    normalized = normalize_question(question)

    ambiguous_questions = {
        "what is the limit",
        "what is my limit",
        "what is the maximum limit",
        "what is the maximum amount",
        "what is the minimum amount",
        "what is the charge",
        "what are the charges",
        "how much",
        "how much can i send",
        "what is the eligibility",
        "am i eligible",
        "what is the interest rate",
        "what is the maximum",
        "what is the minimum",
    }

    return normalized in ambiguous_questions


def is_abstention(answer: str) -> bool:
    """Identify when the LLM cannot answer using retrieved documents."""

    normalized_answer = " ".join(answer.lower().split())

    abstention_indicators = [
        "do not have information",
        "don't have information",
        "does not have information",
        "do not contain information",
        "does not contain information",
        "not available in the provided documents",
        "not provided in the documents",
        "no information available",
        "no information about",
        "cannot find information",
        "unable to provide",
    ]

    if normalized_answer == ABSTENTION_MESSAGE.lower():
        return True

    return any(
        indicator in normalized_answer
        for indicator in abstention_indicators
    )


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Answer financial support questions using RAG."""

    try:
        question = request.question.strip()

        if not question:
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty."
            )

        # Handle greetings without RAG retrieval
        if is_greeting(question):
            return ChatResponse(
                answer=(
                    "Hello! I am FinBase's financial customer "
                    "support assistant. How can I help you "
                    "with your FinBase account or services today?"
                ),
                sources=[],
                grounded=False
            )

        # Handle ambiguous questions
        if is_ambiguous_question(question):
            return ChatResponse(
                answer=(
                    "Could you please clarify what you mean? "
                    "Are you asking about UPI transaction limits, "
                    "bank transfer limits, loan amounts, "
                    "interest rates, or account charges?"
                ),
                sources=[],
                grounded=False
            )

        # Retrieve relevant financial documents
        retrieved_documents = retriever.retrieve(
            query=question,
            top_k=5
        )

        if not retrieved_documents:
            return ChatResponse(
                answer=ABSTENTION_MESSAGE,
                sources=[],
                grounded=False
            )

        # Generate answer using retrieved context
        answer = generate_answer(
            question,
            retrieved_documents
        )

        abstained = is_abstention(answer)

        if abstained:
            return ChatResponse(
                answer=answer,
                sources=[],
                grounded=False
            )

        # Prepare source references
        sources = []

        for document in retrieved_documents:

            metadata = document["metadata"]

            reference = {
                "source": metadata["source"],
                "page": metadata["page"],
                "section": metadata.get(
                    "section",
                    "General Information"
                )
            }

            if reference not in sources:
                sources.append(reference)

        return ChatResponse(
            answer=answer,
            sources=sources,
            grounded=True
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to process question: {str(error)}"
        )