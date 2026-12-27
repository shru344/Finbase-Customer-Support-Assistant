from fastapi import APIRouter, HTTPException

from app.schemas.chat_schema import ChatRequest, ChatResponse
from app.services.retriever import DocumentRetriever
from app.services.llm_service import generate_answer, ABSTENTION_MESSAGE


router = APIRouter()

retriever = DocumentRetriever()


def is_abstention(answer: str) -> bool:
    """
    Identify when the LLM cannot answer using the retrieved documents.
    """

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
    """
    Answer financial support questions using RAG.
    """

    try:
        question = request.question.strip()

        if not question:
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty."
            )

        # Retrieve relevant documents.
        retrieved_documents = retriever.retrieve(
            query=question,
            top_k=5
        )

        # No documents retrieved.
        if not retrieved_documents:
            return ChatResponse(
                answer=ABSTENTION_MESSAGE,
                sources=[],
                grounded=False
            )

        # Generate answer using retrieved documents.
        answer = generate_answer(
            question,
            retrieved_documents
        )

        # Check whether the LLM abstained.
        abstained = is_abstention(answer)

        # Do not return irrelevant sources when the LLM abstains.
        if abstained:
            return ChatResponse(
                answer=answer,
                sources=[],
                grounded=False
            )

        # Collect unique source references.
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