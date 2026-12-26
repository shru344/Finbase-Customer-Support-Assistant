
from fastapi import APIRouter, HTTPException

from app.schemas.chat_schema import ChatRequest, ChatResponse
from app.services.retriever import DocumentRetriever
from app.services.llm_service import generate_answer, ABSTENTION_MESSAGE


router = APIRouter()

retriever = DocumentRetriever()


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

        answer = generate_answer(
            question,
            retrieved_documents
        )

        # Check whether the LLM explicitly abstained.
        grounded = (
            bool(answer.strip())
            and answer.strip() != ABSTENTION_MESSAGE
        )

        sources = []

        for document in retrieved_documents:
            metadata = document["metadata"]

            reference = {
                "source": metadata["source"],
                "page": metadata["page"]
            }

            if reference not in sources:
                sources.append(reference)

        return ChatResponse(
            answer=answer,
            sources=sources,
            grounded=grounded
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to process question: {str(error)}"
        )
