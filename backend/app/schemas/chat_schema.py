from pydantic import BaseModel, Field
from typing import List, Optional


class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        description="User's financial support question"
    )

    conversation_id: Optional[str] = None


class SourceReference(BaseModel):
    source: str
    page: int
    section: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceReference]
    grounded: bool