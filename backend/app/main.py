from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes.chat import (
    router as chat_router,
    initialize_retriever
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the document index when the backend starts."""

    print("Starting FinBase backend...")

    initialize_retriever()

    print("FinBase backend is ready.")

    yield

    print("FinBase backend shutting down.")


app = FastAPI(
    title="FinBase Customer Support Assistant",
    description="AI-powered FinTech Customer Support using RAG",
    version="1.0.0",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


app.include_router(
    chat_router,
    prefix="/api",
    tags=["Chat"]
)


@app.get("/")
def home():
    return {
        "message": "FinBase Customer Support Assistant API is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }