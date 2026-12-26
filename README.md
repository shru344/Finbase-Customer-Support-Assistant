# FinBase – AI-Powered FinTech Customer Support Assistant

## 1. Project Overview

FinBase is an AI-powered financial customer support assistant built using Retrieval-Augmented Generation (RAG).

It helps users find answers to financial questions using six provided financial PDF documents. The application retrieves relevant information from the documents and uses Google's Gemini model to generate context-based answers with source references.

The system is designed to reduce unsupported answers by instructing the language model to answer only from the retrieved document context.

## 2. Features

- PDF document loading and text extraction.
- Text preprocessing and cleaning.
- Text chunking with overlapping chunks.
- Semantic embeddings using Sentence Transformers.
- Persistent vector storage using ChromaDB.
- Hybrid retrieval using vector search and BM25.
- Reciprocal Rank Fusion (RRF) for combining retrieval results.
- Gemini-powered answer generation.
- Source document and page references.
- Abstention when the retrieved context does not support an answer.
- React-based chat interface.
- Evaluation using Precision@5, Recall@5, MRR, and abstention accuracy.

## 3. Technology Stack

### Backend
- Python
- FastAPI
- LangChain Google GenAI
- Google Gemini
- Sentence Transformers
- ChromaDB
- BM25
- Pydantic

### Frontend
- React
- Vite
- JavaScript
- CSS

### AI and RAG
- Retrieval-Augmented Generation
- Semantic Embeddings
- Vector Search
- BM25 Keyword Search
- Reciprocal Rank Fusion

## 4. Project Structure

```text
Finbase-customer-support-assistant/
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   │
│   │   ├── routes/
│   │   │   └── chat.py
│   │   │
│   │   ├── schemas/
│   │   │   └── chat_schema.py
│   │   │
│   │   ├── services/
│   │   │   ├── document_loader.py
│   │   │   ├── preprocessing.py
│   │   │   ├── chunking.py
│   │   │   ├── embeddings.py
│   │   │   ├── retriever.py
│   │   │   └── llm_service.py
│   │   │
│   │   └── evaluation/
│   │       ├── test_questions.json
│   │       └── evaluate.py
│   │
│   ├── data/
│   │   ├── sample_1.pdf
│   │   ├── sample_2.pdf
│   │   ├── sample_3.pdf
│   │   ├── sample_4.pdf
│   │   ├── sample_5.pdf
│   │   └── sample_6.pdf
│   │
│   ├── vector_store/
│   ├── requirements.txt
│   └── .env.example
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── services/
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── app.css
│   │
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
│
├── .gitignore
├── README.md
└── project_structure.txt
```

## 5. Installation and Setup

### Prerequisites

- Python 3.11
- Node.js and npm
- Google Gemini API key

### Step 1: Clone the repository

```bash
git clone <your-github-repository-url>
cd Finbase-customer-support-assistant
```

### Step 2: Set up the backend

```bash
cd backend
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Step 3: Configure environment variables

Create a `.env` file inside the backend directory.

Add:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Replace the placeholder with your own Gemini API key.

### Step 4: Start the backend

From the backend directory:

```bash
uvicorn app.main:app --reload
```

Backend URL:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### Step 5: Set up the frontend

Open another terminal:

```bash
cd frontend
npm install
```

Start the frontend:

```bash
npm run dev
```

Frontend URL:

```text
http://localhost:5173/
```

## 6. API Endpoint

### POST /api/chat

Accepts a financial support question and returns an AI-generated answer with source references.

Example request:

```json
{
  "question": "What is the minimum monthly SIP investment offered through FinBase Wealth?"
}
```

Example response structure:

```json
{
  "answer": "The minimum monthly SIP investment is ₹100.",
  "sources": [
    {
      "source": "sample_1.pdf",
      "page": 12
    }
  ],
  "grounded": true
}
```

The answer and source pages depend on the retrieved documents and generated response.

## 7. RAG Pipeline

The application follows this workflow:

1. Load six financial PDF documents.
2. Extract text from each PDF.
3. Preprocess and clean the extracted text.
4. Divide the text into overlapping chunks.
5. Generate semantic embeddings.
6. Store embeddings and document metadata in ChromaDB.
7. Retrieve relevant information using vector search and BM25.
8. Combine retrieval rankings using Reciprocal Rank Fusion.
9. Pass retrieved context to Gemini.
10. Generate an answer using the retrieved information.
11. Return the answer with source document and page references.

## 8. Evaluation

The RAG system was evaluated using 24 test questions:

- 23 answerable questions.
- 1 unanswerable question.

### Evaluation Results

| Metric | Result |
|---|---:|
| Precision@5 | 0.4696 |
| Recall@5 | 1.0000 |
| MRR | 0.8188 |
| Correct Abstentions | 1/1 |
| Abstention Accuracy | 1.0000 |

**Evaluation notes:**

- Precision@5 measures the proportion of retrieved results that match the expected relevant pages.
- Recall@5 uses question-level retrieval success: a question is counted as successful when at least one expected page is retrieved.
- MRR measures how highly the first relevant result is ranked.
- Abstention accuracy measures whether the system correctly abstained on the unanswerable test question.

These results are from the current evaluation dataset and are not a guarantee of accuracy for every possible user question.

### Run Evaluation

From the backend directory:

```bash
python -m app.evaluation.evaluate
```

## 9. Security

- API keys are stored in environment variables.
- The actual `.env` file is excluded from Git.
- Virtual environments and generated vector database files are excluded from Git.
- `.env.example` provides an environment variable template.

Never upload your actual API key to a public repository.

## 10. Future Improvements

- Conversation memory for follow-up questions.
- Improved retrieval precision.
- Retrieval reranking.
- Automated API and frontend tests.
- Docker-based deployment.
- More comprehensive answer-grounding evaluation.

## 11. Conclusion

FinBase demonstrates an end-to-end Retrieval-Augmented Generation application for financial customer support.

It combines document processing, semantic embeddings, hybrid retrieval, Gemini-based response generation, source references, and a React chat interface to provide document-grounded financial information.