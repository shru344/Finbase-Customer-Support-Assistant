# FinBase – AI-Powered FinTech Customer Support Assistant

## 1. Project Overview

FinBase is an AI-powered financial customer support assistant built using Retrieval-Augmented Generation (RAG).

It helps users find answers to financial questions using six provided financial PDF documents. The application retrieves relevant information from the documents and uses Google's Gemini model to generate context-based answers with source references.

The system is designed to reduce unsupported answers by instructing the language model to answer using retrieved document context and abstain when the required information is unavailable.

## 2. Features

- PDF document loading and text extraction.
- Text preprocessing and cleaning.
- Section-aware document processing.
- Text chunking with overlapping chunks.
- Semantic embeddings using Sentence Transformers.
- Persistent vector storage using ChromaDB.
- Hybrid retrieval using semantic vector search and BM25.
- Query expansion for improved retrieval.
- Reciprocal Rank Fusion (RRF) for combining retrieval results.
- Gemini-powered answer generation.
- Source document, page and section references.
- Abstention when retrieved context does not support an answer.
- React-based chat interface.
- FastAPI backend.
- Input validation using Pydantic.
- RAG evaluation using Precision@5, Recall@5, MRR and abstention accuracy.

## 3. Technology Stack

### Backend
- Python 3.11
- FastAPI
- Uvicorn
- Pydantic
- LangChain Google GenAI
- Google Gemini

### Frontend
- React
- Vite
- JavaScript
- CSS
- React Markdown

### AI and RAG
- Retrieval-Augmented Generation
- Sentence Transformers
- all-MiniLM-L6-v2
- ChromaDB
- BM25 keyword retrieval
- Semantic vector search
- Reciprocal Rank Fusion
- Query Expansion

## 4. Dataset Description

The application uses six financial PDF documents provided as part of the assignment.

The documents cover financial services and customer support topics, including:

- Fixed Deposits
- UPI and payment transactions
- Credit cards
- Savings accounts
- Personal loans
- KYC and account security

The PDF documents are stored in:

`backend/data/`

## 5. Project Structure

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

## 6. RAG Architecture

The application follows this architecture:

```text
              Financial PDF Documents
                         |
                         v
                 PDF Text Extraction
                         |
                         v
                 Text Preprocessing
                         |
                         v
              Section-Aware Processing
                         |
                         v
                    Text Chunking
                  (700 / 100 overlap)
                         |
                         v
                Sentence Transformers
                 (all-MiniLM-L6-v2)
                         |
                         v
                     ChromaDB
                         |
                         |
Customer Question       |
        |                |
        v                |
   Query Expansion       |
        |                |
        +-------+--------+
                |
         +------+------+
         |             |
         v             v
    Vector Search   BM25 Search
         |             |
         +------+------+
                |
                v
      Reciprocal Rank Fusion
                |
                v
         Retrieved Context
                |
                v
             Gemini LLM
                |
                v
      Grounded Answer or Abstention
                |
                v
              FastAPI
                |
                v
          React Frontend
                |
                v
      Answer and Source References
```

## 7. Document Preprocessing and Chunking

### Preprocessing

The extracted PDF text is cleaned before indexing.

The preprocessing stage includes:

- Removing the table of contents.
- Normalizing whitespace.
- Removing unnecessary line breaks.
- Cleaning extracted text formatting.

### Section-Aware Processing

The document loader identifies section headings and associates document segments with their corresponding section metadata.

Each document segment contains:

- Source PDF filename.
- Page number.
- Section name.
- Extracted text.

This helps provide more meaningful source references.

### Chunking Strategy

The documents are divided into overlapping text chunks.

| Parameter | Value |
|---|---:|
| Chunk size | 700 characters |
| Chunk overlap | 100 characters |

Overlapping chunks help preserve contextual information between adjacent text sections.

## 8. Embedding Model and Vector Database

### Embedding Model

The application uses:

`sentence-transformers/all-MiniLM-L6-v2`

This model converts document chunks and customer queries into numerical vector representations for semantic similarity search.

### Vector Database

ChromaDB is used for persistent vector storage.

It stores:

- Document embeddings.
- Chunk text.
- Source PDF metadata.
- Page references.
- Section metadata.

The current section-aware collection contains 937 indexed chunks.

## 9. Retrieval Strategy

FinBase uses hybrid retrieval to improve document retrieval.

### Semantic Retrieval

Vector similarity search retrieves document chunks based on the semantic meaning of the customer question.

### BM25 Retrieval

BM25 performs keyword-based retrieval to identify relevant document chunks based on matching terms.

### Query Expansion

Query expansion adds related terms to selected customer queries to improve retrieval when the user's wording differs from the original document terminology.

### Reciprocal Rank Fusion

Reciprocal Rank Fusion combines the rankings from semantic retrieval and BM25 retrieval.

The combined ranking helps retrieve relevant information using both semantic similarity and keyword matching.

## 10. LLM and Prompt Strategy

Google Gemini is used for answer generation through LangChain Google GenAI.

The prompt instructs the model to:

- Answer using retrieved document context.
- Understand the meaning of the customer's question.
- Avoid inventing financial information.
- Avoid unsupported procedures or policies.
- Provide relevant information when supported by retrieved context.
- Abstain when the documents do not contain relevant information.

The application also returns source document names, page numbers and section references.

## 11. API Documentation

### POST /api/chat

Accepts a financial support question and returns an answer with source references.

### Example Request

```json
{
  "question": "What is the minimum monthly SIP investment offered through FinBase Wealth?"
}
```

### Example Response

```json
{
  "answer": "The minimum monthly SIP investment is ₹100.",
  "sources": [
    {
      "source": "sample_1.pdf",
      "page": 12,
      "section": "Section 4: Systematic Investment Plans"
    }
  ],
  "grounded": true
}
```

The example illustrates the response structure. Actual answers and source pages depend on retrieval and generation.

### Response Fields

| Field | Description |
|---|---|
| answer | Generated answer or abstention message |
| sources | Source document, page and section references |
| grounded | Indicates whether the application abstained |

**Note:** The `grounded` field currently indicates whether the assistant abstained. It does not independently verify that every generated claim is factually supported.

### API Documentation Interface

After starting the backend, open:

`http://127.0.0.1:8000/docs`

## 12. Installation and Setup

### Prerequisites

- Python 3.11
- Node.js and npm
- Google Gemini API key
- Git

### Step 1: Clone the Repository

```bash
git clone <your-github-repository-url>
cd Finbase-customer-support-assistant
```

### Step 2: Set Up the Backend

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

### Step 3: Configure Environment Variables

Create a `.env` file inside the backend directory.

Add:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Replace the placeholder with your own Gemini API key.

Never upload the actual API key to GitHub.

### Step 4: Start the Backend

From the backend directory:

```bash
uvicorn app.main:app --reload
```

Backend URL:

`http://127.0.0.1:8000`

### Step 5: Set Up the Frontend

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

`http://localhost:5173/`

The backend and frontend must both be running to use the application.

## 13. Evaluation Methodology

The RAG system was evaluated using 24 test questions:

- 23 answerable questions.
- 1 unanswerable question.

The evaluation checks retrieval ranking and the system's ability to abstain when information is unavailable.

### Latest Evaluation Results

| Metric | Result |
|---|---:|
| Precision@5 | 0.4522 |
| Recall@5 | 1.0000 |
| MRR | 0.9203 |
| Correct Abstentions | 1/1 |
| Abstention Accuracy | 1.0000 |

### Metric Explanation

- **Precision@5:** Measures the proportion of the top five retrieved results that match expected relevant pages.
- **Recall@5:** Question-level retrieval success. A question is successful if at least one expected relevant page appears in the top five.
- **MRR:** Measures the ranking position of the first relevant retrieved result.
- **Abstention Accuracy:** Measures whether the system correctly abstained on the unanswerable test question.

The abstention evaluation uses phrase-based detection of refusal responses rather than independent semantic verification.

These results represent the current evaluation dataset and do not guarantee accuracy for every possible customer question.

### Additional API Validation

The following tests were manually performed:

1. Personal loan eligibility question.
2. Minimum credit score question.
3. Unsupported branch-address question.
4. Empty question validation.
5. Missing question field validation.

The backend correctly returned validation errors for empty and missing questions and abstained on the unsupported branch-address question.

### Run Evaluation

From the backend directory:

```bash
python -m app.evaluation.evaluate
```

## 14. Security

- API keys are stored in environment variables.
- The actual `.env` file is excluded from Git.
- Virtual environments and generated files are excluded from Git.
- `.env.example` provides an environment variable template.

Never upload private credentials or API keys to a public repository.

## 15. Limitations

- Answers are limited to information available in the six provided PDF documents.
- The assistant cannot provide branch addresses or other information absent from the dataset.
- The `grounded` field does not independently verify factual correctness.
- Evaluation uses a relatively small dataset of 24 questions.
- Gemini API availability and usage depend on provider quotas and service availability.
- Conversation memory is not currently implemented in the backend.

## 16. Future Improvements

- Conversation memory for follow-up questions.
- Improved retrieval precision.
- Retrieval reranking.
- Automated API and frontend tests.
- More comprehensive answer-grounding evaluation.
- Docker-based deployment.
- Public application deployment.

## 17. Conclusion

FinBase demonstrates an end-to-end Retrieval-Augmented Generation application for financial customer support.

It combines document processing, semantic embeddings, hybrid retrieval, Gemini-based response generation, source references, and a React chat interface to provide document-grounded financial information.