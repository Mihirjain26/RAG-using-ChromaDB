# Traditional RAG Using LangChain, ChromaDB & Gemini

A beginner-friendly implementation of a traditional Retrieval-Augmented Generation (RAG) pipeline using LangChain, ChromaDB, and Google's Gemini API.

The objective of this project is to understand how LLMs can retrieve relevant information from external documents and generate context-aware answers.

## Project Overview

This project implements a traditional RAG architecture that allows users to ask questions about their own documents.

Instead of relying entirely on the LLM's pretrained knowledge, the application retrieves relevant document chunks from a locally stored vector database and provides them as context to the LLM.

## Architecture

```text
             DOCUMENT INGESTION
                     |
                     v
              PDF / TXT Files
                     |
                     v
              Document Loader
                     |
                     v
                Text Chunking
                     |
                     v
              Gemini Embeddings
                     |
                     v
                ChromaDB
             (Local Storage)


             RETRIEVAL PIPELINE
                     |
                     v
                User Query
                     |
                     v
              Query Embedding
                     |
                     v
             Similarity Search
                     |
                     v
            Relevant Document Chunks
                     |
                     v
               Context + Query
                     |
                     v
                Gemini LLM
                     |
                     v
                Final Answer
```

## Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.12+ | Programming language |
| LangChain | RAG orchestration |
| ChromaDB | Local vector database |
| Google Gemini API | LLM and embeddings |
| RecursiveCharacterTextSplitter | Document chunking |
| PyPDF | PDF processing |
| uv | Python dependency management |

## Project Structure

```text
rag-using-chromadb/
│
├── src/
│   └── rag_using_chromadb/
│       ├── __init__.py
│       ├── ingestion.py
│       ├── embeddings.py
│       ├── vectorstore.py
│       ├── retriever.py
│       └── rag_chain.py
│
├── data/
│   └── raw/
│
├── chroma_db/
│
├── .env.example
├── .gitignore
├── .python-version
├── README.md
├── requirements.txt
├── pyproject.toml
└── uv.lock
```

## Features

Planned implementation:

- [ ] PDF document ingestion
- [ ] TXT document ingestion
- [ ] Document chunking
- [ ] Gemini embedding generation
- [ ] Local ChromaDB vector storage
- [ ] Semantic similarity search
- [ ] Document retrieval
- [ ] Context-aware Gemini responses
- [ ] Source attribution
- [ ] Retrieval evaluation

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL

cd RAG-Using-ChromaDB
```

### 2. Install uv

Follow the official installation instructions:

https://docs.astral.sh/uv/

### 3. Install project dependencies

```bash
uv sync
```

### 4. Configure Gemini API Key

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Get your API key from Google AI Studio:

https://aistudio.google.com/apikey

### 5. Run the application

```bash
uv run main.py
```

## How Traditional RAG Works

Traditional RAG consists of two major stages.

### 1. Indexing

Documents are loaded, split into smaller chunks, converted into vector embeddings, and stored in ChromaDB.

### 2. Retrieval and Generation

When a user submits a query, the system retrieves relevant chunks from ChromaDB and passes them to Gemini as context.

Gemini generates an answer using the retrieved information.

## Future Improvements

- Maximum Marginal Relevance (MMR) retrieval
- Metadata filtering
- Hybrid search
- Cross-encoder reranking
- RAG evaluation using RAGAS
- Query rewriting
- Contextual compression
- Agentic RAG

## Learning Objectives

Through this project, I aim to understand:

- Document processing and chunking strategies.
- Semantic embeddings and vector representations.
- Vector database operations.
- Similarity search and retrieval mechanisms.
- LangChain Expression Language (LCEL).
- Context-grounded LLM generation.
- RAG evaluation and optimization.

## Author

**Mihir Jain**

GitHub: https://github.com/Mihirjain26

---

*This project is being developed as part of my hands-on learning journey in Generative AI and LLM Engineering.*
