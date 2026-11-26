# Traditional RAG Using LangChain, ChromaDB & Gemini

A hands-on implementation of a traditional Retrieval-Augmented Generation (RAG) pipeline using **LangChain, ChromaDB, and Google's Gemini API**.

This project demonstrates how to build a modular RAG application that ingests PDF and TXT documents, converts them into vector embeddings, retrieves relevant information using semantic similarity search, and generates context-grounded answers using an LLM.

The primary objective is to understand the complete RAG workflow, from document ingestion and vector storage to retrieval and LLM-based answer generation.

---

## Project Overview

Large Language Models (LLMs) have limitations when answering questions about private, domain-specific, or external knowledge.

Retrieval-Augmented Generation addresses this by connecting an LLM to an external knowledge source.

This project implements a traditional RAG pipeline where:

1. Documents are loaded from local storage.
2. Documents are split into smaller chunks.
3. Chunks are converted into vector embeddings using Gemini.
4. Embeddings are stored in a persistent local ChromaDB collection.
5. User queries retrieve relevant document chunks.
6. Retrieved context is passed to Gemini.
7. The LLM generates an answer grounded in the retrieved information.

The application also returns source metadata to provide document-level attribution.

---

## Architecture

### 1. Document Ingestion Pipeline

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
```

### 2. Retrieval and Generation Pipeline

```text
                 USER QUERY
                     |
                     v
              Query Embedding
                     |
                     v
             ChromaDB Retrieval
                     |
                     v
            Relevant Document Chunks
                     |
                     v
             Context Construction
                     |
                     v
               Prompt Template
                     |
                     v
                 Gemini LLM
                     |
                     v
                Final Answer
                     |
                     v
              Source Attribution
```

---

## Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.12+ | Core programming language |
| LangChain | RAG orchestration and LCEL |
| ChromaDB | Persistent local vector database |
| Google Gemini API | LLM generation and embeddings |
| RecursiveCharacterTextSplitter | Document chunking |
| PyPDF | PDF document processing |
| uv | Dependency and environment management |

---

## Project Structure

```text
RAG using ChromaDB/
│
├── Data/
│   └── raw/
│       ├── Machine Learning Notes.pdf
│       └── transformer_architecture_notes.txt
│
├── chroma_db/
│
├── src/
│   └── rag_using_chromadb/
│       ├── __init__.py
│       ├── ingestion.py
│       ├── chunking.py
│       ├── embeddings.py
│       ├── vectorstore.py
│       ├── retriever.py
│       ├── llm.py
│       ├── rag_chain.py
│       └── pipeline.py
│
├── ingest.py
├── main.py
├── .env.example
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

**Note:** `chroma_db/` is generated locally when documents are indexed. It is excluded from Git.

---

## Features

### Implemented

- [x] PDF document ingestion
- [x] TXT document ingestion
- [x] Document chunking
- [x] Gemini embedding generation
- [x] Persistent local ChromaDB storage
- [x] Semantic similarity search
- [x] Relevant document retrieval
- [x] LangChain LCEL-based RAG chain
- [x] Gemini-powered answer generation
- [x] Context-grounded responses
- [x] Source attribution using document metadata
- [x] Separate ingestion and query execution workflows
- [x] Standalone command-line RAG application

### Planned Improvements

- [ ] Retrieval evaluation using Hit Rate@K and MRR
- [ ] Answer evaluation using faithfulness and relevance
- [ ] Maximum Marginal Relevance (MMR)
- [ ] Metadata filtering
- [ ] Hybrid search
- [ ] Cross-encoder reranking
- [ ] Incremental document ingestion and update handling
- [ ] Query rewriting
- [ ] Contextual compression
- [ ] API deployment using FastAPI
- [ ] Dockerization

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL

cd RAG-Using-ChromaDB
```

### 2. Install uv

Follow the official installation instructions:

https://docs.astral.sh/uv/

### 3. Install Dependencies

```bash
uv sync
```

This creates the project environment and installs the dependencies defined in `pyproject.toml` and `uv.lock`.

### 4. Configure Environment Variables

Create a `.env` file in the project root.

Add your Gemini API key:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Get your API key from Google AI Studio:

https://aistudio.google.com/apikey

**Important:** Never commit your `.env` file or expose your API key publicly.

### 5. Add Documents

Place your PDF and TXT documents inside:

```text
Data/raw/
```

The ingestion pipeline processes documents from this directory.

---

## Running the Application

The project has two independent execution workflows.

### Workflow 1: Document Ingestion

Run the ingestion pipeline:

```bash
uv run python ingest.py
```

This executes the following operations:

1. Loads PDF and TXT documents.
2. Splits documents into chunks.
3. Generates Gemini embeddings.
4. Stores the embeddings and associated metadata in ChromaDB.

The vector database is persisted locally.

**Note:** Run ingestion when initially creating the database or when adding or updating documents. This baseline implementation does not yet provide complete incremental update and deletion handling.

### Workflow 2: Question Answering

Start the RAG application:

```bash
uv run python main.py
```

The application loads the existing ChromaDB collection and initializes the RAG chain.

Example:

```text
Initializing RAG Application...

RAG Application Ready!
Type 'exit' to stop.

Ask a question: What is machine learning?

Answer:
Machine learning is a branch of artificial intelligence
in which systems learn patterns from historical data
to make predictions or decisions without relying on
explicitly hard-coded rules for every scenario.

Sources:
Title: Machine Learning Notes
Page: 0
Source: Data/raw/Machine Learning Notes.pdf

============================================================
Ask a question:
```

Enter `exit` to stop the application.

**Important:** Starting `main.py` does not re-ingest documents or regenerate embeddings. It loads the existing vector database.

---

## How Traditional RAG Works

Traditional RAG consists of two major stages.

### 1. Indexing

The indexing stage prepares external documents for retrieval.

- **Document Loading:** Extracts text and metadata from PDF and TXT files.
- **Chunking:** Splits documents into smaller text segments.
- **Embedding Generation:** Converts text chunks into numerical vector representations using Gemini embedding models.
- **Vector Storage:** Stores embeddings, document content, and metadata in ChromaDB.

### 2. Retrieval and Generation

The retrieval and generation stage answers user questions.

- **Query Embedding:** Converts the user query into a vector representation.
- **Similarity Search:** Retrieves relevant document chunks from ChromaDB.
- **Context Construction:** Combines retrieved chunks into a context.
- **Prompt Construction:** Passes the context and user query into a structured prompt.
- **LLM Generation:** Gemini generates an answer using the provided context.
- **Source Attribution:** Returns the source documents and metadata associated with the retrieved chunks.

---

## Learning Objectives

Through this project, I aim to develop practical understanding of:

- Document ingestion and parsing strategies.
- Text chunking and its impact on retrieval.
- Semantic embeddings and vector representations.
- Vector database operations using ChromaDB.
- Similarity-based document retrieval.
- LangChain Expression Language (LCEL).
- Prompt engineering for context-grounded generation.
- Connecting external knowledge sources with LLMs.
- Building modular and maintainable RAG applications.
- Evaluating and improving retrieval quality.

---

## Future Direction

This project establishes a baseline traditional RAG implementation.

The next development phase will focus on improving retrieval quality and measuring system performance through evaluation.

Planned experiments include comparing similarity search with MMR, implementing reranking, and evaluating retrieval accuracy using a dedicated evaluation dataset.

The objective is to move from a basic working RAG pipeline toward a more reliable and measurable RAG application.

---

## Author

**Mihir Jain**

GitHub: https://github.com/Mihirjain26

---

*This project is part of my hands-on learning journey in Generative AI, Retrieval-Augmented Generation, and LLM Engineering.*