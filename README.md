# Conversational RAG Using LangChain, ChromaDB & Gemini

A hands-on implementation of a **Conversational Retrieval-Augmented Generation (RAG)** application using **LangChain, ChromaDB, Google's Gemini API, and SQLite**.

This project demonstrates how to build a modular RAG application that ingests PDF and TXT documents, generates vector embeddings, retrieves relevant information using semantic similarity search, and generates context-grounded answers using an LLM.

It extends a traditional RAG pipeline with **persistent conversational memory**, allowing the application to understand follow-up questions using previous interactions.

The primary objective is to understand the complete RAG workflow, from document ingestion and vector storage to context-aware retrieval, conversation history management, and LLM-based answer generation.

---

## Project Overview

Large Language Models (LLMs) have limitations when answering questions about private, domain-specific, or external knowledge.

Retrieval-Augmented Generation addresses this by connecting an LLM to an external knowledge source.

This project implements a conversational RAG pipeline where:

1. Documents are loaded from local storage.
2. Documents are split into smaller chunks.
3. Chunks are converted into vector embeddings using Gemini.
4. Embeddings are stored in a persistent local ChromaDB collection.
5. User queries are processed using the conversation history.
6. Follow-up questions are contextualized into standalone queries.
7. Relevant document chunks are retrieved from ChromaDB.
8. Retrieved context and conversation history are passed to Gemini.
9. The LLM generates an answer grounded in the retrieved information.
10. User messages and AI responses are persisted in SQLite.
11. Source metadata is returned for document-level attribution.

The application maintains conversation history across interactions and supports viewing and clearing that history.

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

### 2. Conversational Retrieval and Generation Pipeline

```text
                  USER QUERY
                      |
                      v
                Chat History
                      |
                      v
             History-Aware Retriever
                      |
                      v
             Query Contextualization
                      |
                      v
             Standalone Search Query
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
          Conversation-Aware Prompt
                      |
                      v
                  Gemini LLM
                      |
                      v
                 Final Answer
                      |
             +--------+--------+
             |                 |
             v                 v
       Chat History       Source Metadata
          (SQLite)         Attribution
```

### 3. Conversation History Management

```text
                 USER MESSAGE
                      |
                      v
                RAG Application
                      |
                      v
                Gemini LLM
                      |
                      v
                 AI RESPONSE
                      |
                      v
              SQL Chat History
                      |
                      v
                 SQLite DB
             (Persistent Storage)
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
| SQLite | Persistent conversation history |
| SQLChatMessageHistory | Chat message storage and retrieval |
| SQLAlchemy | Database interaction |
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
│       ├── chat_history.py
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

**Note:**

- `chroma_db/` is generated locally when documents are indexed.
- `chat_history.sqlite` is generated locally when conversation history is stored.
- Both local database files should be excluded from Git.
- `.env` should also be excluded from Git.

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
- [x] Persistent conversational history using SQLite
- [x] Chat history integration with the RAG pipeline
- [x] History-aware retrieval
- [x] Follow-up question contextualization
- [x] Conversation-aware answer generation
- [x] View existing conversation history
- [x] Clear conversation history

### Planned Improvements

- [ ] Retrieval evaluation using Hit Rate@K and MRR
- [ ] Answer evaluation using faithfulness and relevance
- [ ] Maximum Marginal Relevance (MMR)
- [ ] Metadata filtering
- [ ] Hybrid search
- [ ] Cross-encoder reranking
- [ ] Incremental document ingestion and update handling
- [ ] Contextual compression
- [ ] Conversation history windowing and token management
- [ ] Dynamic session management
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
4. Stores embeddings, document content, and metadata in ChromaDB.

The vector database is persisted locally.

**Note:** Run ingestion when initially creating the database or when adding or updating documents. This baseline implementation does not yet provide complete incremental update and deletion handling.

### Workflow 2: Conversational Question Answering

Start the application:

```bash
uv run python main.py
```

The application:

1. Loads the existing ChromaDB collection.
2. Initializes the Gemini LLM.
3. Initializes the conversational RAG chain.
4. Connects to the SQLite chat history database.
5. Retrieves previous messages for the configured session.

Example:

```text
Initializing Conversational RAG Application...

Conversational RAG Application Ready!

Type 'exit' to stop.
Type 'history' to view conversation history.
Type 'clear' to clear conversation history.

Ask a question: What is machine learning?

Answer:
Machine learning is a branch of artificial intelligence
in which systems learn patterns from data to make
predictions or decisions.

Sources:
Title: Machine Learning Notes
Page: 0
Source: Data/raw/Machine Learning Notes.pdf

============================================================

Ask a question: What are its major types?

Answer:
The major types of machine learning include supervised
learning, unsupervised learning, and reinforcement learning.

Sources:
Title: Machine Learning Notes
Page: 0
Source: Data/raw/Machine Learning Notes.pdf

============================================================
```

In the second question, the application uses the conversation history to understand that "its" refers to machine learning.

### Available Commands

| Command | Description |
|---|---|
| `history` | Displays the existing conversation history |
| `clear` | Clears the conversation history for the current session |
| `exit` | Terminates the application |

**Important:**

- Starting `main.py` does not re-ingest documents or regenerate embeddings.
- Chat history is stored separately from the vector database.
- Conversation history persists across application restarts for the same session.
- The current implementation uses a configured session ID. Dynamic multi-user session management is a planned improvement.

---

## How Conversational RAG Works

The application consists of three major components.

### 1. Indexing

The indexing stage prepares external documents for retrieval.

- **Document Loading:** Extracts text and metadata from PDF and TXT files.
- **Chunking:** Splits documents into smaller text segments.
- **Embedding Generation:** Converts text chunks into numerical vector representations using Gemini embedding models.
- **Vector Storage:** Stores embeddings, document content, and metadata in ChromaDB.

### 2. History-Aware Retrieval

Traditional RAG retrieves documents directly using the latest user query.

However, follow-up questions often depend on previous interactions.

For example:

```text
User: What is machine learning?

Assistant: Machine learning is a branch of AI...

User: What are its major types?
```

The second question does not explicitly mention machine learning.

To address this, the application uses conversation history to contextualize the latest query.

The history-aware retriever:

1. Receives the latest user question.
2. Reads the previous conversation messages.
3. Uses the LLM to rewrite the question into a standalone query when necessary.
4. Sends the contextualized query to the retriever.
5. Retrieves relevant document chunks from ChromaDB.

This allows the retrieval system to handle follow-up questions more effectively.

### 3. Context-Aware Generation and Memory

After retrieving relevant documents:

- **Context Construction:** Combines retrieved document chunks into a context.
- **Prompt Construction:** Passes retrieved context, conversation history, and the latest question into a structured prompt.
- **LLM Generation:** Gemini generates an answer grounded in the retrieved context.
- **Source Attribution:** Returns source documents and metadata associated with the retrieved chunks.
- **Conversation Persistence:** Stores the user message and AI response in SQLite for subsequent interactions.

The application uses `SQLChatMessageHistory` to manage persistent conversation messages.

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
- History-aware retrieval.
- Query contextualization and rewriting.
- Conversational RAG architecture.
- Persistent chat history using SQLite.
- Integrating conversation history into LLM applications.
- Building modular and maintainable RAG applications.

---

## Future Direction

This project establishes a foundation for building more reliable conversational RAG applications.

The next development phase will focus on **retrieval quality, evaluation, and production readiness**.

Planned experiments include:

- Comparing similarity search with MMR.
- Implementing hybrid retrieval.
- Adding cross-encoder reranking.
- Evaluating retrieval accuracy using a dedicated evaluation dataset.
- Measuring answer faithfulness and relevance.
- Improving conversation history management through token-aware history windowing.
- Deploying the application through FastAPI and Docker.

The objective is to move beyond a basic working RAG pipeline toward a measurable, reliable, and production-oriented RAG application.

---

## Author

**Mihir Jain**

GitHub: https://github.com/Mihirjain26

---

*This project is part of my hands-on learning journey in Generative AI, Retrieval-Augmented Generation, Conversational AI, and LLM Engineering.*