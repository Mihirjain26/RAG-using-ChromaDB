from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_classic.chains import (
    create_history_aware_retriever,
    create_retrieval_chain
)

from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain
)

from langchain_core.output_parsers import StrOutputParser

from rag_using_chromadb.llm import get_llm
from rag_using_chromadb.chat_history import get_chat_history


# --------------------------------------------------
# 1. QUERY REFORMULATION PROMPT
# --------------------------------------------------

contextualize_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            Given the conversation history and the latest user question,
            rewrite the latest question into a standalone question.

            Resolve references such as:
            - it
            - they
            - them
            - this
            - that

            Preserve the original meaning.

            If the question is already standalone,
            return it unchanged.

            Do not answer the question.

            Return only the rewritten question.
            """
        ),

        MessagesPlaceholder(variable_name="chat_history"),

        ("human", "{input}")
    ]
)


# --------------------------------------------------
# 2. ANSWER GENERATION PROMPT
# --------------------------------------------------

qa_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are an AI assistant that answers questions
            using the provided context.

            Context:
            {context}

            Instructions:
            - Answer only using the provided context.
            - Use conversation history to understand follow-up questions.
            - Do not make up information.
            - If the answer is unavailable in the context,
              say "I don't know based on the provided context."
            - Keep the answer clear and concise.
            """
        ),

        MessagesPlaceholder(variable_name="chat_history"),

        ("human", "{input}")
    ]
)


# --------------------------------------------------
# 3. FORMAT SOURCES
# --------------------------------------------------

def extract_sources(documents):

    sources = []

    for doc in documents:

        sources.append({
            "source": doc.metadata.get("source"),
            "page": doc.metadata.get("page"),
            "title": doc.metadata.get("title")
        })

    return sources


# --------------------------------------------------
# 4. CREATE CONVERSATIONAL RAG CHAIN
# --------------------------------------------------

def create_rag_chain(vectorstore, session_id):

    llm = get_llm()

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    # Get persistent conversation history
    chat_history = get_chat_history(session_id)

    # Create history-aware retriever
    history_aware_retriever = create_history_aware_retriever(
        llm,
        retriever,
        contextualize_prompt
    )

    # Create document generation chain
    question_answer_chain = create_stuff_documents_chain(
        llm,
        qa_prompt
    )

    # Combine retrieval and generation
    rag_chain = create_retrieval_chain(
        history_aware_retriever,
        question_answer_chain
    )

    return rag_chain, chat_history