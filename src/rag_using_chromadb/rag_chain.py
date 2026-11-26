from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from rag_using_chromadb.llm import get_llm
from rag_using_chromadb.retriever import retrieve_documents

prompt = ChatPromptTemplate.from_template(
    """
    You are an AI assistant that answers questions
    using the provided context.

    Context:
    {context}

    Question:
    {question}

    Instructions:
    - Answer only using the provided context.
    - Do not make up information.
    - If the answer is unavailable in the context,
      say "I don't know based on the provided context."
    - Keep the answer clear and concise.
    """
)

def format_context(documents):
    context="\n\n".join(
        doc.page_content
        for doc in documents
    )
    return context

def extract_sources(documents):
    sources = []

    for doc in documents:
        sources.append({
            "source": doc.metadata.get("source"),
            "page": doc.metadata.get("page"),
            "title": doc.metadata.get("title")
        })

    return sources


def create_rag_chain(vectorstore):

    llm = get_llm()

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    rag_chain = (
        {
            "question": RunnablePassthrough(),
            "documents": retriever
        }
        |
        RunnablePassthrough.assign(
            context=lambda x: format_context(x["documents"]),
            sources=lambda x: extract_sources(x["documents"])
        )
        |
        {
            "answer": prompt | llm | StrOutputParser(),
            "context": lambda x: x["context"],
            "sources": lambda x: x["sources"]
        }
    )

    return rag_chain

def retrieve_and_format(question, retriever):
    documents = retriever.invoke(question)

    print("\n========== RETRIEVED CONTEXT ==========\n")

    for i, doc in enumerate(documents, start=1):
        print(f"Document {i}:")
        print(doc.page_content)
        print("Metadata:", doc.metadata)
        print("-" * 50)

    return format_context(documents)