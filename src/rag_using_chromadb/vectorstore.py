from langchain_chroma import Chroma
from  rag_using_chromadb.embeddings import get_embedding_model

embeddings=get_embedding_model()

persist_directory="./chroma_db"

def create_vectorstore(chunks):
    vectorstore=Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="rag_collection",
        persist_directory=persist_directory
    )

    return vectorstore

def load_vectorstore():

    embeddings = get_embedding_model()

    vectorstore = Chroma(
        collection_name="rag_collection",
        embedding_function=embeddings,
        persist_directory=persist_directory
    )

    return vectorstore