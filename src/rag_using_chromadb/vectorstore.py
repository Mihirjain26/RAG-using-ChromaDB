import hashlib

from langchain_chroma import Chroma
from rag_using_chromadb.embeddings import get_embedding_model


PERSIST_DIRECTORY = "./chroma_db"
COLLECTION_NAME = "rag_collection"


def generate_chunk_ids(chunks):

    ids = []

    for chunk in chunks:

        source = chunk.metadata.get("source", "")
        page = chunk.metadata.get("page", "")

        unique_content = (
            f"{source}_{page}_{chunk.page_content}"
        )

        chunk_id = hashlib.sha256(
            unique_content.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

    return ids


def create_vectorstore(chunks):

    embeddings = get_embedding_model()

    ids = generate_chunk_ids(chunks)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        ids=ids,
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIRECTORY
    )

    return vectorstore


def load_vectorstore():

    embeddings = get_embedding_model()

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIRECTORY
    )

    return vectorstore