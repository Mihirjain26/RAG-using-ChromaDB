from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from numpy import vectorize
from rag_using_chromadb.chunking import split_doc
from rag_using_chromadb.vectorstore import load_vectorstore, generate_chunk_ids

def load_single_document(file_path):
    file_path=Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    if file_path.suffix.lower()==".pdf":
        loader=PyPDFLoader(str(file_path))

    elif file_path.suffix.lower()==".txt":
        loader=TextLoader(str(file_path),encoding="utf-8")

    else: raise ValueError("Only PDF and TXT files are supported.")

    documents=loader.load()

    for doc in documents:
        doc.metadata["source"] = str(file_path.resolve())
        doc.metadata["title"] = file_path.stem

    return documents

def add_document(file_path):
    documents=load_single_document(file_path)
    chunks=split_doc(documents)
    ids=generate_chunk_ids(chunks)
    vectorstore=load_vectorstore()
    existing = vectorstore.get(
        ids=ids,
        include=[]
    )

    existing_ids = set(existing["ids"])

    new_chunks = []
    new_ids = []

    for chunk, chunk_id in zip(chunks, ids):

        if chunk_id not in existing_ids:

            new_chunks.append(chunk)
            new_ids.append(chunk_id)

    if not new_chunks:

        print("\nDocument already exists in the database.")
        print("No new chunks were added.")

        return vectorstore

    print(f"\n5. Adding {len(new_chunks)} new chunks...")

    vectorstore.add_documents(
        documents=new_chunks,
        ids=new_ids
    )

    print("\nDocument successfully added!")

    print(f"Total chunks processed: {len(chunks)}")
    print(f"New chunks added: {len(new_chunks)}")
    print(f"Existing chunks skipped: {len(existing_ids)}")

    return vectorstore