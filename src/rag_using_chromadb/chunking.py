from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def split_doc(documents,chunk_size=800,chunk_overlap=150):
    text_splitter=RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks=text_splitter.split_documents(documents)
    return chunks

def analyze_chunks(chunks):

    if not chunks:
        raise ValueError("No chunks available for analysis.")

    chunk_lengths = [
        len(chunk.page_content)
        for chunk in chunks
    ]

    print("Total Chunks:", len(chunks))
    print("Average Chunk Length:", sum(chunk_lengths) / len(chunk_lengths))
    print("Maximum Chunk Length:", max(chunk_lengths))
    print("Minimum Chunk Length:", min(chunk_lengths))