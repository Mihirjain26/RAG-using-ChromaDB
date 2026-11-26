from rag_using_chromadb.ingestion import load_documents
from rag_using_chromadb.chunking import split_doc,analyze_chunks

# Step 1: Load documents

documents = load_documents("data/raw")

print("Total Documents:", len(documents))


# Step 2: Split documents

chunks = split_doc(
    documents,
    chunk_size=1000,
    chunk_overlap=200
)

print("Total Chunks:", len(chunks))


# Step 3: Inspect first chunk

print("\nFirst Chunk:")
print(chunks[0].page_content)

print("\nMetadata:")
print(chunks[0].metadata)

print("\nChunk Length:")
print(len(chunks[0].page_content))

# Step 4: Analyze chunks
print("\nChunk Analysis:")
analyze_chunks(chunks)
