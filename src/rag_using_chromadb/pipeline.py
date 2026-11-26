from rag_using_chromadb.ingestion import load_documents
from rag_using_chromadb.chunking import split_doc
from rag_using_chromadb.vectorstore import create_vectorstore


def run_ingestion_pipeline():

    print("\n========== DOCUMENT INGESTION ==========")

    # Step 1: Load documents
    print("\n1. Loading documents...")
    documents = load_documents("Data/raw")
    print(f"Loaded {len(documents)} documents")

    # Step 2: Split documents
    print("\n2. Splitting documents...")
    chunks = split_doc(documents)
    print(f"Created {len(chunks)} chunks")

    # Step 3: Create vector database
    print("\n3. Creating vector database...")
    vectorstore = create_vectorstore(chunks)

    print("\nIngestion pipeline completed successfully!")

    return vectorstore