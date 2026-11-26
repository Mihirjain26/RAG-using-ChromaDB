from rag_using_chromadb.ingestion import load_documents

documents = load_documents("data/raw")

print("Total Documents Loaded:", len(documents))

for index, doc in enumerate(documents):

    print(f"\nDocument {index + 1}")

    print("Source:", doc.metadata.get("source"))

    print("Content:", doc.page_content[:250])

    print("Metadata:", doc.metadata)