from rag_using_chromadb.document_manager import add_document


if __name__ == "__main__":

    file_path = input(
        "Enter the PDF/TXT document path: "
    ).strip().strip('"')

    try:

        add_document(file_path)

    except Exception as e:

        print(f"\nError adding document: {e}")