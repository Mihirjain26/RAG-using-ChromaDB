from rag_using_chromadb.vectorstore import load_vectorstore
from rag_using_chromadb.rag_chain import create_rag_chain


def main():

    print("\nInitializing RAG Application...")

    # Load existing vector database
    vectorstore = load_vectorstore()

    # Create RAG chain
    rag_chain = create_rag_chain(vectorstore)

    print("\nRAG Application Ready!")
    print("Type 'exit' to stop.\n")

    while True:

        question = input("Ask a question: ").strip()

        if question.lower() == "exit":
            print("Exiting RAG Application.")
            break

        if not question:
            continue

        try:
            response = rag_chain.invoke(question)

            print("\nAnswer:")
            print(response["answer"])

            print("\nSources:")

            for source in response["sources"]:
                print(
                    f"Title: {source['title']} | "
                    f"Page: {source['page']} | "
                    f"Source: {source['source']}"
                )

            print("\n" + "=" * 60)

        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()