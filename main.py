from rag_using_chromadb.vectorstore import load_vectorstore
from rag_using_chromadb.rag_chain import create_rag_chain


def main():

    print("\nInitializing Conversational RAG Application...")

    # Load existing vector database
    vectorstore = load_vectorstore()

    # Create conversation session
    session_id = "user_001"

    # Create conversational RAG chain
    rag_chain, chat_history = create_rag_chain(
        vectorstore,
        session_id
    )

    print("\nConversational RAG Application Ready!")
    print("Type 'exit' to stop.")
    print("Type 'history' to view conversation history.")
    print("Type 'clear' to clear conversation history.\n")

    while True:

        question = input("Ask a question: ").strip()

        if question.lower() == "exit":
            print("Exiting RAG Application.")
            break

        if question.lower() == "history":

            print("\nChat History:")

            for message in chat_history.messages:
                print(f"{message.type}: {message.content}")

            print("\n" + "=" * 60)
            continue

        if question.lower() == "clear":

            chat_history.clear()

            print("\nConversation history cleared.\n")
            continue

        if not question:
            continue

        try:

            response = rag_chain.invoke(
                {
                    "input": question,
                    "chat_history": chat_history.messages
                }
            )

            # Save conversation messages
            chat_history.add_user_message(question)

            chat_history.add_ai_message(response["answer"])

            print("\nAnswer:")
            print(response["answer"])

            print("\nSources:")

            for source in extract_sources_from_response(response):

                print(
                    f"Title: {source['title']} | "
                    f"Page: {source['page']} | "
                    f"Source: {source['source']}"
                )

            print("\n" + "=" * 60)

        except Exception as e:

            print(f"Error: {e}")


def extract_sources_from_response(response):

    documents = response.get("context", [])

    sources = []

    for doc in documents:

        sources.append({
            "source": doc.metadata.get("source"),
            "page": doc.metadata.get("page"),
            "title": doc.metadata.get("title")
        })

    return sources


if __name__ == "__main__":
    main()