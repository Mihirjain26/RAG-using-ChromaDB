def retrieve_documents(vectorstore, query, k=3):

    results = vectorstore.similarity_search(
        query=query,
        k=k
    )

    return results

def retrieve_documents_with_scores(vectorstore, query, k=3):

    results = vectorstore.similarity_search_with_score(
        query=query,
        k=k
    )

    return results