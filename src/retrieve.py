"""
retrieve.py
------------
Step 4 of the RAG pipeline: Retrieval.

Responsibility: given a user's natural-language question, embed it using
the SAME embedding model used at indexing time, then perform a similarity
search against the persisted ChromaDB store to find the top-k most
relevant chunks.

This module does NOT call the LLM or generate any answer — it only
retrieves raw context. generate.py consumes its output. Keeping retrieval
and generation separate makes both independently testable: you can sanity
check "are we finding the right chunks?" before ever worrying about
whether the LLM's final answer is good.
"""

from embed_store import load_index

DEFAULT_K = 4  # number of chunks to retrieve per query; configurable per call


def retrieve_chunks(query: str, k: int = DEFAULT_K):
    """
    Embeds `query` and returns the top-k most similar chunks from the
    persisted vector store, each as a (Document, similarity_score) tuple.
    Lower score = more similar (Chroma returns L2 distance by default).
    """
    vectorstore = load_index()
    results = vectorstore.similarity_search_with_score(query, k=k)
    return results


if __name__ == "__main__":
    # Quick standalone test: run `python src/retrieve.py` to sanity-check
    # retrieval before building generation on top of it.
    test_query = "What is the NIST definition of cloud computing?"
    print(f"Query: {test_query}\n")

    results = retrieve_chunks(test_query, k=DEFAULT_K)

    for i, (doc, score) in enumerate(results, 1):
        print(f"--- Result {i} (score: {score:.4f}) ---")
        print(f"Source: {doc.metadata.get('source')} | Page: {doc.metadata.get('page')}")
        print(f"Content: {doc.page_content[:200]}...\n")
