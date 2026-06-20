"""
chunk.py
---------
Step 2 of the RAG pipeline: Text Chunking.

Responsibility: take the page-level Document objects from ingest.py and
split them into smaller, overlapping chunks suitable for embedding.

Chunking strategy chosen: RECURSIVE CHARACTER SPLITTING (paragraph-aware).
Why: RecursiveCharacterTextSplitter tries to split on paragraph breaks
first ("\n\n"), then sentence breaks, then words, only falling back to
raw character cuts as a last resort. This keeps semantically related
text together far better than naive fixed-size splitting, while still
guaranteeing a hard max chunk size (important for embedding model limits
and for keeping retrieved context focused/relevant).

CHUNK_SIZE = 1000 characters, CHUNK_OVERLAP = 150 characters.
Why these numbers: 1000 chars (~150-200 words) is large enough to hold a
complete idea/paragraph but small enough that the LLM gets focused,
relevant context rather than noise. 150 char overlap (~15%) ensures an
answer that happens to fall right at a chunk boundary doesn't lose
context on either side.
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from ingest import load_documents

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def chunk_documents(documents):
    """
    Splits a list of LangChain Document objects into smaller chunks.
    Metadata (source filename, page number) is automatically preserved
    and copied onto every chunk derived from a parent document — this is
    built-in behavior of LangChain's splitter, and it's exactly what lets
    us cite "filename, page X" later at generation time.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],  # paragraph -> line -> sentence -> word -> char
        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    # Tag each chunk with a stable, human-readable chunk id (handy for
    # debugging and for displaying "source chunks used" in the UI).
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    return chunks


if __name__ == "__main__":
    print("Loading documents...")
    docs = load_documents()
    print(f"Loaded {len(docs)} page(s)/section(s)\n")

    print("Chunking...")
    chunks = chunk_documents(docs)
    print(f"Created {len(chunks)} chunks\n")

    print("--- Sample chunk ---")
    sample = chunks[5]
    print(f"Metadata: {sample.metadata}")
    print(f"Length: {len(sample.page_content)} chars")
    print(f"Content: {sample.page_content[:300]}...")
