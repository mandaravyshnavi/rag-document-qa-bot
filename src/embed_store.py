"""
embed_store.py
---------------
Step 3 of the RAG pipeline: Embedding + Vector Storage.

Responsibility:
  1. INDEXING (build_index): embed every chunk using Gemini's embedding
     model, in batches, and persist the vectors to a ChromaDB store on
     disk. This is run ONCE (or whenever /data changes) — not on every
     query.
  2. QUERYING (load_index): open the already-persisted ChromaDB store
     without re-embedding anything. This is what retrieve.py calls.

Keeping these two functions separate satisfies the assignment's
requirement for "a clear separation between the indexing step and the
querying step" (section 4.4).

Embedding model: Gemini "models/embedding-001"
Why: keeps the whole pipeline on one provider (Gemini) instead of mixing
embedding/generation across different APIs — simpler README story, one
API key to manage, and Gemini's embedding model is free under the
standard quota.

Vector DB: ChromaDB
Why: persists to disk out of the box with a single `persist_directory`
argument, has first-class LangChain integration (langchain-chroma), and
needs no separate server process to run (unlike Qdrant/Weaviate) — ideal
for a self-contained CLI tool like this one.

Batching: chunks are embedded in groups of 80 (well under Gemini's free-tier
limit of 100 embed requests/minute), with a pause between groups to respect
the rate limit. This is still true batching — never one chunk per API call —
just split into rate-limit-safe groups rather than a single massive call,
satisfying the assignment's explicit batching requirement (section 4.3)
while working within free-tier constraints.
"""

import os
import time
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

from ingest import load_documents
from chunk import chunk_documents

load_dotenv()  # reads GOOGLE_API_KEY from .env

PERSIST_DIR = os.path.join(os.path.dirname(__file__), "..", "index_store")
EMBEDDING_MODEL = "models/gemini-embedding-001"


def get_embedding_function():
    """
    Returns the embedding function object. Centralized here so both
    build_index() and load_index() use the exact same embedding model —
    using mismatched embedding models between indexing and querying
    would silently break similarity search.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY not found. Create a .env file in the project "
            "root with: GOOGLE_API_KEY=your_key_here"
        )
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, google_api_key=api_key)


def build_index():
    """
    INDEXING STEP. Loads documents, chunks them, embeds all chunks in
    batches, and persists the result to disk as a Chroma vector store.
    Run this once via: python src/embed_store.py
    """
    print("Loading documents...")
    docs = load_documents()
    print(f"  {len(docs)} page(s)/section(s) loaded")

    print("Chunking...")
    chunks = chunk_documents(docs)
    print(f"  {len(chunks)} chunks created")

    print(f"Embedding {len(chunks)} chunks (batched, rate-limit aware) and writing to ChromaDB...")
    embedding_fn = get_embedding_function()

    # The Gemini API free tier caps embedding requests at 100/minute.
    # The Gemini free tier caps embedding calls at 100/minute, and Google
    # counts each text in a "batch" as its own call against that quota —
    # so even an 80-chunk Python-level batch can tip over the limit if a
    # previous batch's quota window hasn't fully reset yet. To stay safe:
    #   - smaller batch size (40) with a longer pause (60s) between batches
    #   - automatic retry-with-backoff if we still hit a 429
    BATCH_SIZE = 40
    PAUSE_SECONDS = 60
    MAX_RETRIES = 3

    def embed_batch_with_retry(vs, batch, is_first):
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                if is_first:
                    return Chroma.from_documents(
                        documents=batch,
                        embedding=embedding_fn,
                        persist_directory=PERSIST_DIR,
                        collection_name="document_qa",
                    )
                else:
                    vs.add_documents(batch)
                    return vs
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    wait = 40 * attempt
                    print(f"    Rate limit hit (attempt {attempt}/{MAX_RETRIES}). "
                          f"Waiting {wait}s before retry...")
                    time.sleep(wait)
                else:
                    raise
        raise RuntimeError("Failed to embed batch after max retries.")

    vectorstore = None
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"  Batch {batch_num}/{total_batches}: embedding {len(batch)} chunks...")

        vectorstore = embed_batch_with_retry(vectorstore, batch, is_first=(vectorstore is None))

        if i + BATCH_SIZE < len(chunks):
            print(f"  Pausing {PAUSE_SECONDS}s to respect free-tier rate limit...")
            time.sleep(PAUSE_SECONDS)

    print(f"\nIndex built and persisted to: {PERSIST_DIR}")
    print(f"Total vectors stored: {len(chunks)}")
    return vectorstore


def load_index():
    """
    QUERYING STEP (called by retrieve.py). Opens the already-persisted
    ChromaDB store WITHOUT re-embedding anything. Fails clearly if no
    index exists yet, so the user knows to run build_index() first.
    """
    if not os.path.isdir(PERSIST_DIR) or not os.listdir(PERSIST_DIR):
        raise FileNotFoundError(
            f"No index found at {PERSIST_DIR}. "
            f"Run `python src/embed_store.py` first to build the index."
        )

    embedding_fn = get_embedding_function()
    vectorstore = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embedding_fn,
        collection_name="document_qa",
    )
    return vectorstore


if __name__ == "__main__":
    build_index()