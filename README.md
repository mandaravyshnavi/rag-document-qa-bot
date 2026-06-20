# Document Q&A Bot — RAG Pipeline with Gemini

A command-line and web-based Question & Answer bot that retrieves grounded answers from a
custom knowledge base of PDF and text documents using Retrieval-Augmented Generation (RAG).
Built end-to-end with LangChain, Google Gemini, and ChromaDB — no answer is generated without
supporting evidence from the source documents, and every answer includes a citation back to its
source file and page number.

---

## Tech Stack

| Component         | Library / Tool                  | Version    |
|--------------------|----------------------------------|------------|
| Orchestration       | langchain                       | 0.3.7      |
| LLM (generation)    | langchain-google-genai          | 2.0.4      |
| LLM model           | Gemini (`gemini-3.5-flash`)     | API        |
| Embeddings          | Gemini (`gemini-embedding-001`) | API        |
| Vector database     | ChromaDB (via langchain-chroma) | 0.5.18 / 0.1.4 |
| PDF parsing         | pypdf                           | 5.1.0      |
| DOCX parsing        | python-docx / docx2txt          | 1.1.2 / 0.8|
| Env management      | python-dotenv                   | 1.0.1      |
| Web UI (bonus)      | streamlit                       | 1.40.1     |
| Language            | Python                          | 3.12       |

---

## Architecture Overview

The pipeline is split into two independent phases — **indexing** (run once, or whenever
`/data` changes) and **querying** (run every time a user asks a question) — satisfying a clean
separation of concerns:

```
INDEXING PHASE (run once):
  /data files
      │
      ▼
  ingest.py        →  loads PDF/TXT/DOCX, extracts clean text, tags each
                       page with metadata {source filename, page number}
      │
      ▼
  chunk.py          →  splits documents into ~1000-character overlapping
                        chunks using recursive, paragraph-aware splitting
      │
      ▼
  embed_store.py     →  embeds all chunks in rate-limit-safe batches via
                        Gemini's embedding model, persists vectors to
                        ChromaDB on disk (/index_store)


QUERYING PHASE (run every time a user asks something):
  User question
      │
      ▼
  retrieve.py        →  embeds the question (same embedding model as
                        indexing), runs similarity search against the
                        persisted ChromaDB store, returns top-k chunks
      │
      ▼
  generate.py         →  builds a strict grounding prompt with the
                        retrieved chunks as context, calls Gemini
                        (gemini-3.5-flash) to generate an answer,
                        refuses to answer if context is insufficient
      │
      ▼
  cli.py / app.py     →  displays the answer + source citations
                        (filename, page, relevance score) to the user
```

---

## Chunking Strategy

**Strategy chosen: Recursive character splitting (paragraph-aware), via LangChain's
`RecursiveCharacterTextSplitter`.**

**Why:** Rather than cutting text at a fixed character count regardless of where that falls,
this splitter tries to break at paragraph boundaries (`\n\n`) first, then sentence boundaries,
then words — only falling back to a raw character cut as a last resort. This keeps semantically
related sentences together far more often than naive fixed-size chunking, which produces more
coherent, useful context for the LLM.

**Parameters:**
- `chunk_size = 1000` characters (~150–200 words) — large enough to capture a complete idea or
  paragraph, small enough to keep retrieved context focused rather than noisy.
- `chunk_overlap = 150` characters (~15%) — ensures that if a relevant sentence sits right at a
  chunk boundary, it still appears (duplicated) in the neighboring chunk, so context isn't lost
  at the edges.

Each chunk inherits metadata (`source` filename, `page` number) from its parent document, which
is what powers the citation system end-to-end.

---

## Embedding Model and Vector Database

**Embedding model: Gemini `gemini-embedding-001`**
Chosen to keep the entire pipeline on a single provider (Gemini) rather than mixing embedding
and generation APIs — simpler setup, one API key to manage, and it performs strongly on the
MTEB multilingual retrieval benchmark.

**Vector database: ChromaDB**
Chosen because it persists to disk with a single `persist_directory` argument (no separate
server process required, unlike Qdrant/Weaviate), has first-class LangChain integration, and is
simple to reason about for a self-contained CLI/Streamlit tool like this one.

**Note on embedding batching:** the Gemini free tier enforces a strict rate limit on embedding
calls (100/minute). `embed_store.py` batches chunks in safe groups (40 at a time) with pauses
between batches, plus automatic retry-with-backoff if a rate limit is still hit. This satisfies
the requirement that embedding calls be batched rather than looped one-at-a-time, while staying
within free-tier constraints.

---

## Setup Instructions

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd rag-document-qa
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up your Gemini API key
Create a `.env` file in the project root (see [Environment Variables](#environment-variables)
below).

### 5. Build the index (run once)
```bash
python src/embed_store.py
```
This loads all documents in `/data`, chunks them, embeds them, and persists the vector store to
`/index_store`. Takes a few minutes due to free-tier rate limiting — this is expected.

### 6. Run the bot

**Command line:**
```bash
python src/cli.py
```

**Web UI (Streamlit):**
```bash
streamlit run app.py
```

---

## Environment Variables

Create a file named `.env` in the project root with the following:

```
GOOGLE_API_KEY=your_gemini_api_key_here
```

Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

**Never commit your actual `.env` file** — it's already excluded via `.gitignore`. Only
`.env.example` (with a placeholder value) is committed to the repository.

---

## Example Queries

| Question | Expected answer theme |
|---|---|
| "What is the NIST definition of cloud computing?" | Definition involving on-demand network access, shared configurable resources, five essential characteristics, three service models, four deployment models |
| "What does the WHO recommend for sugar intake?" | Free sugars should be under 10% of total energy intake, with under 5% suggested for additional benefit |
| "What was NASA's vision for space exploration announced in 2004?" | Robotic missions to the Moon by 2008, human missions by 2015, Moon as a testing ground for Mars |
| "What is TSM and what does the move drm command do?" | Tivoli Storage Manager overview and the purpose of the `move drm` command in backup/DR workflows |
| "What is the boiling point of mercury?" *(unanswerable)* | Bot should respond: "I cannot find this information in the provided documents." — demonstrates the system refuses to answer from its own training data when the answer isn't in the indexed documents. |

---

## Known Limitations

- **Free-tier rate limits**: both the embedding and generation calls are subject to Google's
  Gemini free-tier quotas (e.g. 100 embedding calls/minute, daily generation request caps that
  vary by model). Re-indexing a large document set can take several minutes due to required
  pauses between embedding batches.
- **Retrieval is similarity-based, not guaranteed-relevant**: the system always returns its
  top-k chunks regardless of how relevant they actually are. For genuinely unanswerable
  questions, retrieved chunks typically have visibly worse similarity scores, and the LLM is
  instructed to recognize this and decline — but this depends on the LLM correctly judging
  relevance rather than a hard similarity threshold cutoff.
- **No conversational memory**: each question is handled independently; the bot does not
  currently support follow-up questions that depend on earlier conversation context.
- **Chunking can split tables/structured data awkwardly**: documents with dense tables or
  structured layouts (e.g. some PDF appendices) may have content split across chunks in ways
  that lose some structural context.
- **PDF text extraction quality varies by source**: some PDFs (especially older or scanned-style
  documents) may extract with minor formatting artifacts; this is a known limitation of
  text-based PDF parsing versus OCR.

---

## Project Structure

```
rag-document-qa/
├── data/                  # source documents (PDF/TXT)
├── src/
│   ├── ingest.py          # document loading + text extraction
│   ├── chunk.py            # text chunking with overlap
│   ├── embed_store.py       # embedding + ChromaDB indexing/loading
│   ├── retrieve.py          # similarity search / retrieval
│   ├── generate.py          # prompt construction + LLM answer generation
│   └── cli.py                # interactive command-line interface
├── app.py                   # Streamlit web UI (bonus)
├── index_store/              # persisted ChromaDB vector store (generated, gitignored)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```
