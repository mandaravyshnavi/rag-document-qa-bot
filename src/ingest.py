"""
ingest.py
----------
Step 1 of the RAG pipeline: Document Ingestion.

Responsibility: load raw files from the /data folder and convert them into
a clean, uniform in-memory representation — a list of LangChain Document
objects, each tagged with metadata (source filename + page number).

This module does NOT chunk or embed anything. Keeping ingestion separate
from chunking (chunk.py) keeps each step independently testable.
"""

import os
import re
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def clean_text(text: str) -> str:
    """
    Light cleaning pass: collapse excessive whitespace/newlines that PDFs
    commonly produce, and strip leading/trailing blank lines.
    """
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def load_documents():
    all_docs = []

    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(f"Data folder not found: {DATA_DIR}")

    filenames = sorted(os.listdir(DATA_DIR))
    if not filenames:
        raise ValueError(f"No files found in {DATA_DIR}. Add your 4-5 documents first.")

    for filename in filenames:
        filepath = os.path.join(DATA_DIR, filename)
        ext = filename.lower().split(".")[-1]

        if ext == "pdf":
            loader = PyPDFLoader(filepath)
            docs = loader.load()
        elif ext == "txt":
            loader = TextLoader(filepath, encoding="utf-8")
            docs = loader.load()
            docs[0].metadata["page"] = "N/A"
        elif ext == "docx":
            loader = Docx2txtLoader(filepath)
            docs = loader.load()
            docs[0].metadata["page"] = "N/A"
        else:
            print(f"  Skipping unsupported file type: {filename}")
            continue

        for doc in docs:
            doc.page_content = clean_text(doc.page_content)
            doc.metadata["source"] = filename
            if "page" in doc.metadata and isinstance(doc.metadata["page"], int):
                doc.metadata["page"] = doc.metadata["page"] + 1

        all_docs.extend(docs)
        print(f"  Loaded {filename}: {len(docs)} page(s)/section(s)")

    return all_docs


if __name__ == "__main__":
    print(f"Scanning {DATA_DIR} ...")
    documents = load_documents()
    print(f"\nTotal pages/sections loaded: {len(documents)}")
    print("\n--- Sample of first document ---")
    print(f"Source: {documents[0].metadata}")
    print(f"Content preview: {documents[0].page_content[:300]}...")