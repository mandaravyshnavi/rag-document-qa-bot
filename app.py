"""
app.py
-------
Bonus UI (assignment section 4.7): a simple Streamlit web interface for
the Document Q&A Bot, as an alternative to the CLI in src/cli.py.

Run with: streamlit run app.py

This file sits at the project root (not in /src) because Streamlit's
convention is to run the entry-point script directly from the repo root.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
from generate import generate_answer, DEFAULT_K

st.set_page_config(page_title="Document Q&A Bot", page_icon="📄", layout="centered")

st.title("📄 Document Q&A Bot")
st.caption("RAG pipeline powered by LangChain + Gemini + ChromaDB")

with st.sidebar:
    st.header("Settings")
    k = st.slider(
        "Number of chunks to retrieve (k)",
        min_value=1, max_value=10, value=DEFAULT_K,
        help="How many of the most relevant document chunks are passed to the LLM as context."
    )
    st.markdown("---")
    st.markdown("**Knowledge base documents:**")
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    if os.path.isdir(data_dir):
        for f in sorted(os.listdir(data_dir)):
            st.markdown(f"- {f}")

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask a question about the documents:", placeholder="e.g. What is the NIST definition of cloud computing?")
ask_clicked = st.button("Ask", type="primary")

if ask_clicked and question.strip():
    with st.spinner("Searching documents and generating answer..."):
        try:
            result = generate_answer(question.strip(), k=k)
            st.session_state.history.insert(0, result)
        except Exception as e:
            st.error(f"Something went wrong: {e}")

# Display conversation history, most recent first
for result in st.session_state.history:
    st.markdown(f"### Q: {result['question']}")
    st.markdown(result["answer"])

    with st.expander(f"📚 Sources used ({len(result['citations'])} chunks)"):
        for c in result["citations"]:
            st.markdown(f"**{c['source']}** (page {c['page']}, relevance score {c['score']})")
            st.markdown(f"> {c['preview']}...")
            st.markdown("---")

    st.markdown("---")
