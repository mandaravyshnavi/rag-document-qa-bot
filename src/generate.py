"""
generate.py
------------
Step 5 of the RAG pipeline: Answer Generation.

Responsibility: take the user's question + the retrieved chunks from
retrieve.py, build a strict grounding prompt, call Gemini to generate a
final answer, and return that answer along with the source citations
(filename + page) used to produce it.

Critical requirement (assignment section 4.6): "Do not allow the model to
answer from its own training data if the answer is not in the retrieved
context." This is enforced via an explicit, strict system instruction
below — if the retrieved chunks don't contain the answer, Gemini is
instructed to say so rather than fall back on its own knowledge.
"""

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate

from retrieve import retrieve_chunks, DEFAULT_K

load_dotenv()

GENERATION_MODEL = "gemini-3.5-flash"# fast + capable + free-tier friendly

SYSTEM_PROMPT = """You are a document Q&A assistant. You must answer the user's question
using ONLY the context provided below, which was retrieved from a set of source documents.

STRICT RULES:
1. Only use information explicitly present in the CONTEXT section below.
2. Do NOT use any knowledge from your own training data, even if you know the answer.
3. If the CONTEXT does not contain enough information to answer the question, respond
   exactly with: "I cannot find this information in the provided documents."
4. When you do answer, be concise and accurate to what the context actually says.
5. Do not fabricate, guess, or extrapolate beyond what the context states.

CONTEXT:
{context}
"""

USER_PROMPT = "Question: {question}"


def get_llm():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY not found. Create a .env file in the project "
            "root with: GOOGLE_API_KEY=your_key_here"
        )
    return ChatGoogleGenerativeAI(model=GENERATION_MODEL, google_api_key=api_key, temperature=0)


def format_context(retrieved):
    """
    Formats retrieved (Document, score) tuples into a single context string
    for the prompt, with each chunk clearly labeled by its source and page
    so the LLM can naturally reference them, and so we can show the same
    labels to the user as citations.
    """
    blocks = []
    for i, (doc, score) in enumerate(retrieved, 1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "N/A")
        blocks.append(f"[Chunk {i} | Source: {source}, Page: {page}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def generate_answer(question: str, k: int = DEFAULT_K):
    """
    Full retrieve -> generate flow for one question. Returns a dict with
    the answer text and the list of source citations actually retrieved
    (so the CLI/UI can display "source chunks used" per the assignment's
    UI requirement, section 4.7).
    """
    retrieved = retrieve_chunks(question, k=k)
    context = format_context(retrieved)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("user", USER_PROMPT),
    ])

    llm = get_llm()
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})

    citations = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", "N/A"),
            "score": round(score, 4),
            "preview": doc.page_content[:150],
        }
        for doc, score in retrieved
    ]

    return {
        "question": question,
        "answer": response.content,
        "citations": citations,
    }


if __name__ == "__main__":
    test_question = "What is the NIST definition of cloud computing?"
    result = generate_answer(test_question)

    print(f"Question: {result['question']}\n")
    print(f"Answer:\n{result['answer']}\n")
    print("--- Sources used ---")
    for c in result["citations"]:
        print(f"  {c['source']} (page {c['page']}, score {c['score']})")
