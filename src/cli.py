"""
cli.py
-------
Step 6 of the RAG pipeline: User Interface (command-line).

Responsibility: provide an interactive loop where the user types natural
language questions and receives grounded answers with source citations,
satisfying the assignment's minimum UI requirement (section 4.7):
"At minimum, the bot must run from the command line as an interactive loop"
and "must display the answer and the source chunks used."

Run with: python src/cli.py
"""

from generate import generate_answer, DEFAULT_K


BANNER = """
==================================================
  Document Q&A Bot (RAG + Gemini)
==================================================
Ask a question about the documents in /data.
Type 'exit' or 'quit' to stop.
Type 'k=<number>' to change how many chunks are retrieved per query (current: {k}).
==================================================
"""


def print_result(result):
    print(f"\nAnswer:\n{result['answer']}\n")
    print("Sources used:")
    for c in result["citations"]:
        print(f"  - {c['source']} (page {c['page']}, relevance score {c['score']})")
        print(f"    \"{c['preview']}...\"")
    print()


def main():
    k = DEFAULT_K
    print(BANNER.format(k=k))

    while True:
        try:
            user_input = input("Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting. Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            print("Exiting. Goodbye!")
            break

        if user_input.lower().startswith("k="):
            try:
                k = int(user_input.split("=")[1])
                print(f"  [k updated to {k}]\n")
            except (ValueError, IndexError):
                print("  [Invalid format. Use e.g. k=5]\n")
            continue

        print("\nSearching documents and generating answer...")
        try:
            result = generate_answer(user_input, k=k)
            print_result(result)
        except Exception as e:
            print(f"\n[Error] Something went wrong: {e}\n")


if __name__ == "__main__":
    main()
