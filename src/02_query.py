"""
Basic Vector Memory Retrieval Module.

This script provides a straightforward semantic search interface for the
Financial Research & Strategy Agent's local knowledge base. Unlike the
advanced filtered query engine, this module performs global similarity
searches across all ingested documents (PDFs, Markdown) to retrieve the
most relevant context based purely on mathematical vector distance,
without applying metadata firewalls.
"""

import os

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ==========================================
# Configuration & Path Management
# ==========================================

# Dynamically resolve the base directory to ensure relative paths work reliably.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Target directory for the persistent Chroma SQLite files.
CHROMA_PATH = os.path.join(BASE_DIR, "vector_store")


def query_memory(query_text: str) -> None:
    """
    Executes a global semantic similarity search against the local ChromaDB.

    This function embeds the user's natural language query and compares it
    against the vector space of the entire document corpus. It retrieves the
    top 3 most semantically similar text chunks and prints them to the console
    along with their confidence scores and source files.

    Parameters
    ----------
    query_text : str
        The natural language question or search phrase provided by the user.

    Returns
    -------
    None
        This function outputs directly to the console (CLI) and does not
        return a payload to the caller.

    Notes
    -----
    - **Model Consistency**: It is imperative that `all-MiniLM-L6-v2` is used here,
      as this must match the embedding model used during the ingestion phase.
    - **Relevance Scores**: The `similarity_search_with_relevance_scores` method
      returns a tuple of `(Document, score)`. Depending on Chroma's backend
      configuration (e.g., cosine vs L2), a lower score might actually represent
      a closer match.
    """
    # 1. Initialize the embedding model.
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Pre-flight check to prevent unhandled exceptions if the ETL pipeline hasn't run.
    if not os.path.exists(CHROMA_PATH):
        print(f"❌ Error: Vector store not found at {CHROMA_PATH}.")
        print("Please run the ingestion script to build the knowledge base first.")
        return

    # 2. Instantiate the LangChain Chroma client using the new standard syntax.
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

    print(f"\n🔍 Searching memory for: '{query_text}'")

    # 3. Execute the search.
    # 'k=3' restricts the output to the top 3 most relevant chunks to prevent context bloat.
    results = db.similarity_search_with_relevance_scores(query_text, k=3)

    # Handle the scenario where the DB is empty or no matches meet the threshold.
    if len(results) == 0:
        print("❌ No relevant information found in memory.")
        return

    # 4. Parse and display the results.
    print(f"✅ Found {len(results)} relevant chunks:\n")

    for i, (doc, score) in enumerate(results):
        # Safely extract the source filename from the metadata dictionary.
        source = os.path.basename(doc.metadata.get("source", "Unknown"))

        # Format the output for easy human readability during debugging.
        print(f"--- [Result {i + 1}] (Confidence: {score:.4f}) ---")
        print(f"SOURCE: {source}")
        print(f"CONTENT: {doc.page_content.strip()}")
        print("-" * 50)


def main() -> None:
    """
    Primary execution loop for the basic query interface.

    Provides a simple CLI menu allowing the user to either run a pre-configured
    test query (useful for rapid sanity-checking of the DB) or input a custom
    natural language question.
    """
    # A pre-configured test question to verify the pipeline is working end-to-end.
    default_question = "What is the firm's risk tolerance for mid-cap tech stocks?"

    print("\n--- Financial Agent Query Interface ---")
    print("1. Run Default Test Query")
    print("2. Ask a Custom Question")

    # Capture and sanitize user input.
    choice = input("\nSelect an option (1/2): ").strip()

    # Route execution based on selection.
    if choice == "1":
        query_memory(default_question)

    elif choice == "2":
        user_query = input("\nEnter your question: ").strip()

        # Validate that the user didn't just hit 'Enter'.
        if user_query:
            query_memory(user_query)
        else:
            print("❌ Question cannot be empty.")

    else:
        print("❌ Invalid selection. Aborting.")


if __name__ == "__main__":
    main()
