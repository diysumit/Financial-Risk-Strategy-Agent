"""
Advanced Vector Retrieval and Metadata Firewall Module.

This script serves as the semantic search engine for the Financial Research
& Strategy Agent. It queries the local ChromaDB vector store using a user's
natural language prompt. Crucially, it implements a "Metadata Firewall"
pattern, allowing the system to restrict similarity searches to specific
document taxonomies (e.g., prioritizing hard facts over subjective opinions)
before the context is ever passed to an LLM.
"""

import os
from typing import Optional

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ==========================================
# Configuration & Path Management
# ==========================================

# Dynamically resolve the absolute path to ensure consistent execution.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Target directory where the persistent Chroma database resides.
CHROMA_PATH = os.path.join(BASE_DIR, "vector_store")


def filtered_query(query_text: str, category_filter: Optional[str] = None) -> None:
    """
    Executes a semantic similarity search against the vector database,
    optionally restricting the search space via metadata filtering.

    This function embeds the incoming user query into a vector space using
    the same embedding model utilized during ingestion. It then calculates
    cosine similarity (or the distance metric configured in Chroma) to retrieve
    the top `k` most relevant text chunks, applying an exact-match filter on
    the `doc_category` metadata field if provided.

    Parameters
    ----------
    query_text : str
        The natural language question or search term provided by the user.
    category_filter : Optional[str], default=None
        The specific `doc_category` to restrict the search to (e.g.,
        'official_record', 'market_sentiment'). If None, a global search
        across all documents is performed.

    Returns
    -------
    None
        This function outputs directly to the standard output (CLI) and
        does not return a programmatic payload.

    Notes
    -----
    - **Relevance Scores**: LangChain returns a distance score alongside the
      document. Depending on the underlying metric (e.g., L2 distance vs.
      cosine similarity), lower or higher might be better. For Chroma's default,
      a lower distance generally means higher similarity.
    - **Kwargs Unpacking**: The search parameters are constructed as a dictionary
      (`search_kwargs`) and unpacked into the retrieval method. This allows
      dynamic injection of the `filter` argument only when it is explicitly requested.
    """
    # 1. Initialize the exact same embedding model used during ingestion.
    # If a different model is used here, the vector math will completely fail.
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Pre-flight check: Ensure the database actually exists before querying.
    if not os.path.exists(CHROMA_PATH):
        print(f"❌ Error: Vector store not found at {CHROMA_PATH}.")
        return

    # 2. Connect to the existing Chroma database.
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

    # 3. Construct the Search Parameters (The "Firewall")
    # We default to retrieving the top 3 most relevant chunks (k=3).
    search_kwargs = {"k": 3}

    if category_filter:
        print(f"\n🧱 [FIREWALL ACTIVE] Restricting search to: '{category_filter}'")
        # Chroma expects filters as a dictionary mapping metadata keys to expected values.
        search_kwargs["filter"] = {"doc_category": category_filter}
    else:
        print("\n🌐 [NO FIREWALL] Searching all documents globally...")

    print(f"🔍 Searching for: '{query_text}'")

    # 4. Execute the Semantic Search
    # Unpack the dynamically built search_kwargs dictionary into the method.
    results = db.similarity_search_with_relevance_scores(query_text, **search_kwargs)

    # Handle the edge case where no chunks meet the similarity threshold or filter criteria.
    if not results:
        print("❌ No relevant information found within this category.")
        return

    # 5. Display the Results
    print(f"✅ Found {len(results)} relevant chunks:\n")

    for i, (doc, score) in enumerate(results):
        # Safely extract metadata using .get() to prevent KeyError on malformed chunks.
        source = os.path.basename(doc.metadata.get("source", "Unknown"))
        doc_cat = doc.metadata.get("doc_category", "Uncategorized")

        # Output the formatted chunk data for user review.
        print(f"--- [Result {i + 1}] (Confidence: {score:.4f}) ---")
        print(f"CATEGORY: {doc_cat.upper()} | SOURCE: {source}")
        print(f"CONTENT: {doc.page_content.strip()}")
        print("-" * 60)


def main() -> None:
    """
    Primary execution loop for the CLI Query Engine.

    Provides an interactive terminal menu allowing the user to select their
    desired metadata filter (the firewall configuration) before submitting
    a natural language query.
    """
    print("\n--- Advanced Financial Query Engine (Filtered) ---")
    print("1. Query Official Records (Facts & Macro Data)")
    print("2. Query Market Sentiment (Substack Opinions)")
    print("3. Query Internal Policies (Firm Rules)")
    print("4. Global Search (No Filters)")

    # Capture and sanitize the menu selection.
    choice = input("\nSelect a firewall setting (1/2/3/4): ").strip()

    # Map the user's numeric choice to the corresponding metadata tag.
    filters = {
        "1": "official_record",
        "2": "market_sentiment",
        "3": "internal_policy",
        "4": None,  # No filter; global search
    }

    if choice not in filters:
        print("Invalid selection. Aborting.")
        return

    # Capture the actual search query.
    user_query = input("\nEnter your question: ").strip()

    if user_query:
        # Pass the query and the mapped filter to the retrieval function.
        filtered_query(user_query, filters[choice])
    else:
        print("Question cannot be empty.")


if __name__ == "__main__":
    main()
