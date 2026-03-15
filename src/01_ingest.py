"""
Knowledge Base Ingestion and Vectorization Engine.

This module acts as the core ETL (Extract, Transform, Load) pipeline for the
Financial Research & Strategy Agent. It reads raw PDFs, text files, Word documents,
and processed Markdown files from the local filesystem. It applies a hierarchical
metadata taxonomy, chunks the text to preserve financial context, and embeds
the data into a persistent ChromaDB vector store.
"""

import os
import shutil
from typing import List, Any
from fpdf import FPDF  # For auto-converting text/docx documents to PDF
from docx import Document  # For parsing Microsoft Word documents

from langchain_community.document_loaders import (
    PyPDFDirectoryLoader,
    DirectoryLoader,
    UnstructuredMarkdownLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ==========================================
# Configuration & Path Management
# ==========================================

# Resolve base directories dynamically to support execution from any working directory.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_DIR = os.path.join(BASE_DIR, "data", "raw_documents")
MD_DIR = os.path.join(BASE_DIR, "data", "processed_data")

# Target directory where the ChromaDB SQLite files will be persistently stored.
CHROMA_PATH = os.path.join(BASE_DIR, "vector_store")


def clear_database() -> None:
    """
    Purges the existing Chroma vector database from the filesystem.

    This function is critical for performing a clean ingestion when the
    embedding model changes, or when the existing vector space becomes
    corrupted or heavily polluted with obsolete documents.
    """
    if os.path.exists(CHROMA_PATH):
        print(f"Cleaning up old database at {CHROMA_PATH}...")
        shutil.rmtree(CHROMA_PATH)


def preprocess_raw_documents(directory: str) -> None:
    """
    Scans the raw documents directory and converts non-PDF text/word files to PDF.

    This ensures a uniform data ingestion pipeline where `PyPDFDirectoryLoader`
    can process all files without requiring multiple specialized Langchain loaders.
    It currently converts `.txt` and `.docx` files, removing the originals to prevent bloat.

    Parameters
    ----------
    directory : str
        The absolute path to the directory containing raw documents.
    """
    print(f"Scanning {directory} for non-PDF documents to convert...")

    if not os.path.exists(directory):
        return

    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)

        # Skip subdirectories or files that are already PDFs
        if os.path.isdir(filepath) or filename.lower().endswith(".pdf"):
            continue

        # ---------------------------------------------------------
        # Handle Standard Text Files (.txt)
        # ---------------------------------------------------------
        if filename.lower().endswith(".txt"):
            pdf_filename = f"{os.path.splitext(filename)[0]}.pdf"
            pdf_filepath = os.path.join(directory, pdf_filename)

            print(f"  -> Converting {filename} to PDF...")
            try:
                pdf = FPDF()
                pdf.add_page()
                pdf.set_font("Arial", size=11)

                with open(filepath, "r", encoding="utf-8") as f:
                    for line in f:
                        clean_text = line.encode("latin-1", "replace").decode("latin-1")
                        pdf.multi_cell(0, 5, text=clean_text)

                pdf.output(pdf_filepath)
                os.remove(filepath)
                print(f"  ✓ Converted and removed original: {filename}")

            except Exception as e:
                print(f"  ❌ Failed to convert {filename}: {e}")

        # ---------------------------------------------------------
        # Handle Microsoft Word Files (.docx)
        # ---------------------------------------------------------
        elif filename.lower().endswith(".docx"):
            pdf_filename = f"{os.path.splitext(filename)[0]}.pdf"
            pdf_filepath = os.path.join(directory, pdf_filename)

            print(f"  -> Converting {filename} to PDF...")
            try:
                doc = Document(filepath)

                pdf = FPDF()
                pdf.add_page()
                pdf.set_font("Arial", size=11)

                # Iterate through paragraphs to extract text
                for para in doc.paragraphs:
                    if para.text.strip():  # Skip empty lines
                        clean_text = para.text.encode("latin-1", "replace").decode(
                            "latin-1"
                        )
                        pdf.multi_cell(0, 5, text=clean_text)
                        pdf.ln()  # Add a line break after each paragraph to maintain formatting

                pdf.output(pdf_filepath)
                os.remove(filepath)
                print(f"  ✓ Converted and removed original: {filename}")

            except Exception as e:
                print(f"  ❌ Failed to convert {filename}: {e}")

        else:
            print(f"  -> Skipping {filename}: Unsupported format for auto-conversion.")


def load_documents() -> List[Any]:
    """
    Loads documents from disk and injects structured metadata for retrieval weighting.
    """
    print("Loading documents and applying metadata tags...")
    docs = []

    # ---------------------------------------------------------
    # Phase 0: Preprocess and Standardize Raw Documents
    # ---------------------------------------------------------
    if os.path.exists(PDF_DIR):
        preprocess_raw_documents(PDF_DIR)

    # ---------------------------------------------------------
    # Phase 1: Ingest "Ground Truth" Tier (Institutional PDFs)
    # ---------------------------------------------------------
    if os.path.exists(PDF_DIR) and os.listdir(PDF_DIR):
        pdf_loader = PyPDFDirectoryLoader(PDF_DIR)
        raw_pdfs = pdf_loader.load()

        for doc in raw_pdfs:
            fname = os.path.basename(doc.metadata.get("source", "")).lower()

            # Inject custom taxonomy. Added "risk" to ensure your framework gets tagged.
            if "policy" in fname or "risk" in fname:
                doc.metadata["doc_category"] = "internal_policy"
            else:
                doc.metadata["doc_category"] = "official_record"

            doc.metadata["priority"] = 1

        docs.extend(raw_pdfs)

    # ---------------------------------------------------------
    # Phase 2: Ingest "Market Sentiment" Tier (Substack MDs)
    # ---------------------------------------------------------
    if os.path.exists(MD_DIR) and os.listdir(MD_DIR):
        md_loader = DirectoryLoader(
            MD_DIR, glob="**/*.md", loader_cls=UnstructuredMarkdownLoader
        )
        raw_mds = md_loader.load()

        for doc in raw_mds:
            fname = os.path.basename(doc.metadata.get("source", "")).lower()

            if "sentiment" in fname:
                doc.metadata["doc_category"] = "market_sentiment"
                doc.metadata["priority"] = 2
            else:
                doc.metadata["doc_category"] = "scraped_data"
                doc.metadata["priority"] = 1

        docs.extend(raw_mds)

    return docs


def chunk_data(documents: List[Any]) -> List[Any]:
    """
    Splits large document objects into smaller, semantically meaningful chunks.
    """
    print(f"Splitting {len(documents)} document objects...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} distinct chunks with metadata.")

    return chunks


def save_to_chroma(chunks: List[Any], is_append: bool) -> None:
    """
    Embeds the text chunks and writes them to the persistent Chroma database.
    """
    print("Initializing embedding model (all-MiniLM-L6-v2)...")

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    action = "Appending to" if is_append else "Creating fresh"
    print(f"{action} vector store at {CHROMA_PATH}...")

    db = Chroma.from_documents(
        documents=chunks, embedding=embeddings, persist_directory=CHROMA_PATH
    )

    print(f"  ✓ Database successfully updated and saved.")


def main() -> None:
    """
    Primary execution loop for the Data Ingestion Engine CLI.
    """
    print("\n--- Data Ingestion Engine ---")
    print("1. Clear existing database and start fresh")
    print("2. Append new documents to existing database")

    choice = input("\nSelect an option (1/2): ").strip()
    is_append = False

    if choice == "1":
        clear_database()
    elif choice == "2":
        is_append = True
        if not os.path.exists(CHROMA_PATH):
            print("No existing database found. A new one will be created.")
            is_append = False
    else:
        print("Invalid selection. Aborting ingestion.")
        return

    docs = load_documents()

    if not docs:
        print("No documents found to ingest. Please check the data directories.")
        return

    chunks = chunk_data(docs)
    save_to_chroma(chunks, is_append)

    print("\n[Phase 1 Complete]: Knowledge base is now structured and indexed.")


if __name__ == "__main__":
    main()
