"""
Institutional PDF Ingestion Module.

This script serves as the direct document retrieval component for the broader
financial research and strategy agent. It systematically downloads high-signal
macroeconomic reports (e.g., World Bank updates, Government Economic Surveys)
by interacting directly with the hosting servers. The retrieved raw PDFs are
staged locally, preparing them for subsequent text extraction, semantic chunking,
and vector database ingestion.
"""

import os
import requests
import time
import json

# ==========================================
# Configuration & Path Management
# ==========================================

# Resolve the absolute path of the directory two levels up from this script.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Define the target directory for the raw, unparsed PDF files.
PDF_DIR = os.path.join(BASE_DIR, "data", "raw_documents")

# Safely create the staging directory if it does not already exist.
os.makedirs(PDF_DIR, exist_ok=True)

# Path to the external configuration file containing the PDF URLs
CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "pdf_config.json"
)

# Load target PDF sources from the external JSON file.
try:
    with open(CONFIG_PATH, "r", encoding="utf-8") as config_file:
        PDF_SOURCES = json.load(config_file)
except FileNotFoundError:
    print(f"Error: Configuration file not found at {CONFIG_PATH}")
    print("Please ensure 'pdf_config.json' exists in the script directory.")
    PDF_SOURCES = {}
except json.JSONDecodeError:
    print(f"Error: 'pdf_config.json' is not a valid JSON file.")
    PDF_SOURCES = {}


def download_pdf(name: str, url: str) -> None:
    """
    Downloads a PDF file via a direct HTTP GET request and streams it to disk.

    This function utilizes a chunked streaming approach to avoid loading
    massive PDF files entirely into RAM. It also implements a standard
    browser User-Agent header to bypass basic automated scraping blocks
    often employed by institutional servers.

    Parameters
    ----------
    name : str
        The internal designation for the document, used to generate the local filename.
    url : str
        The direct HTTP/HTTPS endpoint pointing to the raw PDF file.

    Returns
    -------
    None
        This function performs disk I/O and network operations; it does not return a value.

    Raises
    ------
    requests.exceptions.RequestException
        Raised if the HTTP request fails due to connection errors, timeouts,
        or bad HTTP status codes (e.g., 404, 500).

    Notes
    -----
    - **Memory Management**: Uses `response.iter_content(chunk_size=8192)` to
      write the file to disk in 8KB blocks. This ensures stable memory usage
      regardless of the target document's size.
    - **Header Spoofing**: The `User-Agent` string mimics a standard macOS browser
      to prevent the requests from being flagged and rejected by WAFs
      (Web Application Firewalls).
    """
    print(f"Downloading {name}...")

    # Impersonate a standard web browser to bypass rudimentary bot-protection.
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    file_path = os.path.join(PDF_DIR, f"{name}.pdf")

    try:
        # Initiate the request. `stream=True` defers downloading the response body.
        # Timeout set to 20 seconds to prevent the script from hanging on dead endpoints.
        response = requests.get(url, headers=headers, stream=True, timeout=20)

        # Validate the HTTP status code. Raises HTTPError if the request was unsuccessful.
        response.raise_for_status()

        # Open the target file in Write-Binary ("wb") mode.
        with open(file_path, "wb") as f:
            # Iterate over the incoming byte stream in 8KB chunks and write to disk.
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        print(f"  ✓ Successfully saved to {file_path}")

    except requests.exceptions.RequestException as e:
        # Catch explicit network/HTTP errors rather than a broad Exception,
        # ensuring we don't accidentally swallow local system errors.
        print(f"  ❌ Failed to download {name}: {e}")


def main() -> None:
    """
    Main execution block for the PDF Ingestion script.

    Iterates through the configured registry of PDF sources, triggering
    the download process for each, and enforces rate-limiting to maintain
    server etiquette.

    Notes
    -----
    - **Rate Limiting**: A forced `time.sleep(2)` is implemented between
      downloads. This "politeness delay" prevents our IP from being
      rate-limited or blacklisted by institutional servers.
    """
    print("--- Starting High-Signal PDF Fetcher ---")

    if not PDF_SOURCES:
        print("No PDF sources to process. Exiting.")
        return

    for name, url in PDF_SOURCES.items():
        download_pdf(name, url)

        # Politeness delay: Pause execution for 2 seconds to avoid overwhelming target servers.
        time.sleep(2)

    print("\n[Complete] High-quality documents are ready for ingestion.")


if __name__ == "__main__":
    main()
