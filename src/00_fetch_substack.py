"""
Market Sentiment Ingestion Module.

This script retrieves, parses, and cleans RSS feeds from selected high-signal
financial Substacks and newsletters. It converts the HTML feed content into
clean Markdown files, making the unstructured text suitable for downstream
Natural Language Processing (NLP) tasks, such as ingestion into vector
databases for automated financial research pipelines.
"""

import feedparser
from bs4 import BeautifulSoup
import os
import json
from datetime import datetime

# ==========================================
# Configuration & Path Management
# ==========================================

# Resolve the absolute path of the directory two levels up from this script.
# This ensures the script can be run from any working directory without breaking paths.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Define the target directory for the cleaned Markdown outputs.
MD_DIR = os.path.join(BASE_DIR, "data", "processed_data")

# Safely create the directory structure if it does not already exist.
os.makedirs(MD_DIR, exist_ok=True)

# Path to the external configuration file containing the RSS feeds
CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "feeds_config.json"
)

# Load target RSS feeds from the external JSON file.
try:
    with open(CONFIG_PATH, "r", encoding="utf-8") as config_file:
        SUBSTACK_FEEDS = json.load(config_file)
except FileNotFoundError:
    print(f"Error: Configuration file not found at {CONFIG_PATH}")
    print("Please ensure 'feeds_config.json' exists in the script directory.")
    # Exit gracefully if config is missing
    SUBSTACK_FEEDS = {}
except json.JSONDecodeError:
    print(f"Error: 'feeds_config.json' is not a valid JSON file.")
    SUBSTACK_FEEDS = {}


def clean_html(html_content: str) -> str:
    """
    Strips HTML tags from raw feed content to extract readable plain text.

    This function utilizes BeautifulSoup to parse the DOM tree and extract
    all text nodes. It replaces structural HTML blocks with double newlines
    to maintain paragraph separation in the resulting Markdown.

    Parameters
    ----------
    html_content : str
        The raw, unparsed HTML string extracted from the RSS feed entry.

    Returns
    -------
    str
        A sanitized string containing only the visible text, with block-level
        HTML elements separated by double newlines (`\\n\\n`).
    """
    # Initialize the parser. 'html.parser' is built into Python's standard library.
    soup = BeautifulSoup(html_content, "html.parser")

    # Extract text, forcing double newlines between elements (like <p> or <br> tags)
    # and stripping leading/trailing whitespace from the extracted blocks.
    return soup.get_text(separator="\n\n", strip=True)


def fetch_substack_sentiment(name: str, url: str) -> None:
    """
    Fetches, cleans, and saves the latest articles from a given RSS feed.

    This function pulls the RSS feed, extracts the top 3 most recent entries,
    attempts to bypass standard paywall/summary truncations using a character
    length heuristic, and writes the qualifying articles to disk as Markdown files.

    Parameters
    ----------
    name : str
        The designated name of the publication (used for metadata and file naming).
    url : str
        The valid RSS feed URL for the publication.

    Returns
    -------
    None
        This function performs disk I/O operations and does not return a value.

    Notes
    -----
    - **Heuristic Filtering**: Articles with a cleaned character count of less
      than 300 are assumed to be paywalled previews or link-stubs and are skipped.
    - **Fallback Logic**: Different RSS engines structure their payloads differently.
      The function attempts to read the `content` key first, falling back to
      the `summary` key if the former is unavailable.
    """
    print(f"Fetching latest analyst opinions from {name}...")

    # Parse the remote RSS feed into a local dictionary-like object.
    feed = feedparser.parse(url)

    # Restrict processing to the 3 most recent publications to limit data bloat.
    for i, entry in enumerate(feed.entries[:3]):
        title = entry.title

        # Extract publication date. Fallback to current system date if missing.
        published = entry.get("published", datetime.now().strftime("%Y-%m-%d"))

        # RSS structure handling: Try to extract the full HTML content.
        # If 'content' doesn't exist, construct a mock list containing the 'summary'.
        content_html = entry.get("content", [{"value": entry.get("summary", "")}])[0][
            "value"
        ]

        # Pass the raw HTML to our cleaning utility.
        clean_text = clean_html(content_html)

        # Quality Control: Heuristic check to filter out paywalled teaser texts.
        # 300 characters is roughly 50 words.
        if len(clean_text) < 300:
            print(f"  -> Skipping '{title[:30]}...' (Too short/Paywalled)")
            continue

        # Construct the Markdown payload with a YAML-style header for metadata tracking.
        md_content = (
            f"# {title}\n"
            f"**Source:** {name} (Substack)\n"
            f"**Date:** {published}\n"
            f"**Category:** Market Sentiment\n\n"
            f"---\n\n"
            f"{clean_text}"
        )

        # Sanitize the article title to create an OS-safe filename.
        # 1. Keep only alphanumeric characters and spaces.
        # 2. Strip trailing whitespace.
        # 3. Replace internal spaces with underscores.
        safe_title = (
            "".join([c for c in title if c.isalnum() or c == " "])
            .rstrip()
            .replace(" ", "_")
        )

        # Limit the title component of the filename to 25 chars to prevent OS path length limits.
        filename = f"Sentiment_Substack_{name}_{safe_title[:25]}.md"
        filepath = os.path.join(MD_DIR, filename)

        # Write the final payload to the target directory.
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(md_content)

        print(f"  ✓ Saved: {filename}")


def main() -> None:
    """
    Main execution block for the Market Sentiment Fetcher.

    Iterates through the predefined dictionary of Substack feeds, invoking
    the extraction and formatting logic for each endpoint.
    """
    print("--- Starting Market Sentiment Fetcher ---")

    if not SUBSTACK_FEEDS:
        print("No feeds to process. Exiting.")
        return

    for name, url in SUBSTACK_FEEDS.items():
        fetch_substack_sentiment(name, url)

    print("\n[Complete] Subjective market data successfully extracted.")


# Standard boilerplate to ensure main() only runs when script is executed directly.
if __name__ == "__main__":
    main()
