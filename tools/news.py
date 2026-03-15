"""
Live News Retrieval Tool.

This module provides a direct integration with the Tavily Search API,
acting as a real-time, LLM-optimized search engine for the LangGraph
Analyst Agent. It specifically targets current news events to enrich
the agent's strategic recommendations with up-to-the-minute context
that the static vector database cannot provide.
"""

import os
from typing import List

from tavily import TavilyClient

# ==========================================
# Agent Tool Definition
# ==========================================


def get_latest_news(query: str) -> List[str]:
    """
    Executes an LLM-optimized web search to retrieve the latest news summaries.

    This function initializes a Tavily client using an environment-injected
    API key. It restricts the search topic strictly to "news" and enforces
    a shallow, fast search depth to minimize latency during the agent's
    reasoning loop.

    Parameters
    ----------
    query : str
        The natural language search query formulated by the agent (e.g.,
        "Apple latest acquisition rumors" or "Federal Reserve rate hike").

    Returns
    -------
    List[str]
        A list of formatted string snippets, where each snippet contains the
        title and a concise summary of a relevant news article. If the search
        fails or the API key is missing, it returns a list containing a single
        error message string so the LLM can process the failure gracefully.

    Notes
    -----
    - **API Key Dependency**: Requires the `TAVILY_API_KEY` environment variable
      to be set prior to execution.
    - **Agentic Error Handling**: Similar to the stock price tool, network or
      authentication errors are caught and returned as text payloads. This prevents
      a transient API timeout from crashing the entire LangGraph orchestration.
    - **Topic Optimization**: Setting `topic="news"` tells Tavily's backend to
      prioritize recent journalistic sources over general web pages or wikis.
    """
    # 1. Credential Management
    # Always pull secrets from the environment dynamically.
    api_key = os.getenv("TAVILY_API_KEY")

    # Fail gracefully if the environment isn't configured, returning a string
    # so the LLM knows exactly why it can't fetch the news right now.
    if not api_key:
        return ["Error: TAVILY_API_KEY environment variable not set. Please export it."]

    try:
        # 2. Client Initialization
        client = TavilyClient(api_key=api_key)

        # 3. Execute the Search
        # search_depth="basic": Prioritizes speed over deep HTML scraping.
        # topic="news": Filters results to recent events and articles.
        # max_results=3: Keeps the context window small and focused to save tokens.
        response = client.search(
            query=query, search_depth="basic", topic="news", max_results=3
        )

        results: List[str] = []

        # 4. Parse the Payload
        # The Tavily API returns a dictionary containing a 'results' list.
        # We extract the title and content, merging them into a single, clean string
        # to make it highly readable for the LLM.
        for item in response.get("results", []):
            snippet = f"Title: {item['title']} | Summary: {item['content']}"
            results.append(snippet)

        # Handle the edge case where the API succeeds but finds no relevant articles.
        if not results:
            return ["No recent news found for this query."]

        return results

    except Exception as e:
        # Catch broad exceptions (e.g., Tavily API downtime, rate limits)
        # and pass the error back as a string for the agent to read and report.
        return [f"Error fetching news from Tavily: {str(e)}"]
