"""
Live Market Data Retrieval Tool.

This module provides real-time equity pricing and basic valuation metrics
(like P/E ratios) using the Yahoo Finance API. It is designed to be bound
as a callable tool for the LangGraph Analyst Agent, allowing the LLM to
pull live market data to support its strategic recommendations.
"""

import yfinance as yf
from typing import List, Dict, Any, Union

# ==========================================
# Agent Tool Definition
# ==========================================


def get_stock_prices(tickers: List[str]) -> Dict[str, Dict[str, Union[float, str]]]:
    """
    Retrieves current market prices and trailing P/E ratios for a list of tickers.

    This function iterates through a provided list of stock ticker symbols,
    pings the Yahoo Finance API for their most recent metadata payload, and
    extracts key pricing and valuation metrics. It is designed to be fault-tolerant,
    catching and recording ticker-specific errors without halting the broader execution.

    Parameters
    ----------
    tickers : List[str]
        A list of standard financial ticker symbols (e.g., ['AAPL', 'MSFT', 'RELIANCE.NS']).

    Returns
    -------
    Dict[str, Dict[str, Union[float, str]]]
        A nested dictionary where the top-level keys are the uppercase ticker symbols.
        The inner dictionary contains the financial metrics or an error message if
        the fetch failed.
        Format: `{'AAPL': {'current_price': 150.50, 'pe_ratio': 25.4}}`

    Notes
    -----
    - **API Instability**: The `yfinance` library relies on web scraping Yahoo Finance's
      backend APIs, which frequently change. The `.info` dictionary keys can be
      inconsistent depending on the asset class (e.g., ETFs vs. common stock).
    - **Fallback Logic**: To combat API inconsistencies, the script attempts to extract
      `currentPrice` first, falling back to `regularMarketPrice` if the former is missing.
    - **Agentic Usage**: Returning a dictionary (which LangGraph later dumps to JSON)
      is optimal for LLM consumption, as models parse structured key-value pairs
      much more reliably than raw text strings.
    """
    # Initialize the payload dictionary that will be returned to the LangGraph node.
    results: Dict[str, Dict[str, Any]] = {}

    for ticker in tickers:
        try:
            # Instantiate the Ticker object. This does not make a network call yet.
            stock = yf.Ticker(ticker)

            # .info triggers the actual HTTP request to Yahoo Finance.
            # Warning: This can be a bottleneck if processing dozens of tickers synchronously.
            info = stock.info

            # Extract pricing. ETFs often use 'regularMarketPrice' while stocks use 'currentPrice'.
            # If both are missing, it defaults to None safely via the .get() method.
            current_price = info.get("currentPrice", info.get("regularMarketPrice"))

            # Extract valuation. 'trailingPE' represents the Price-to-Earnings ratio
            # based on the last 12 months. Default to "N/A" for assets without earnings (e.g., Crypto, some ETFs).
            pe_ratio = info.get("trailingPE", "N/A")

            # Store the successfully parsed data, coercing the ticker to uppercase for consistency.
            results[ticker.upper()] = {
                "current_price": current_price,
                "pe_ratio": pe_ratio,
            }

        except Exception as e:
            # Catch arbitrary exceptions (e.g., HTTP 404s for invalid tickers, rate limits).
            # Instead of crashing, we pass the error back to the LLM so it can
            # inform the user that the specific ticker data was unavailable.
            results[ticker.upper()] = {"error": str(e)}

    return results
