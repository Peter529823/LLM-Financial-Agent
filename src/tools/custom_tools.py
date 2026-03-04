from langchain.tools import tool
from typing import Optional
from tools.polygon_fetcher import get_fundamentals
from tools.sec_edgar_fetcher import get_recent_filings, get_risk_factors

@tool
def calculator(expression: str) -> str:
    """Useful for when you need to answer questions about math. 
    Accepts a mathematical expression as a string and returns the result."""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error evaluating expression: {str(e)}"

@tool
def search_engine(query: str, domain: Optional[str] = None) -> str:
    """Useful for when you need to answer questions about current events or specific topics.
    This is a mock search engine for demonstration purposes."""
    # In a real scenario, this would call Tavily, Google, etc.
    return f"Mock search results for '{query}'" + (f" in domain '{domain}'" if domain else "")

def get_tools():
    """Return a list of available tools."""
    return [calculator, search_engine, get_fundamentals, get_risk_factors, get_recent_filings]
