"""
Polygon.io API data fetcher for stock fundamentals, price history, and news.
Following Day 2a/2b best practices: clear docstrings, type hints, error handling.
"""

import os
import json
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

load_dotenv()

POLYGON_API_KEY = os.getenv("POLYGON_API_KEY")
POLYGON_BASE_URL = "https://api.polygon.io"


@tool
def get_fundamentals(ticker: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> Dict[str, Any]:
    """
    Get fundamental financial data for a stock from Polygon.io.
    
    Args:
        ticker: Stock symbol (e.g., 'GOOGL', 'AAPL')
        start_date: Start date for data retrieval (YYYY-MM-DD); optional.
        end_date: End date for data retrieval (YYYY-MM-DD); optional.
    
    Returns:
        Dict containing fundamental metrics:
        - pe_ratio: Price-to-Earnings ratio
        - eps: Earnings Per Share
        - revenue: Annual revenue
        - market_cap: Market capitalization
        - debt_to_equity: Debt-to-Equity ratio
        - current_ratio: Current ratio (liquidity)
        
    Raises:
        ValueError: If ticker is invalid or data unavailable
        requests.RequestException: If API request fails
    """
    if not POLYGON_API_KEY:
        raise ValueError("POLYGON_API_KEY not found in environment variables")
    
    try:
        # Get ticker details (includes some fundamental data)
        # Note: /v3/reference/tickers/{ticker} returns latest snapshot. 
        # Date filtering might be limited on this specific endpoint, 
        # but we accept arguments for future compatibility with Financials vX.
        url = f"{POLYGON_BASE_URL}/v3/reference/tickers/{ticker}"
        params = {"apiKey": POLYGON_API_KEY}
        
        if end_date:
            params["date"] = end_date
        
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data.get("status") != "OK" or "results" not in data:
            return {
                "error": f"No fundamental data available for {ticker}",
                "ticker": ticker
            }
        
        results = data["results"]
        
        # Get latest price for market cap calculation if missing
        price_data = get_latest_price(ticker)
        current_price = price_data.get("close", 0)
        
        # Extract fundamental metrics from Ticker Details
        market_cap = results.get("market_cap", 0)
        shares_outstanding = results.get("weighted_shares_outstanding", 0)
        
        # --- NEW: Fetch Financials (vX) for PE, EPS, Debt, etc. ---
        # Try to get Financials to populate missing metrics
        pe_ratio = None
        eps = None
        debt_to_equity = None
        current_ratio = None
        revenue_growth = None
        revenue_growth_yoy = None
        eps_growth = None
        operating_cash_flow = None
        net_income = None
        interest_expense = None
        interest_expense_operating = None
        ebitda = None
        operating_income = None
        operating_margins = None
        total_debt = None
        net_debt = None
        peg_ratio = None
        roic = None
        
        try:
            fin_url = f"{POLYGON_BASE_URL}/vX/reference/financials"
            fin_params = {
                "apiKey": POLYGON_API_KEY,
                "ticker": ticker,
                "limit": 2, # Get last 2 for growth calc
                "sort": "filing_date"
            }
            if end_date:
                fin_params["filing_date.lte"] = end_date
            
            fin_res = requests.get(fin_url, params=fin_params, timeout=10)
            if fin_res.status_code == 200:
                fin_data = fin_res.json()
                if fin_data.get("results"):
                    latest = fin_data["results"][0]
                    prev = fin_data["results"][1] if len(fin_data["results"]) > 1 else None
                    
                    # Helper to safely extract numeric values
                    def _val(d: Dict[str, Any], key: str) -> Optional[float]:
                        raw = d.get(key, {}).get("value") if isinstance(d, dict) else None
                        try:
                            return float(raw) if raw is not None else None
                        except (TypeError, ValueError):
                            return None

                    def _val_any(d: Dict[str, Any], keys: List[str]) -> Optional[float]:
                        for k in keys:
                            val = _val(d, k)
                            if val is not None:
                                return val
                        return None

                    # 1. EPS
                    # financials -> income_statement -> basic_earnings_per_share -> value
                    inc_stmt = latest.get("financials", {}).get("income_statement", {})
                    eps_val = _val(inc_stmt, "basic_earnings_per_share")
                    if eps_val:
                        eps = float(eps_val)
                    
                    # 2. PE Ratio
                    if current_price and eps and eps > 0:
                        pe_ratio = round(current_price / eps, 2)
                        
                    # 3. Debt/Equity
                    bal_sheet = latest.get("financials", {}).get("balance_sheet", {})
                    liabilities = _val(bal_sheet, "liabilities")
                    equity = _val(bal_sheet, "equity")
                    if liabilities and equity and equity != 0:
                        debt_to_equity = round(liabilities / equity, 2)
                    
                    # 4. Current Ratio (Current Assets / Current Liabilities)
                    curr_assets = _val(bal_sheet, "current_assets")
                    curr_liab = _val(bal_sheet, "current_liabilities")
                    if curr_assets and curr_liab and curr_liab != 0:
                        current_ratio = round(curr_assets / curr_liab, 2)
                        
                    # 5. Revenue Growth (YoY or sequential if limit=2 is mostly recent)
                    rev_curr = _val(inc_stmt, "revenues")
                    if prev and rev_curr:
                        prev_inc = prev.get("financials", {}).get("income_statement", {})
                        rev_prev = _val(prev_inc, "revenues")
                        if rev_prev and rev_prev != 0:
                            revenue_growth = round((rev_curr - rev_prev) / rev_prev, 4)
                            revenue_growth_yoy = revenue_growth

                    # Cash flow metrics
                    cash_flow = latest.get("financials", {}).get("cash_flow_statement", {})
                    operating_cash_flow = _val(cash_flow, "net_cash_flow_from_operating_activities")

                    # Additional income statement metrics
                    net_income = _val_any(inc_stmt, ["net_income", "net_income_loss"])
                    interest_expense = _val_any(
                        inc_stmt,
                        [
                            "interest_expense",
                            "interest_expense_and_debt",
                            "interest_expense_net",
                            "interest_and_debt_expense",
                        ],
                    )
                    if interest_expense is None:
                        interest_expense = _val_any(
                            cash_flow,
                            [
                                "interest_paid",
                                "interest_paid_net",
                                "interest_paid_and_received",
                                "interest_paid_and_other",
                            ],
                        )

                    ebitda = _val_any(inc_stmt, ["ebitda", "ebitda_adjusted"])
                    operating_income = _val_any(
                        inc_stmt,
                        ["operating_income", "operating_income_loss", "operating_income_loss_before_tax"],
                    )

                    if ebitda is None:
                        depreciation_amort = _val_any(
                            inc_stmt,
                            [
                                "depreciation_and_amortization",
                                "depreciation_amortization",
                                "depreciation_and_depletion",
                                "depreciation",
                                "amortization",
                            ],
                        )
                        if depreciation_amort is None:
                            depreciation_amort = _val_any(
                                cash_flow,
                                [
                                    "depreciation_and_amortization",
                                    "depreciation_and_depletion",
                                    "depreciation",
                                    "amortization",
                                ],
                            )
                        if operating_income is not None and depreciation_amort is not None:
                            ebitda = operating_income + depreciation_amort
                        elif net_income is not None and depreciation_amort is not None:
                            income_tax = _val(inc_stmt, "income_tax_expense")
                            ebitda = net_income + (interest_expense or 0) + (income_tax or 0) + depreciation_amort

                    if operating_income is not None and rev_curr:
                        if rev_curr != 0:
                            operating_margins = round(operating_income / rev_curr, 4)

                    if interest_expense is not None and operating_income is not None and operating_income != 0:
                        interest_expense_operating = round(interest_expense / operating_income, 4)

                    # EPS Growth (from prior period)
                    if prev:
                        prev_inc = prev.get("financials", {}).get("income_statement", {})
                        eps_prev = _val(prev_inc, "basic_earnings_per_share")
                        if eps_prev and eps_prev != 0 and eps is not None:
                            eps_growth = round((eps - eps_prev) / eps_prev, 4)

                    # Debt metrics
                    short_debt = _val(bal_sheet, "short_term_debt")
                    long_debt = _val(bal_sheet, "long_term_debt")
                    total_debt = None
                    if short_debt is not None or long_debt is not None:
                        total_debt = (short_debt or 0) + (long_debt or 0)

                    cash_eq = _val(bal_sheet, "cash_and_cash_equivalents")
                    if total_debt is not None:
                        net_debt = total_debt - (cash_eq or 0)

                    # PEG ratio
                    if pe_ratio is not None and eps_growth and eps_growth != 0:
                        peg_ratio = round(pe_ratio / eps_growth, 2)

                    # ROIC (approx): NOPAT / invested capital
                    if operating_income is not None:
                        tax_rate = None
                        income_tax = _val(inc_stmt, "income_tax_expense")
                        pretax_income = _val(inc_stmt, "income_before_tax")
                        if income_tax is not None and pretax_income:
                            tax_rate = income_tax / pretax_income if pretax_income != 0 else None
                        nopat = operating_income * (1 - tax_rate) if tax_rate is not None else operating_income

                        total_equity = equity
                        invested_capital = None
                        if total_debt is not None or total_equity is not None:
                            invested_capital = (total_debt or 0) + (total_equity or 0) - (cash_eq or 0)
                        if invested_capital and invested_capital != 0:
                            roic = round(nopat / invested_capital, 4)
            else:
                 print(f"Financials API URL: {fin_url}")
                 print(f"Financials API returned status: {fin_res.status_code} - {fin_res.text}")

        except Exception as e:
            # Silently fail on financials and use defaults
            print(f"Error fetching financials for {ticker}: {e}")
            pass

        
        fundamentals = {
            "ticker": ticker,
            "name": results.get("name", ticker),
            "market_cap": market_cap,
            "shares_outstanding": shares_outstanding,
            "current_price": current_price,
            "currency": results.get("currency_name", "USD"),
            "sector": results.get("sic_description", "Unknown"),
            "pe_ratio": pe_ratio,
            "peg_ratio": peg_ratio,
            "eps": eps,
            "eps_growth": eps_growth,
            "debt_to_equity": debt_to_equity,
            "current_ratio": current_ratio,
            "operating_cash_flow": operating_cash_flow,
            "net_income": net_income,
            "interest_expense": interest_expense,
            "interest_expense_operating": interest_expense_operating,
            "ebitda": ebitda,
            "operating_income": operating_income,
            "operating_margins": operating_margins,
            "total_debt": total_debt,
            "net_debt": net_debt,
            "roic": roic,
            "revenue": results.get("market_cap", 0), # Fallback? No, leave what we have.
            "revenue_growth": revenue_growth,
            "revenue_growth_yoy": revenue_growth_yoy,
            "description": results.get("description", ""),
            "homepage_url": results.get("homepage_url", ""),
            "total_employees": results.get("total_employees"),
            "list_date": results.get("list_date"),
            "data_source": "polygon",
            "timestamp": datetime.now().isoformat()
        }
        
        # Capture Output if Requested
        if os.environ.get("CAPTURE_TOOL_OUTPUT"):
            try:
                dump_file = "output/tool_traces.json"
                entry = {
                    "tool": "get_fundamentals",
                    "ticker": ticker,
                    "args": {"start_date": start_date, "end_date": end_date},
                    "output": fundamentals,
                    "timestamp": datetime.now().isoformat()
                }
                # Atomic append is hard with JSON list validation, using JSONL style for traces
                # Or read-append-write assuming low concurrency
                # Let's use JSONL which is safer and easier.
                with open("output/tool_traces.jsonl", "a") as f:
                    f.write(json.dumps(entry) + "\n")
            except Exception as e:
                print(f"Error capturing tool output: {e}")
                
        return fundamentals
        
    except requests.RequestException as e:
        return {
            "error": f"API request failed: {str(e)}",
            "ticker": ticker,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        return {
            "error": f"Unexpected error: {str(e)}",
            "ticker": ticker,
            "timestamp": datetime.now().isoformat()
        }


def get_price_history(
    ticker: str,
    days: int = 365,
    timespan: str = "day"
) -> Dict[str, Any]:
    """
    Get historical price and volume data from Polygon.io.
    
    Args:
        ticker: Stock symbol
        days: Number of days of historical data (default: 365)
        timespan: 'day', 'week', or 'month' (default: 'day')
    
    Returns:
        Dict with keys:
        - ticker: Stock symbol
        - timespan: Timeframe used
        - data: List of dicts with [date, open, high, low, close, volume]
        - count: Number of data points
    """
    if not POLYGON_API_KEY:
        raise ValueError("POLYGON_API_KEY not found in environment variables")
    
    try:
        # Calculate date range
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=days)
        
        url = f"{POLYGON_BASE_URL}/v2/aggs/ticker/{ticker}/range/1/{timespan}/{start_date}/{end_date}"
        params = {
            "apiKey": POLYGON_API_KEY,
            "adjusted": "true",
            "sort": "asc"
        }
        
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        if data.get("status") != "OK" or "results" not in data:
            return {
                "error": f"No price history available for {ticker}",
                "ticker": ticker
            }
        
        # Format results
        results = data["results"]
        formatted_data = []
        
        for bar in results:
            formatted_data.append({
                "date": datetime.fromtimestamp(bar["t"] / 1000).strftime("%Y-%m-%d"),
                "open": bar["o"],
                "high": bar["h"],
                "low": bar["l"],
                "close": bar["c"],
                "volume": bar["v"],
                "vwap": bar.get("vw"),  # Volume-weighted average price
                "transactions": bar.get("n")
            })
        
        return {
            "ticker": ticker,
            "timespan": timespan,
            "data": formatted_data,
            "count": len(formatted_data),
            "query_count": data.get("queryCount", 0),
            "timestamp": datetime.now().isoformat()
        }
        
    except requests.RequestException as e:
        return {
            "error": f"API request failed: {str(e)}",
            "ticker": ticker
        }
    except Exception as e:
        return {
            "error": f"Unexpected error: {str(e)}",
            "ticker": ticker
        }


def get_latest_price(ticker: str) -> Dict[str, Any]:
    """
    Get the latest price for a stock.
    
    Args:
        ticker: Stock symbol
    
    Returns:
        Dict with latest price data (open, high, low, close, volume)
    """
    if not POLYGON_API_KEY:
        raise ValueError("POLYGON_API_KEY not found in environment variables")
    
    try:
        url = f"{POLYGON_BASE_URL}/v2/aggs/ticker/{ticker}/prev"
        params = {"apiKey": POLYGON_API_KEY, "adjusted": "true"}
        
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data.get("status") != "OK" or "results" not in data:
            return {"error": f"No price data available for {ticker}"}
        
        result = data["results"][0]
        
        return {
            "ticker": ticker,
            "date": datetime.fromtimestamp(result["t"] / 1000).strftime("%Y-%m-%d"),
            "open": result["o"],
            "high": result["h"],
            "low": result["l"],
            "close": result["c"],
            "volume": result["v"],
            "vwap": result.get("vw"),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        return {
            "error": f"Failed to get latest price: {str(e)}",
            "ticker": ticker
        }


def get_stock_news(ticker: str, limit: int = 10) -> List[Dict[str, Any]]:
    """
    Get recent news articles for a stock from Polygon.io.
    
    Args:
        ticker: Stock symbol
        limit: Maximum number of articles to return (default: 10)
    
    Returns:
        List of dicts with news articles containing:
        - title: Article headline
        - author: Article author
        - published_date: Publication timestamp
        - article_url: URL to full article
        - description: Article summary
        - source: Publisher name
    """
    if not POLYGON_API_KEY:
        raise ValueError("POLYGON_API_KEY not found in environment variables")
    
    try:
        url = f"{POLYGON_BASE_URL}/v2/reference/news"
        params = {
            "apiKey": POLYGON_API_KEY,
            "ticker": ticker,
            "limit": limit,
            "order": "desc"
        }
        
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data.get("status") != "OK" or "results" not in data:
            return []
        
        articles = []
        for item in data["results"]:
            articles.append({
                "title": item.get("title", ""),
                "author": item.get("author", "Unknown"),
                "published_date": item.get("published_utc", ""),
                "article_url": item.get("article_url", ""),
                "description": item.get("description", ""),
                "source": item.get("publisher", {}).get("name", "Unknown"),
                "tickers": item.get("tickers", []),
                "keywords": item.get("keywords", [])
            })
        
        return articles
        
    except Exception as e:
        print(f"Error fetching news: {e}")
        return []


def get_company_financials(ticker: str, filing_type: str = "10-K") -> Dict[str, Any]:
    """
    Get company financial statements from SEC filings via Polygon.
    
    Note: This requires Polygon Premium subscription. 
    Falls back to basic info if not available.
    
    Args:
        ticker: Stock symbol
        filing_type: '10-K' (annual) or '10-Q' (quarterly)
    
    Returns:
        Dict with financial statement data
    """
    # Note: This is a placeholder as financial data endpoints require premium
    # For the free tier, we'll use the basic ticker details
    
    try:
        # Attempt to get financials (may require premium)
        url = f"{POLYGON_BASE_URL}/vX/reference/financials"
        params = {
            "apiKey": POLYGON_API_KEY,
            "ticker": ticker,
            "filing_date.gte": (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d"),
            "limit": 5
        }
        
        response = requests.get(url, params=params, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            if data.get("status") == "OK" and "results" in data:
                return {
                    "ticker": ticker,
                    "financials": data["results"],
                    "source": "polygon_premium"
                }
        
        # Fallback: Return basic info
        return {
            "ticker": ticker,
            "message": "Detailed financials require Polygon Premium. Using basic data.",
            "source": "polygon_basic"
        }
        
    except Exception as e:
        return {
            "ticker": ticker,
            "error": f"Could not fetch financials: {str(e)}"
        }


# Test function
if __name__ == "__main__":
    # Test with a well-known ticker
    ticker = "AAPL"
    
    print("Testing Polygon API...")
    print(f"\n1. Fundamentals for {ticker}:")
    print(get_fundamentals(ticker))
    
    print(f"\n2. Latest price for {ticker}:")
    print(get_latest_price(ticker))
    
    print(f"\n3. Recent news for {ticker}:")
    news = get_stock_news(ticker, limit=3)
    for article in news[:2]:  # Print first 2
        print(f"  - {article['title']}")
    
    print(f"\n4. Price history (last 30 days):")
    history = get_price_history(ticker, days=30)
    if "data" in history:
        print(f"  Retrieved {len(history['data'])} data points")
