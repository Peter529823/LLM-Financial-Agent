
import pytest
from unittest.mock import MagicMock, patch
from langchain_core.messages import ToolMessage
from src.tools.polygon_fetcher import get_fundamentals
from src.tools.sec_edgar_fetcher import get_recent_filings

# Mock environment variables for testing
@pytest.fixture(autouse=True)
def mock_env(monkeypatch):
    monkeypatch.setenv("POLYGON_API_KEY", "test_key")

def test_polygon_get_fundamentals_tool_schema():
    """Test that the get_fundamentals tool has the correct schema."""
    assert get_fundamentals.name == "get_fundamentals"
    assert "fundamental" in get_fundamentals.description.lower()
    
    args = get_fundamentals.args
    assert "ticker" in args
    assert args["ticker"]["type"] == "string"

def test_sec_get_recent_filings_tool_schema():
    """Test that the get_recent_filings tool has the correct schema."""
    assert get_recent_filings.name == "get_recent_filings"
    assert "recent sec filings" in get_recent_filings.description.lower()
    
    args = get_recent_filings.args
    assert "ticker" in args
    assert "filing_type" in args

@patch("src.tools.polygon_fetcher.requests.get")
def test_polygon_get_fundamentals_execution(mock_get):
    """Test executing the Polygon tool with mocked API response."""
    # Mock positive response
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "status": "OK",
        "results": { # Correct structure based on polygon implementation
            "market_cap": 1000000,
            "weighted_shares_outstanding": 50000,
            "name": "Test Corp"
        }
    }
    mock_get.return_value = mock_response
    
    # We also need to mock get_latest_price which is called internally
    with patch("src.tools.polygon_fetcher.get_latest_price") as mock_price:
        mock_price.return_value = {"close": 150.0}
        
        result = get_fundamentals.invoke({"ticker": "TEST"})
        
        # Verify request called correctly
        mock_get.assert_called_once()
        args, kwargs = mock_get.call_args
        assert "TEST" in args[0]
        
        if "error" in result:
             pytest.fail(f"Tool returned error: {result['error']}")

        assert result["ticker"] == "TEST"
        assert result.get("market_cap") == 1000000
        assert result.get("current_price") == 150.0
        assert result.get("data_source") == "polygon"

@patch("src.tools.sec_edgar_fetcher.requests.get")
@patch("src.tools.sec_edgar_fetcher._get_cik_for_ticker")
def test_sec_get_recent_filings_execution(mock_cik, mock_get):
    """Test executing the SEC tool with mocked response."""
    mock_cik.return_value = "0000001234"
    
    mock_response = MagicMock()
    mock_response.status_code = 200
    # Mock XML response content
    mock_response.content = b"""
    <feed xmlns="http://www.w3.org/2005/Atom">
        <entry>
            <filing-date>2023-01-01</filing-date>
            <filing-href>http://sec.gov/doc</filing-href>
            <summary>10-K Filing</summary>
        </entry>
    </feed>
    """
    mock_get.return_value = mock_response
    
    result = get_recent_filings.invoke({"ticker": "TEST", "count": 1})
    
    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0]["filing_date"] == "2023-01-01"
    assert result[0]["ticker"] == "TEST"
