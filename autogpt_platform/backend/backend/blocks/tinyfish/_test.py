"""Shared fixtures for TinyFish block tests (shapes taken from live responses)."""

SEARCH_RESULT = {
    "position": 1,
    "site_name": "docs.tinyfish.ai",
    "title": "TinySearch Reference",
    "snippet": "Search the web and get structured results: titles, snippets, and URLs.",
    "url": "https://docs.tinyfish.ai/tinysearch/api/search",
}
SEARCH_RESPONSE = {
    "query": "tinyfish search api",
    "results": [SEARCH_RESULT],
    "total_results": 1,
    "page": 0,
}
FETCH_RESULT = {
    "url": "https://docs.tinyfish.ai/mcp-integration",
    "final_url": "https://docs.tinyfish.ai/mcp-integration",
    "title": "MCP Integration - TinyFish",
    "description": "Connect TinyFish to any MCP-compatible AI assistant",
    "language": "en",
    "text": "# MCP Integration",
    "format": "markdown",
    "latency_ms": 499.8,
}
FETCH_ERROR = {
    "url": "https://example.com/missing",
    "error": "page_not_found",
    "status": 404,
}
FETCH_RESPONSE = {"results": [FETCH_RESULT], "errors": [FETCH_ERROR]}
AGENT_RESPONSE = {
    "status": "COMPLETED",
    "run_id": "run_0123456789",
    "result": {"products": [{"name": "Bulbasaur", "price": "£63.00"}]},
    "error": None,
    "num_of_steps": 4,
    "started_at": "2026-12-09T10:00:00Z",
    "finished_at": "2026-12-09T10:00:42Z",
}
