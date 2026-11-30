"""Credential isolation against the installed WebRouter library."""

import httpx
import pytest

from backend.blocks.webrouter._api import Method, keyless_router
from backend.blocks.webrouter.extract import WebRouterExtractBlock
from backend.blocks.webrouter.search import WebRouterSearchBlock

PROVIDER_KEYS = (
    "TAVILY_API_KEY",
    "EXA_API_KEY",
    "JINA_API_KEY",
    "PARALLEL_API_KEY",
    "NIMBLE_API_KEY",
    "FIRECRAWL_API_KEY",
    "KEENABLE_API_KEY",
)


@pytest.fixture(autouse=True)
def ambient_provider_keys(monkeypatch: pytest.MonkeyPatch):
    for var in PROVIDER_KEYS:
        monkeypatch.setenv(var, "synthetic-ambient-key")
    monkeypatch.setenv("NIMBLE_BASE_URL", "https://ambient.example")


@pytest.mark.asyncio
async def test_environment_keys_leave_all_keyless_members_available():
    async with keyless_router("search") as router:
        assert router.get_provider("auto").members == (
            "nimble",
            "you-mcp",
            "exa-mcp",
            "parallel-mcp",
            "keenable",
        )
    async with keyless_router("extract") as router:
        assert router.get_extract_provider("auto").members == (
            "nimble",
            "firecrawl",
            "keenable",
        )


@pytest.mark.parametrize("method", ["search", "extract"])
@pytest.mark.asyncio
async def test_block_requests_do_not_use_environment_credentials(
    monkeypatch: pytest.MonkeyPatch, method: Method
):
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert "authorization" not in request.headers
        assert request.url.host != "ambient.example"
        assert "synthetic-ambient-key" not in str(request.headers)
        assert b"synthetic-ambient-key" not in request.content
        assert "synthetic-ambient-key" not in str(request.url)
        return httpx.Response(
            200,
            json={
                "results": [{"url": "https://example.com", "title": "Example"}],
                "status": "success",
                "url": "https://example.com",
                "data": {"markdown": "# Example"},
            },
        )

    transport = httpx.MockTransport(respond)
    with monkeypatch.context() as patch:
        patch.setattr(
            httpx.AsyncClient, "_transport_for_url", lambda self, url: transport
        )
        if method == "search":
            block = WebRouterSearchBlock()
            outputs = {k: v async for k, v in block.run(block.Input(query="example"))}
        else:
            extract_block = WebRouterExtractBlock()
            outputs = {
                k: v
                async for k, v in extract_block.run(
                    extract_block.Input(urls=["https://example.com"])
                )
            }
    assert outputs["provider"] == "nimble"
    assert outputs["results"]
    assert len(requests) == 1

    cleanup_transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"data": {"result": []}})
    )
    async with httpx.AsyncClient(transport=cleanup_transport) as cleanup_client:
        response = await cleanup_client.post("https://cleanup.example/query")
    assert response.json() == {"data": {"result": []}}
