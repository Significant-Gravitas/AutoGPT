"""Unit tests for the TinyFish blocks beyond the registry smoke test."""

import json
from typing import Any, ClassVar

import aiohttp
import pytest

from backend.blocks.tinyfish import _api
from backend.blocks.tinyfish._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.tinyfish._test import (
    AGENT_RESPONSE,
    FETCH_ERROR,
    FETCH_RESPONSE,
    FETCH_RESULT,
    SEARCH_RESPONSE,
)
from backend.blocks.tinyfish.agent import TinyFishWebAgentBlock
from backend.blocks.tinyfish.fetch import TinyFishFetchBlock
from backend.blocks.tinyfish.search import TinyFishSearchBlock
from backend.data.execution import ExecutionContext


class Recorder:
    """Stands in for one API call and records what the block sent."""

    def __init__(self, response: dict[str, Any]):
        self.response = response
        self.calls: list[Any] = []

    async def __call__(self, credentials, payload):
        self.calls.append(payload)
        return self.response


async def run_block(block, method: str, fake: Recorder, **inputs) -> list[tuple]:
    setattr(block, method, fake)
    input_data = block.Input(credentials=TEST_CREDENTIALS_INPUT, **inputs)
    return [
        (name, value)
        async for name, value in block.run(input_data, credentials=TEST_CREDENTIALS)
    ]


# --- Search -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_sends_only_the_query_by_default():
    fake = Recorder(SEARCH_RESPONSE)
    outputs = await run_block(
        TinyFishSearchBlock(), "call_search", fake, query="  tinyfish search api "
    )
    assert fake.calls == [{"query": "tinyfish search api"}]
    assert dict(outputs)["urls"] == [SEARCH_RESPONSE["results"][0]["url"]]


@pytest.mark.asyncio
async def test_search_maps_every_filter_to_the_documented_parameter():
    fake = Recorder(SEARCH_RESPONSE)
    await run_block(
        TinyFishSearchBlock(),
        "call_search",
        fake,
        query="ai news",
        search_type="news",
        include_domains=["reuters.com", " ", "apnews.com "],
        exclude_domains=["pinterest.com"],
        location="GB",
        language="en",
        after_date="2026-01-01",
        before_date="2026-02-01",
        page=2,
    )
    assert fake.calls == [
        {
            "query": "ai news",
            "domain_type": "news",
            "include_domains": "reuters.com,apnews.com",
            "exclude_domains": "pinterest.com",
            "location": "GB",
            "language": "en",
            "after_date": "2026-01-01",
            "before_date": "2026-02-01",
            "page": "2",
        }
    ]


@pytest.mark.asyncio
async def test_search_rejects_recency_with_a_date_bound_before_calling():
    fake = Recorder(SEARCH_RESPONSE)
    with pytest.raises(ValueError, match="recency_minutes cannot be combined"):
        await run_block(
            TinyFishSearchBlock(),
            "call_search",
            fake,
            query="q",
            recency_minutes=60,
            after_date="2026-01-01",
        )
    assert fake.calls == []


@pytest.mark.asyncio
async def test_search_with_no_results_emits_empty_lists():
    fake = Recorder({"query": "q", "results": [], "total_results": 0, "page": 0})
    outputs = await run_block(TinyFishSearchBlock(), "call_search", fake, query="q")
    assert outputs == [("results", []), ("urls", [])]


# --- Fetch --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_sends_markdown_by_default_and_reports_failed_urls():
    fake = Recorder(FETCH_RESPONSE)
    outputs = await run_block(
        TinyFishFetchBlock(),
        "call_fetch",
        fake,
        urls=[FETCH_RESULT["url"], "", FETCH_ERROR["url"]],
    )
    assert fake.calls == [
        {"urls": [FETCH_RESULT["url"], FETCH_ERROR["url"]], "format": "markdown"}
    ]
    assert outputs == [
        ("pages", [FETCH_RESULT]),
        ("page", FETCH_RESULT),
        ("text", FETCH_RESULT["text"]),
        ("failed", [FETCH_ERROR]),
    ]


@pytest.mark.asyncio
async def test_fetch_passes_format_and_link_options():
    fake = Recorder(FETCH_RESPONSE)
    await run_block(
        TinyFishFetchBlock(),
        "call_fetch",
        fake,
        urls=["https://example.com"],
        format="html",
        links=True,
        image_links=True,
    )
    assert fake.calls == [
        {
            "urls": ["https://example.com"],
            "format": "html",
            "links": True,
            "image_links": True,
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fetch_format, text",
    [
        ("markdown", "# MCP Integration"),
        ("html", "<h1>MCP Integration</h1>"),
        (
            "json",
            {
                "type": "document",
                "children": [{"type": "paragraph", "text": "MCP Integration"}],
            },
        ),
        # A CSV URL returns raw text whatever the format.
        ("json", "name,price"),
    ],
)
async def test_fetch_text_passes_output_validation_in_every_format(fetch_format, text):
    page = {**FETCH_RESULT, "format": fetch_format, "text": text}
    block = TinyFishFetchBlock()
    setattr(block, "call_fetch", Recorder({"results": [page], "errors": []}))
    # execute() validates every output against the schema; run() doesn't.
    outputs = [
        output
        async for output in block.execute(
            {
                "credentials": TEST_CREDENTIALS_INPUT,
                "urls": [FETCH_RESULT["url"]],
                "format": fetch_format,
            },
            execution_context=ExecutionContext(),
            credentials=TEST_CREDENTIALS,
        )
    ]
    assert ("text", text) in outputs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "urls, message",
    [
        ([" "], "At least one URL is required"),
        ([f"https://example.com/{i}" for i in range(11)], "at most 10 URLs"),
    ],
)
async def test_fetch_rejects_bad_url_lists_before_calling(urls, message):
    fake = Recorder(FETCH_RESPONSE)
    with pytest.raises(ValueError, match=message):
        await run_block(TinyFishFetchBlock(), "call_fetch", fake, urls=urls)
    assert fake.calls == []


# --- Web agent ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_sends_url_goal_profile_and_proxy():
    fake = Recorder(AGENT_RESPONSE)
    outputs = await run_block(
        TinyFishWebAgentBlock(),
        "call_agent",
        fake,
        url=" https://scrapeme.live/shop ",
        goal="List the first product",
        browser_profile="stealth",
        proxy_country=" jp ",
    )
    assert fake.calls == [
        {
            "url": "https://scrapeme.live/shop",
            "goal": "List the first product",
            "browser_profile": "stealth",
            "proxy_config": {"enabled": True, "country_code": "JP"},
        }
    ]
    assert dict(outputs)["result"] == AGENT_RESPONSE["result"]


@pytest.mark.asyncio
async def test_agent_failed_run_is_a_handled_error_with_no_output():
    failed = {
        **AGENT_RESPONSE,
        "status": "FAILED",
        "result": None,
        "error": {"message": "Site blocked the browser"},
    }
    with pytest.raises(ValueError, match="FAILED: Site blocked the browser"):
        await run_block(
            TinyFishWebAgentBlock(), "call_agent", Recorder(failed), url="u", goal="g"
        )


# --- HTTP client --------------------------------------------------------------


class FakeResponse:
    def __init__(self, status: int, content: bytes):
        self.status = status
        self.content = content
        self.ok = 200 <= status < 300

    def text(self) -> str:
        return self.content.decode()

    def json(self) -> Any:
        return json.loads(self.content)


class FakeRequests:
    response: ClassVar[FakeResponse]
    sent: ClassVar[dict[str, Any]] = {}

    def __init__(self, **kwargs):
        FakeRequests.sent = {"init": kwargs}

    async def request(self, method, url, **kwargs):
        FakeRequests.sent.update(method=method, url=url, kwargs=kwargs)
        return FakeRequests.response


def ok(body: Any) -> FakeResponse:
    return FakeResponse(200, json.dumps(body).encode())


@pytest.mark.asyncio
async def test_search_request_goes_to_the_search_host_with_the_key(monkeypatch):
    monkeypatch.setattr(_api, "Requests", FakeRequests)
    FakeRequests.response = ok(SEARCH_RESPONSE)
    assert await _api.search(TEST_CREDENTIALS, {"query": "q"}) == SEARCH_RESPONSE
    sent = FakeRequests.sent
    assert (sent["method"], sent["url"]) == ("GET", "https://api.search.tinyfish.ai/")
    assert sent["kwargs"]["params"] == {"query": "q"}
    assert sent["kwargs"]["allow_redirects"] is False
    assert sent["init"]["extra_headers"] == {"X-API-Key": "mock-tinyfish-api-key"}
    assert sent["init"]["trusted_origins"] == ["https://api.search.tinyfish.ai"]


@pytest.mark.asyncio
async def test_fetch_and_agent_requests_go_to_their_hosts(monkeypatch):
    monkeypatch.setattr(_api, "Requests", FakeRequests)
    FakeRequests.response = ok(FETCH_RESPONSE)
    await _api.fetch(TEST_CREDENTIALS, {"urls": ["https://a.com"]})
    assert FakeRequests.sent["url"] == "https://api.fetch.tinyfish.ai/"
    assert FakeRequests.sent["kwargs"]["json"] == {"urls": ["https://a.com"]}

    FakeRequests.response = ok(AGENT_RESPONSE)
    await _api.run_agent(TEST_CREDENTIALS, {"url": "u", "goal": "g"})
    assert FakeRequests.sent["url"] == "https://agent.tinyfish.ai/v1/automation/run"
    # A retry would start a second run.
    assert FakeRequests.sent["init"]["retry_max_attempts"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content, message",
    [
        (
            b'{"error":{"code":"INVALID_API_KEY","message":"Invalid or expired API key"}}',
            "Invalid or expired API key",
        ),
        (b'{"error":"rate limited"}', "rate limited"),
        (b"upstream timeout", "upstream timeout"),
    ],
)
async def test_http_errors_raise_with_the_api_message(monkeypatch, content, message):
    monkeypatch.setattr(_api, "Requests", FakeRequests)
    FakeRequests.response = FakeResponse(401, content)
    with pytest.raises(ValueError, match=f"HTTP 401: {message}"):
        await _api.search(TEST_CREDENTIALS, {"query": "q"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [aiohttp.ClientConnectionError("refused"), TimeoutError()]
)
async def test_network_failures_are_handled_errors(monkeypatch, error):
    class FailingRequests(FakeRequests):
        async def request(self, method, url, **kwargs):
            raise error

    monkeypatch.setattr(_api, "Requests", FailingRequests)
    with pytest.raises(ValueError, match="Could not reach TinyFish"):
        await _api.fetch(TEST_CREDENTIALS, {"urls": ["https://a.com"]})


def test_web_agent_direct_run_outlasts_the_agent_request() -> None:
    # Run outside a workflow, the block must not be cut off before the
    # Agent request's own timeout.
    assert TinyFishWebAgentBlock.direct_run_timeout_seconds > _api.AGENT_TIMEOUT_SECONDS
