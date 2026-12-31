"""Both blocks against a local server that answers as Context.dev does."""

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from backend.blocks.contextdev import _api
from backend.blocks.contextdev._api import ContextDevAuth
from backend.blocks.contextdev._config import ContextDevProvider
from backend.blocks.contextdev.scrape import ContextDevScrapeBlock
from backend.blocks.contextdev.search import ContextDevSearchBlock
from backend.copilot.tools.utils import credential_rejection_status
from backend.data.execution import ExecutionContext
from backend.util.exceptions import BlockExecutionError, BlockUnknownError

CREDENTIALS = ContextDevProvider.get_test_credentials()
KEY = "mock-contextdev-api-key"
RESULT = {"url": "https://example.com", "title": "Example", "description": "A page."}


class FakeContextDev:
    """Answers every call with ``status`` and ``body``, and keeps what it got."""

    def __init__(self) -> None:
        self.status = 200
        self.body: Any = {}
        self.path = ""
        self.sent: dict[str, Any] = {}
        self.authorization: str | None = None

    async def answer(self, request: web.Request) -> web.Response:
        self.path = request.path
        self.sent = await request.json()
        self.authorization = request.headers.get("Authorization")
        text = self.body if isinstance(self.body, str) else json.dumps(self.body)
        return web.Response(status=self.status, text=text)


@pytest.fixture
async def contextdev(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakeContextDev]:
    fake = FakeContextDev()
    app = web.Application()
    app.router.add_post("/v1/search", fake.answer)
    app.router.add_post("/v1/web/scrape", fake.answer)
    async with TestServer(app, host="127.0.0.1") as server:
        monkeypatch.setattr(
            _api, "CONTEXTDEV_API_URL", f"http://127.0.0.1:{server.port}"
        )
        yield fake


async def _run(block_type, *, with_key: bool = False, **inputs) -> dict[str, Any]:
    """Run a block as a workflow does; ``with_key`` hands it a credential."""
    if with_key:
        inputs["credentials"] = CREDENTIALS.model_dump(include=_META)
    return {
        name: value
        async for name, value in block_type().execute(
            inputs,
            execution_context=ExecutionContext(),
            credentials=CREDENTIALS if with_key else None,
        )
    }


_META = {"id", "provider", "type", "title"}
_SCRAPED = {"url": "https://example.com/a", "request_id": "r1"}


@pytest.mark.asyncio
async def test_search_without_a_key(contextdev: FakeContextDev):
    contextdev.body = {"results": [RESULT], "request_id": "r1"}

    output = await _run(ContextDevSearchBlock, query=" python async ", max_results=15)

    assert contextdev.path == "/v1/search"
    assert contextdev.sent == {"query": "python async", "limit": 10}
    assert contextdev.authorization is None
    assert output["results"] == [RESULT]
    assert output["context"] == "1. Example\nURL: https://example.com\nA page."
    assert output["request_id"] == "r1"


@pytest.mark.asyncio
async def test_search_with_a_key_and_domains(contextdev: FakeContextDev):
    contextdev.body = {"results": []}

    output = await _run(
        ContextDevSearchBlock,
        with_key=True,
        auth="api_key",
        query="q",
        max_results=25,
        include_domains=["docs.example.com"],
        exclude_domains=["spam.example"],
    )

    assert contextdev.authorization == f"Bearer {KEY}"
    assert contextdev.sent["limit"] == 25
    assert contextdev.sent["index"] == {
        "id": "web",
        "includeDomains": ["docs.example.com"],
        "excludeDomains": ["spam.example"],
    }
    assert output == {"results": [], "context": ""}


@pytest.mark.asyncio
async def test_anonymous_sends_no_key_even_with_one_selected(
    contextdev: FakeContextDev,
):
    contextdev.body = {"results": []}

    await _run(ContextDevSearchBlock, with_key=True, auth="anonymous", query="q")

    assert contextdev.authorization is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block_type, inputs",
    [
        (ContextDevSearchBlock, {"query": "q"}),
        (ContextDevScrapeBlock, {"url": "https://example.com"}),
    ],
)
async def test_key_mode_without_a_key_is_refused(
    contextdev: FakeContextDev, block_type, inputs
):
    with pytest.raises(BlockExecutionError, match="credentials are required"):
        await _run(block_type, auth="api_key", **inputs)
    assert contextdev.path == ""


@pytest.mark.asyncio
async def test_scrape_returns_the_page(contextdev: FakeContextDev):
    contextdev.body = _SCRAPED | {"markdown": {"success": True, "data": "# Hello"}}

    output = await _run(ContextDevScrapeBlock, url="https://example.com")

    assert contextdev.path == "/v1/web/scrape"
    assert contextdev.sent == {
        "url": "https://example.com",
        "formats": {"markdown": True},
    }
    assert output == {
        "url": "https://example.com/a",
        "content": "# Hello",
        "request_id": "r1",
    }


@pytest.mark.asyncio
async def test_a_page_it_cannot_read_is_an_error(contextdev: FakeContextDev):
    """Context.dev answers HTTP 200 and puts the failure beside the page."""
    contextdev.body = _SCRAPED | {
        "markdown": {"success": False, "data": None, "error_code": "WEBSITE_NOT_FOUND"}
    }

    with pytest.raises(BlockExecutionError, match="read the page: website not found"):
        await _run(ContextDevScrapeBlock, url="https://example.com")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, code, says",
    [
        (400, "INPUT_VALIDATION_ERROR", "HTTP 400.*one of the inputs"),
        (401, "NOT_FOUND", "HTTP 401.*accept this API key"),
        (429, "KEYLESS_LIMIT_REACHED", "HTTP 429.*try again after 00:00 UTC"),
        (402, f"Bearer {KEY}", "HTTP 402.*gave no reason"),
    ],
)
async def test_a_refusal_never_quotes_the_reply(
    contextdev: FakeContextDev, status: int, code: str, says: str
):
    contextdev.status = status
    contextdev.body = {
        "error_code": code,
        "message": f"Bad header: Bearer {KEY}",
        "request_id": KEY,
    }

    with pytest.raises(BlockExecutionError, match=says) as failed:
        await _run(ContextDevSearchBlock, with_key=True, auth="api_key", query="q")

    assert KEY not in str(failed.value)
    # A rejected key gets the reconnect card, which reads the status.
    assert credential_rejection_status(failed.value) == (401 if status == 401 else None)


@pytest.mark.asyncio
async def test_an_outage_is_not_the_users_mistake(contextdev: FakeContextDev):
    contextdev.status, contextdev.body = 502, f"<html>Bearer {KEY}</html>"

    with pytest.raises(BlockUnknownError, match="HTTP 502.*gave no reason") as failed:
        await _run(ContextDevScrapeBlock, url="https://example.com")
    assert KEY not in str(failed.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", ["not json", [], {}, {"results": "x"}])
async def test_a_malformed_search_answer_is_not_an_empty_one(
    contextdev: FakeContextDev, body
):
    contextdev.body = body

    with pytest.raises(BlockExecutionError, match="Context.dev search sent an answer"):
        await _run(ContextDevSearchBlock, query="q")


@pytest.mark.parametrize("block_type", [ContextDevSearchBlock, ContextDevScrapeBlock])
def test_only_key_mode_asks_for_a_credential(block_type):
    info = block_type().input_schema.get_credentials_fields_info()["credentials"]

    assert info.provider == frozenset({"contextdev"})
    assert info.supported_types == frozenset({"api_key"})
    assert info.credential_free_discriminator_values == {ContextDevAuth.ANONYMOUS.value}
