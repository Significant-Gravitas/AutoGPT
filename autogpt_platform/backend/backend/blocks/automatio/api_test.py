"""`call_tool` at the HTTP boundary; the block tests mock the methods above it."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.blocks.automatio import _api
from backend.blocks.automatio._config import automatio
from backend.blocks.automatio.read import AutomatioReadPageBlock
from backend.blocks.automatio.search import AutomatioResult, AutomatioSearchBlock
from backend.util.exceptions import BlockExecutionError
from backend.util.request import HTTPClientError


def _requests(monkeypatch, *, reply=None, error=None) -> AsyncMock:
    response = MagicMock()
    response.json.return_value = reply
    post = AsyncMock(return_value=response, side_effect=error)
    monkeypatch.setattr(_api, "Requests", lambda: MagicMock(post=post))
    return post


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block, method, argument, tool, body",
    [
        (
            AutomatioSearchBlock,
            "_search",
            {"query": "deer"},
            "web_search",
            {"query": "deer"},
        ),
        (
            AutomatioReadPageBlock,
            "_read",
            "https://example.com",
            "web_read_url",
            {"url": "https://example.com"},
        ),
    ],
)
async def test_sends_the_request_and_returns_data(
    monkeypatch, block, method, argument, tool, body
):
    credentials = automatio.get_test_credentials()
    post = _requests(monkeypatch, reply={"success": True, "data": {"title": "Deer"}})

    data = await getattr(block(), method)(credentials, argument)

    assert data == {"title": "Deer"}
    post.assert_awaited_once_with(
        f"https://automatio.ai/api/v1/tools/{tool}",
        headers={"Authorization": f"Bearer {credentials.api_key.get_secret_value()}"},
        json=body,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply, error, message",
    [
        ({"success": False, "error": "out of credits"}, None, "out of credits"),
        ({"success": True}, None, "unexpected reply"),
        (None, HTTPClientError("HTTP 401", 401), "refused the request"),
    ],
)
async def test_a_failure_raises_a_block_error(monkeypatch, reply, error, message):
    _requests(monkeypatch, reply=reply, error=error)

    with pytest.raises(BlockExecutionError, match=message):
        await _api.call_tool(automatio.get_test_credentials(), "web_search", {})


@pytest.mark.asyncio
async def test_search_sends_the_country_and_keeps_max_results(monkeypatch):
    rows = [{"title": str(i), "url": f"https://example.com/{i}"} for i in range(4)]
    post = _requests(monkeypatch, reply={"data": {"results": rows}})
    block = AutomatioSearchBlock()
    input_data = AutomatioSearchBlock.Input(
        credentials=automatio.get_test_credentials().model_dump(),
        query="deer",
        country="de",
        max_results=2,
    )

    outputs = [
        output
        async for output in block.run(
            input_data, credentials=automatio.get_test_credentials()
        )
    ]

    assert post.await_args.kwargs["json"] == {"query": "deer", "country": "de"}
    kept = [AutomatioResult(**row, description="") for row in rows[:2]]
    assert outputs == [("results", kept), ("result", kept[0]), ("result", kept[1])]
