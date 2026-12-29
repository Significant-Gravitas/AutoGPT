from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.blocks.contextdev._api import ContextDevAuth, ContextDevClient
from backend.blocks.contextdev._http import HTTPClientError, HTTPServerError
from backend.blocks.contextdev.scrape import ContextDevScrapeBlock
from backend.blocks.contextdev.search import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    ContextDevSearchBlock,
)


def _make_response(status_code: int, json_data: dict, headers: dict | None = None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.headers = headers or {}
    resp.text = str(json_data)
    return resp


async def _collect(block, input_data, credentials=None):
    outputs = []
    async for name, value in block.run(input_data, credentials=credentials):
        outputs.append((name, value))
    return outputs


@pytest.mark.asyncio
async def test_search_anonymous_no_auth_header():
    block = ContextDevSearchBlock()
    mock_resp = _make_response(
        200,
        {
            "results": [
                {
                    "url": "https://example.com",
                    "title": "Example",
                    "description": "A sample result.",
                }
            ],
            "request_id": "req_anon_1",
        },
    )

    with patch("backend.blocks.contextdev._api.Requests") as mock_requests_cls:
        mock_http = mock_requests_cls.return_value
        mock_http.post = AsyncMock(return_value=mock_resp)

        outputs = await _collect(
            block,
            ContextDevSearchBlock.Input(
                auth=ContextDevAuth.ANONYMOUS,
                query="python async",
                max_results=15,
            ),
        )

    extra_headers = mock_requests_cls.call_args.kwargs["extra_headers"]
    assert "Authorization" not in extra_headers
    sent_json = mock_http.post.call_args.kwargs["json"]
    assert sent_json["limit"] == 10
    assert ("request_id", "req_anon_1") in outputs
    assert (
        "results",
        [
            {
                "url": "https://example.com",
                "title": "Example",
                "description": "A sample result.",
            }
        ],
    ) in outputs


@pytest.mark.asyncio
async def test_search_api_key_with_domains():
    block = ContextDevSearchBlock()
    mock_resp = _make_response(
        200,
        {
            "results": [
                {
                    "url": "https://docs.context.dev/keyless",
                    "title": "Keyless Search",
                    "description": "Zero-setup search.",
                }
            ],
            "request_id": "req_key_1",
        },
    )

    with patch("backend.blocks.contextdev._api.Requests") as mock_requests_cls:
        mock_http = mock_requests_cls.return_value
        mock_http.post = AsyncMock(return_value=mock_resp)

        outputs = await _collect(
            block,
            ContextDevSearchBlock.Input.model_validate(
                {
                    "auth": ContextDevAuth.API_KEY,
                    "credentials": TEST_CREDENTIALS_INPUT,
                    "query": "context.dev",
                    "max_results": 25,
                    "include_domains": ["docs.context.dev"],
                    "exclude_domains": ["spam.example"],
                }
            ),
            credentials=TEST_CREDENTIALS,
        )

    extra_headers = mock_requests_cls.call_args.kwargs["extra_headers"]
    assert extra_headers["Authorization"] == "Bearer ctx_test_key"
    sent_json = mock_http.post.call_args.kwargs["json"]
    assert sent_json["limit"] == 25
    assert sent_json["index"] == {
        "id": "web",
        "includeDomains": ["docs.context.dev"],
        "excludeDomains": ["spam.example"],
    }
    assert any(k == "context" and "Keyless Search" in v for k, v in outputs)


@pytest.mark.asyncio
async def test_search_api_key_missing_credentials_raises():
    block = ContextDevSearchBlock()
    with pytest.raises(ValueError, match="credentials are required"):
        await _collect(
            block,
            ContextDevSearchBlock.Input(
                auth=ContextDevAuth.API_KEY,
                query="test",
            ),
            credentials=None,
        )


@pytest.mark.asyncio
async def test_scrape_anonymous_success():
    block = ContextDevScrapeBlock()
    mock_resp = _make_response(
        200,
        {
            "url": "https://docs.context.dev/scrape",
            "markdown": {"requested": True, "success": True, "data": "# Scrape\nHello"},
            "request_id": "req_scr_1",
        },
    )

    with patch("backend.blocks.contextdev._api.Requests") as mock_requests_cls:
        mock_http = mock_requests_cls.return_value
        mock_http.post = AsyncMock(return_value=mock_resp)

        outputs = await _collect(
            block,
            ContextDevScrapeBlock.Input(
                auth=ContextDevAuth.ANONYMOUS,
                url="https://docs.context.dev/scrape",
            ),
        )

    assert ("url", "https://docs.context.dev/scrape") in outputs
    assert ("content", "# Scrape\nHello") in outputs
    assert ("request_id", "req_scr_1") in outputs


@pytest.mark.asyncio
async def test_http_errors_raise_typed_exceptions():
    client = ContextDevClient(auth=ContextDevAuth.ANONYMOUS)
    with patch.object(
        client._http,
        "post",
        new=AsyncMock(
            return_value=_make_response(
                429, {"error": "Rate limit exceeded", "request_id": "req_429"}
            )
        ),
    ):
        with pytest.raises(HTTPClientError, match="Rate limit exceeded"):
            await client.search("test")

    with patch.object(
        client._http,
        "post",
        new=AsyncMock(
            return_value=_make_response(
                502, {"error": "Upstream error", "request_id": "req_502"}
            )
        ),
    ):
        with pytest.raises(HTTPServerError, match="Upstream error"):
            await client.scrape("https://example.com")
