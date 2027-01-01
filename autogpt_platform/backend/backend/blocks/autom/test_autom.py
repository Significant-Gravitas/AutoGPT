"""Unit tests for the Autom search block.

Complements the block's ``test_mock`` (run by ``test_available_blocks``) with
direct coverage of the request parameters per engine, the {"error": "..."}
failure body, malformed payloads and the provider cost report.
"""

from unittest import mock

import pytest
from pydantic import SecretStr

from backend.blocks.autom._api import (
    AUTOM_API_URL,
    REQUEST_COST_USD,
    AutomClient,
    AutomEngine,
    build_params,
    error_message,
    parse_results,
)
from backend.blocks.autom.search import AutomSearchBlock
from backend.data.execution import ExecutionContext
from backend.sdk import APIKeyCredentials
from backend.util.exceptions import BlockExecutionError

TEST_CREDENTIALS = APIKeyCredentials(
    id="01234567-89ab-cdef-0123-456789abcdef",
    provider="autom",
    api_key=SecretStr("mock-autom-api-key"),
    title="Mock Autom API key",
    expires_at=None,
)
TEST_CREDENTIALS_INPUT = {
    "provider": TEST_CREDENTIALS.provider,
    "id": TEST_CREDENTIALS.id,
    "type": TEST_CREDENTIALS.type,
    "title": TEST_CREDENTIALS.title,
}


def _row(n: int, **extra) -> dict:
    return {
        "position": n,
        "title": f"Result {n}",
        "link": f"https://example.com/{n}",
        "snippet": f"Snippet {n}",
        **extra,
    }


def _response(ok: bool, status: int, body: dict | None = None, text: str = ""):
    resp = mock.Mock()
    resp.ok = ok
    resp.status = status
    resp.json.return_value = body
    resp.text.return_value = text
    return resp


async def _collect(block, input_data: dict) -> dict:
    outputs: dict = {}
    async for name, value in block.execute(
        input_data,
        credentials=TEST_CREDENTIALS,
        execution_context=ExecutionContext(),
    ):
        if name == "result":
            outputs.setdefault("result_items", []).append(value)
        outputs[name] = value
    return outputs


@pytest.mark.parametrize(
    "engine, country, language, page, expected",
    [
        (AutomEngine.GOOGLE, "", "", 1, {"query": "q"}),
        (
            AutomEngine.GOOGLE,
            "FR",
            "Fr",
            2,
            {"query": "q", "gl": "fr", "hl": "fr", "page": "2"},
        ),
        (AutomEngine.BING, "fr", "fr", 1, {"query": "q", "cc": "fr"}),
        (AutomEngine.BRAVE, "de", "de", 1, {"query": "q", "gl": "de", "hl": "de"}),
        (AutomEngine.GOOGLE_NEWS, "us", "", 3, {"query": "q", "gl": "us", "page": "3"}),
    ],
)
def test_build_params(engine, country, language, page, expected):
    assert build_params(engine, "q", country, language, page) == expected


def test_parse_results_skips_rows_without_link_and_caps():
    response = {
        "organic_results": [
            _row(1, date="2 hours ago"),
            {"title": "no link"},
            "not a dict",
            _row(2),
            _row(3),
        ]
    }
    results = parse_results(response, limit=2)
    assert [r.url for r in results] == [
        "https://example.com/1",
        "https://example.com/2",
    ]
    assert results[0].date == "2 hours ago"
    assert results[1].date is None


@pytest.mark.parametrize("payload", [{}, {"organic_results": None}, {"x": 1}])
def test_parse_results_missing_list(payload):
    assert parse_results(payload, limit=5) == []


@pytest.mark.parametrize(
    "body, status, expected",
    [
        ('{"error": "Invalid API Key"}', 401, "(HTTP 401): Invalid API Key"),
        ('{"error": "Payment required"}', 402, "(HTTP 402): Payment required"),
        ("<html>gateway</html>", 502, "failed with HTTP 502"),
        ('{"message": "nope"}', 500, "failed with HTTP 500"),
    ],
)
def test_error_message(body, status, expected):
    assert expected in error_message(body, status)


@pytest.mark.asyncio
async def test_client_gets_engine_endpoint_with_key_header():
    client = AutomClient(TEST_CREDENTIALS)
    assert client.requests.extra_headers == {"x-api-key": "mock-autom-api-key"}
    client.requests.get = mock.AsyncMock(
        return_value=_response(True, 200, {"organic_results": []})
    )

    out = await client.search(AutomEngine.BING, {"query": "q", "cc": "us"})

    assert out == {"organic_results": []}
    args, kwargs = client.requests.get.call_args
    assert args[0] == f"{AUTOM_API_URL}/v1/bing/search"
    assert kwargs["params"] == {"query": "q", "cc": "us"}


@pytest.mark.asyncio
async def test_client_raises_api_error_message():
    client = AutomClient(TEST_CREDENTIALS)
    client.requests.get = mock.AsyncMock(
        return_value=_response(False, 401, text='{"error": "Invalid API Key"}')
    )
    with pytest.raises(ValueError, match="Invalid API Key"):
        await client.search(AutomEngine.GOOGLE, {"query": "q"})


@pytest.mark.asyncio
async def test_block_outputs_and_cost():
    block = AutomSearchBlock()
    rows = [_row(1), _row(2), _row(3)]
    with mock.patch.object(
        block, "_search", mock.AsyncMock(return_value={"organic_results": rows})
    ) as search:
        outputs = await _collect(
            block,
            {
                "credentials": TEST_CREDENTIALS_INPUT,
                "query": "q",
                "engine": "bing",
                "country": "us",
                "max_results": 2,
            },
        )

    _, engine, params = search.call_args.args
    assert engine == AutomEngine.BING
    assert params == {"query": "q", "cc": "us"}
    assert len(outputs["results"]) == 2
    assert len(outputs["result_items"]) == 2
    assert "[Result 1](https://example.com/1)" in outputs["context"]
    assert block.execution_stats.provider_cost == REQUEST_COST_USD


@pytest.mark.asyncio
async def test_block_api_error_fails_the_run_and_reports_no_cost():
    block = AutomSearchBlock()
    with mock.patch.object(
        block,
        "_search",
        mock.AsyncMock(side_effect=ValueError("Autom API error (HTTP 402)")),
    ):
        with pytest.raises(BlockExecutionError, match="HTTP 402"):
            await _collect(block, {"credentials": TEST_CREDENTIALS_INPUT, "query": "q"})
    assert not block.execution_stats.provider_cost
