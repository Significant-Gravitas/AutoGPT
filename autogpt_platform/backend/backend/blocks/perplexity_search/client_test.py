import asyncio
import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest import mock

import pytest
from aiohttp import ClientConnectorError, web
from pydantic import SecretStr

from backend.blocks.perplexity_search import _api
from backend.blocks.perplexity_search._api import (
    PerplexitySearchResponse,
    PerplexitySearchResult,
    search,
)
from backend.blocks.perplexity_search._testdata import (
    KEY_MARKER,
    ROWS,
    TEST_CREDENTIALS,
    exception_chain_text,
    run_block,
)
from backend.blocks.perplexity_search.api import PerplexitySearchBlock
from backend.util import request as request_module
from backend.util.exceptions import BlockExecutionError
from backend.util.request_test_helpers import serve

PAYLOAD = {"query": "Artemis launch", "max_results": 3, "search_type": "web"}
KEY_REJECTED = (
    "Perplexity rejected the API key (HTTP {status}). Check the credential in "
    "your integrations settings."
)
PARAMS_REJECTED = (
    "Perplexity rejected the request parameters (HTTP {status}). Check the "
    "query, max_results, and filters."
)
OTHER_STATUS = (
    "Perplexity Search request failed with HTTP {status}. Contact Perplexity "
    "support with this status code."
)
INVALID_RESPONSE = (
    "Perplexity Search returned an invalid response. Retry the request. If the "
    "error persists, contact Perplexity support."
)
# A 422 body in the FastAPI form, which repeats the request input.
BODY_422 = (
    b'{"detail":[{"loc":["header","authorization"],"msg":"Invalid header: '
    b'Bearer mock-perplexity-api-key","type":"value_error"}]}'
)


def mock_response(status: int, body: bytes | None = None) -> mock.Mock:
    if body is None:
        body = json.dumps({"id": "search-id", "results": ROWS}).encode()
    resp = mock.Mock()
    resp.status = status
    resp.ok = 200 <= status < 300
    resp.content = body
    resp.text.return_value = body.decode()
    resp.json.side_effect = lambda: json.loads(body)
    return resp


@contextmanager
def _mocked_requests(**post) -> Iterator[mock.MagicMock]:
    """Replace the HTTP wrapper. `post` configures its one POST call."""
    with mock.patch.object(_api, "Requests") as requests_cls:
        requests_cls.return_value.post = mock.AsyncMock(**post)
        yield requests_cls


@pytest.fixture
async def local_api(monkeypatch: pytest.MonkeyPatch):
    """Point the client at a local server, so the real Requests wrapper sends
    each request. Yield the status to answer with and the requests received,
    each as its headers and its JSON body."""
    statuses: list[int] = []
    received: list[tuple[dict[str, str], Any]] = []

    async def answer(request: web.Request) -> web.Response:
        received.append((dict(request.headers), await request.json()))
        if statuses[0] == 200:
            return web.json_response({"id": "search-id", "results": ROWS})
        return web.Response(status=statuses[0], body=BODY_422)

    app = web.Application()
    app.router.add_post("/search", answer)
    runner, url = await serve(app)
    monkeypatch.setattr(_api, "PERPLEXITY_API_URL", url)
    monkeypatch.setattr(request_module, "sleep", mock.AsyncMock())
    yield statuses, received
    await runner.cleanup()


def test_response_tolerates_missing_snippet_and_dates():
    parsed = PerplexitySearchResponse.model_validate(
        {"results": [{"title": "t", "url": "https://agpt.co"}]}
    )
    assert parsed.results == [PerplexitySearchResult(title="t", url="https://agpt.co")]
    assert parsed.results[0].snippet == ""
    assert parsed.results[0].date is None
    assert parsed.results[0].last_updated is None


@pytest.mark.asyncio
async def test_search_posts_once_with_the_headers_and_limits():
    with _mocked_requests(return_value=mock_response(200)) as requests_cls:
        out = await search(TEST_CREDENTIALS, PAYLOAD)

    assert [row.model_dump() for row in out.results] == ROWS
    assert requests_cls.call_args.kwargs == {
        "trusted_origins": ["https://api.perplexity.ai"],
        "raise_for_status": False,
        "retry_max_attempts": 3,
        "extra_headers": {
            "Authorization": "Bearer mock-perplexity-api-key",
            "X-Pplx-Integration": "autogpt",
        },
    }
    post = requests_cls.return_value.post
    assert post.await_count == 1
    args, kwargs = post.call_args
    assert args == ("https://api.perplexity.ai/search",)
    assert kwargs["json"] == PAYLOAD
    assert kwargs["allow_redirects"] is False
    assert kwargs["timeout"].total == 60


@pytest.mark.asyncio
async def test_search_stops_at_the_sixty_second_deadline():
    deadlines: list[float] = []
    real_timeout = asyncio.timeout

    def expired(seconds: float) -> asyncio.Timeout:
        # Record the deadline the client asked for, then let it pass at once.
        deadlines.append(seconds)
        return real_timeout(0)

    async def never_answers(*args, **kwargs):
        # The deadline cancels this wait. Without a deadline the test fails.
        await asyncio.sleep(5)
        raise AssertionError("The client waited past its deadline")

    with (
        _mocked_requests(side_effect=never_answers),
        mock.patch.object(_api.asyncio, "timeout", expired),
        pytest.raises(ValueError) as exc_info,
    ):
        await search(TEST_CREDENTIALS, PAYLOAD)

    assert deadlines == [60]
    assert str(exc_info.value) == (
        "Could not reach Perplexity (TimeoutError). Check the network "
        "connection and try again."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, body, expected",
    [
        (
            401,
            b'{"error":{"message":"Invalid API key provided. Bearer mock-perplexity-api-key","type":"invalid_api_key","code":401}}',
            KEY_REJECTED.format(status=401),
        ),
        (403, b'{"error":{"message":"Forbidden"}}', KEY_REJECTED.format(status=403)),
        (422, BODY_422, PARAMS_REJECTED.format(status=422)),
        (400, b'{"detail":"bad request"}', PARAMS_REJECTED.format(status=400)),
        (
            429,
            b"Too Many Requests",
            "Perplexity rate limited this request (HTTP 429). Try again shortly.",
        ),
        (
            502,
            b"<html>Bad gateway for Bearer mock-perplexity-api-key</html>",
            "Perplexity Search is unavailable right now (HTTP 502). Try again later.",
        ),
        (301, b"", OTHER_STATUS.format(status=301)),
        (
            402,
            b'{"error":{"message":"' + b"x" * 2000 + b'"}}',
            OTHER_STATUS.format(status=402),
        ),
    ],
)
async def test_search_non_ok_status_raises_fixed_message(
    status: int, body: bytes, expected: str
):
    resp = mock_response(status, body)
    with _mocked_requests(return_value=resp), pytest.raises(ValueError) as exc_info:
        await search(TEST_CREDENTIALS, PAYLOAD)
    assert str(exc_info.value) == expected
    assert KEY_MARKER not in exception_chain_text(exc_info.value)
    assert resp.text.call_count == 0
    assert resp.json.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "search_type, cost", [("web", 0.005), ("fast", 0.001)], ids=["web", "fast"]
)
@pytest.mark.parametrize(
    "only_filter",
    [
        {"search_domain_filter": ["esa.int", "-reddit.com"]},
        {"search_recency_filter": "week"},
    ],
    ids=["domain-filter-only", "recency-filter-only"],
)
async def test_a_search_through_the_real_http_wrapper_sends_its_one_filter(
    local_api, search_type: str, cost: float, only_filter: dict[str, Any]
):
    statuses, received = local_api
    statuses.append(200)
    block = PerplexitySearchBlock()

    outputs = await run_block(
        block,
        query="Moon base plans",
        max_results=2,
        search_type=search_type,
        **only_filter,
    )

    assert [body for _, body in received] == [
        {
            "query": "Moon base plans",
            "max_results": 2,
            "search_type": search_type,
            **only_filter,
        }
    ]
    assert [row.model_dump() for row in outputs["result"]] == ROWS
    assert block.execution_stats.provider_cost == cost
    assert block.execution_stats.provider_cost_type == "cost_usd"


@pytest.mark.asyncio
async def test_a_422_through_the_real_http_wrapper_keeps_its_body_out(local_api):
    statuses, received = local_api
    statuses.append(422)

    with pytest.raises(BlockExecutionError) as exc_info:
        await run_block(PerplexitySearchBlock(), **PAYLOAD)

    assert str(exc_info.value) == PARAMS_REJECTED.format(status=422)
    text = exception_chain_text(exc_info.value)
    assert KEY_MARKER not in text
    assert "Invalid header" not in text
    assert len(received) == 1
    headers, body = received[0]
    assert body == PAYLOAD
    assert headers["Authorization"] == "Bearer mock-perplexity-api-key"
    assert headers["X-Pplx-Integration"] == "autogpt"
    assert headers["User-Agent"] == request_module.DEFAULT_USER_AGENT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, attempts, expected",
    [
        (
            429,
            3,
            "Perplexity rate limited this request (HTTP 429). Try again shortly.",
        ),
        (
            503,
            3,
            "Perplexity Search is unavailable right now (HTTP 503). Try again later.",
        ),
        (401, 1, KEY_REJECTED.format(status=401)),
    ],
)
async def test_the_real_http_wrapper_retries_only_a_throttle_status(
    local_api, status: int, attempts: int, expected: str
):
    statuses, received = local_api
    statuses.append(status)

    with pytest.raises(ValueError) as exc_info:
        await search(TEST_CREDENTIALS, PAYLOAD)

    assert str(exc_info.value) == expected
    assert len(received) == attempts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        b'{"results":[{"title":"no url","secret":"s3cr3t"}]}',
        b"{}",
        b'{"results":"s3cr3t"}',
        b"<html>s3cr3t</html>",
    ],
    ids=["row-missing-url", "no-results-field", "results-not-a-list", "not-json"],
)
async def test_search_malformed_success_body_raises_fixed_message(body: bytes):
    resp = mock_response(200, body)
    with _mocked_requests(return_value=resp), pytest.raises(ValueError) as exc_info:
        await search(TEST_CREDENTIALS, PAYLOAD)
    assert str(exc_info.value) == INVALID_RESPONSE
    assert "s3cr3t" not in exception_chain_text(exc_info.value)


@pytest.mark.asyncio
async def test_search_accepts_an_empty_result_list():
    with _mocked_requests(return_value=mock_response(200, b'{"results":[]}')):
        out = await search(TEST_CREDENTIALS, PAYLOAD)
    assert out.results == []


@pytest.mark.asyncio
async def test_search_transport_error_text_is_not_echoed():
    # Worst case: a transport error that quotes the request headers.
    leaky = ClientConnectorError(
        mock.Mock(), OSError("Authorization: Bearer mock-perplexity-api-key")
    )
    with _mocked_requests(side_effect=leaky), pytest.raises(ValueError) as exc_info:
        await search(TEST_CREDENTIALS, PAYLOAD)
    assert str(exc_info.value) == (
        "Could not reach Perplexity (ClientConnectorError). Check the network "
        "connection and try again."
    )
    assert KEY_MARKER not in exception_chain_text(exc_info.value)
    assert exc_info.value.__cause__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key",
    [
        "pplx-abc\r\nX-Injected: 1",
        "pplx-abc\n",
        "pplx-abc\r",
        "pplx-abc\x00",
        "pplx-abc\x7f",
        "",
    ],
    ids=["crlf", "trailing-newline", "cr", "nul", "del", "empty"],
)
async def test_key_that_cannot_be_a_header_fails_before_sending(key: str):
    # Reject the key before the HTTP client can quote it in an error.
    credentials = TEST_CREDENTIALS.model_copy(update={"api_key": SecretStr(key)})
    with (
        _mocked_requests() as requests_cls,
        pytest.raises(ValueError, match="cannot be sent in an HTTP header"),
    ):
        await search(credentials, PAYLOAD)
    requests_cls.assert_not_called()


def _block_with_cost_spy() -> tuple[PerplexitySearchBlock, mock.Mock]:
    """A block on the real client, with a spy that counts each recorded cost."""
    block = PerplexitySearchBlock()
    spy = mock.Mock(wraps=block.merge_stats)
    block.merge_stats = spy
    return block, spy


@pytest.mark.asyncio
async def test_block_records_the_cost_once_for_a_parsed_response():
    block, record_cost = _block_with_cost_spy()
    with _mocked_requests(return_value=mock_response(200)):
        out = await run_block(block, query="Artemis launch")

    assert len(out["result"]) == len(ROWS)
    assert record_cost.call_count == 1
    assert block.execution_stats.provider_cost == 0.005
    assert block.execution_stats.provider_cost_type == "cost_usd"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body", [b"{}", b"<html>s3cr3t</html>"], ids=["no-results-field", "not-json"]
)
async def test_block_records_the_cost_once_when_a_success_body_is_malformed(
    body: bytes,
):
    block, record_cost = _block_with_cost_spy()
    with (
        _mocked_requests(return_value=mock_response(200, body)),
        pytest.raises(BlockExecutionError) as exc_info,
    ):
        await run_block(block, query="Artemis launch")

    assert str(exc_info.value) == INVALID_RESPONSE
    assert "s3cr3t" not in exception_chain_text(exc_info.value)
    assert record_cost.call_count == 1
    assert block.execution_stats.provider_cost == 0.005
    assert block.execution_stats.provider_cost_type == "cost_usd"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "post",
    [
        {"return_value": mock_response(401)},
        {"return_value": mock_response(422, BODY_422)},
        {"return_value": mock_response(500)},
        {"side_effect": ClientConnectorError(mock.Mock(), OSError("refused"))},
    ],
    ids=["401", "422", "500", "transport-error"],
)
async def test_block_records_no_cost_when_the_request_fails(post: dict[str, Any]):
    block, record_cost = _block_with_cost_spy()
    with _mocked_requests(**post), pytest.raises(BlockExecutionError):
        await run_block(block, query="Artemis launch")

    assert record_cost.call_count == 0
    assert block.execution_stats.provider_cost is None
