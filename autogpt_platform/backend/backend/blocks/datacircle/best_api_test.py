"""Unit tests for the Datacircle Best API block.

The block's own test_input/test_mock case mocks the API call away; these
cover the request it sends, an unknown slug and the retries.
"""

from typing import Any

import pytest

from backend.blocks.datacircle import best_api
from backend.blocks.datacircle.best_api import (
    DatacircleBestAPIBlock,
    DatacircleError,
    DatacircleUnknownSlugError,
    get_best,
    is_retried,
    retry_wait,
)
from backend.util.exceptions import BlockExecutionError, BlockInputError
from backend.util.json import dumps, loads


class FakeResponse:
    def __init__(
        self, status: int, body: Any, headers: dict[str, str] | None = None
    ) -> None:
        self.status = status
        self.content = dumps(body).encode()
        self.headers = headers or {}
        self.reason = None

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def json(self, **kwargs: Any) -> Any:
        return loads(self.content, **kwargs)


def fake_requests(
    monkeypatch: pytest.MonkeyPatch, *responses: FakeResponse
) -> tuple[list[tuple[str, dict[str, Any]]], list[float]]:
    """Make the GETs answer `responses` in turn, the last one again after that;
    returns the URLs and params asked, and the waits slept between them."""
    asked: list[tuple[str, dict[str, Any]]] = []
    waits: list[float] = []

    class FakeRequests:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def get(self, url: str, params: dict[str, Any]) -> FakeResponse:
            asked.append((url, params))
            return responses[min(len(asked), len(responses)) - 1]

    async def fake_sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(best_api, "Requests", FakeRequests)
    monkeypatch.setattr(best_api, "sleep", fake_sleep)
    return asked, waits


@pytest.mark.asyncio
async def test_get_best_asks_for_the_slug(monkeypatch: pytest.MonkeyPatch):
    asked, waits = fake_requests(monkeypatch, FakeResponse(200, {"plans": []}))
    assert await get_best("email-finder", 2) == {"plans": []}
    assert asked == [
        ("https://api.datacircle.dev/v1/apis/email-finder/best", {"limit": 2})
    ]
    assert waits == []


@pytest.mark.asyncio
async def test_get_best_quotes_the_slug(monkeypatch: pytest.MonkeyPatch):
    asked, _ = fake_requests(monkeypatch, FakeResponse(200, {"plans": []}))
    await get_best("a/b", 1)
    assert asked[0][0] == "https://api.datacircle.dev/v1/apis/a%2Fb/best"


@pytest.mark.asyncio
async def test_unknown_slug_lists_the_slugs(monkeypatch: pytest.MonkeyPatch):
    fake_requests(
        monkeypatch,
        FakeResponse(
            404,
            {"error": "no API has the slug x", "slugs": ["email-finder", "tech-stack"]},
        ),
    )
    with pytest.raises(DatacircleUnknownSlugError, match="email-finder, tech-stack"):
        await get_best("x", 1)


@pytest.mark.asyncio
async def test_other_404_is_not_an_unknown_slug(monkeypatch: pytest.MonkeyPatch):
    fake_requests(
        monkeypatch,
        FakeResponse(404, {"error": "no such endpoint: /v1/apis//best"}),
    )
    with pytest.raises(DatacircleError, match=r"HTTP 404\): no such endpoint") as e:
        await get_best("", 1)
    assert not isinstance(e.value, DatacircleUnknownSlugError)


@pytest.mark.asyncio
async def test_rate_limit_waits_retry_after(monkeypatch: pytest.MonkeyPatch):
    asked, waits = fake_requests(
        monkeypatch,
        FakeResponse(429, {"error": "too many calls"}, {"Retry-After": "17"}),
        FakeResponse(200, {"plans": []}),
    )
    assert await get_best("email-finder", 1) == {"plans": []}
    assert len(asked) == 2
    assert waits == [17.0]


@pytest.mark.asyncio
async def test_rate_limit_gives_up_after_two_retries(monkeypatch: pytest.MonkeyPatch):
    asked, waits = fake_requests(
        monkeypatch,
        FakeResponse(429, {"error": "too many calls"}, {"Retry-After": "17"}),
    )
    with pytest.raises(DatacircleError, match="Try again in 17 seconds"):
        await get_best("email-finder", 1)
    assert len(asked) == 3
    assert waits == [17.0, 17.0]


@pytest.mark.asyncio
async def test_server_error_is_retried(monkeypatch: pytest.MonkeyPatch):
    asked, waits = fake_requests(
        monkeypatch, FakeResponse(503, {}), FakeResponse(200, {"plans": []})
    )
    assert await get_best("email-finder", 1) == {"plans": []}
    assert waits == [1.0]


@pytest.mark.parametrize(
    "status, retried",
    [(429, True), (500, True), (507, True), (599, True), (400, False), (404, False)],
)
def test_is_retried(status: int, retried: bool):
    assert is_retried(status) is retried


@pytest.mark.parametrize(
    "retry_after, retry, wait",
    [
        ("17", 0, 17.0),
        ("600", 0, 60.0),
        ("-3", 0, 0.0),
        (None, 0, 1.0),
        (None, 1, 2.0),
        ("soon", 1, 2.0),
    ],
)
def test_retry_wait(retry_after: str | None, retry: int, wait: float):
    assert retry_wait(retry_after, retry) == wait


@pytest.mark.asyncio
async def test_other_errors_give_the_status(monkeypatch: pytest.MonkeyPatch):
    fake_requests(monkeypatch, FakeResponse(400, {"error": "limit is 1 to 50"}))
    with pytest.raises(DatacircleError, match=r"HTTP 400\): limit is 1 to 50"):
        await get_best("email-finder", 1)


@pytest.mark.asyncio
async def test_block_outputs(monkeypatch: pytest.MonkeyPatch):
    block = DatacircleBestAPIBlock()
    asked: list[tuple[str, int]] = []

    async def fake_fetch(slug: str, limit: int) -> dict[str, Any]:
        asked.append((slug, limit))
        return {
            "api": "Tech stack",
            "sheetPage": "https://datacircle.dev/tech-stack-api-pricing",
            "plans": [{"provider": "A"}],
        }

    monkeypatch.setattr(block, "_fetch_best", fake_fetch)
    outputs = [
        output
        async for output in block.run(
            block.Input.model_validate({"slug": " tech-stack ", "limit": 5})
        )
    ]
    assert asked == [("tech-stack", 5)]
    assert outputs == [
        ("api", "Tech stack"),
        ("plans", [{"provider": "A"}]),
        ("best_page", "https://datacircle.dev/tech-stack-api-pricing"),
    ]


@pytest.mark.asyncio
async def test_blank_slug_is_an_input_error(monkeypatch: pytest.MonkeyPatch):
    block = DatacircleBestAPIBlock()
    asked: list[str] = []

    async def fake_fetch(slug: str, limit: int) -> dict[str, Any]:
        asked.append(slug)
        return {}

    monkeypatch.setattr(block, "_fetch_best", fake_fetch)
    with pytest.raises(BlockInputError, match="Give a slug"):
        async for _ in block.run(block.Input.model_validate({"slug": "  "})):
            pass
    assert asked == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, raised",
    [
        (DatacircleUnknownSlugError("no such slug"), BlockInputError),
        (DatacircleError("HTTP 429"), BlockExecutionError),
    ],
)
async def test_block_errors(
    monkeypatch: pytest.MonkeyPatch, error: DatacircleError, raised: type
):
    block = DatacircleBestAPIBlock()

    async def fake_fetch(slug: str, limit: int) -> dict[str, Any]:
        raise error

    monkeypatch.setattr(block, "_fetch_best", fake_fetch)
    with pytest.raises(raised, match=str(error)):
        async for _ in block.run(block.Input.model_validate({"slug": "x"})):
            pass
