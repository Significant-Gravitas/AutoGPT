"""Unit tests for the Datacircle Best API block.

The block's own test_input/test_mock case mocks the API call away; these
cover the request it sends, an unknown slug and the rate limit.
"""

from typing import Any

import pytest

from backend.blocks.datacircle import best_api
from backend.blocks.datacircle.best_api import (
    DatacircleBestAPIBlock,
    DatacircleError,
    DatacircleUnknownSlugError,
    get_best,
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
    monkeypatch: pytest.MonkeyPatch, response: FakeResponse
) -> list[tuple[str, dict[str, Any]]]:
    """Make every GET answer `response`; returns the URLs and params asked."""
    asked: list[tuple[str, dict[str, Any]]] = []

    class FakeRequests:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def get(self, url: str, params: dict[str, Any]) -> FakeResponse:
            asked.append((url, params))
            return response

    monkeypatch.setattr(best_api, "Requests", FakeRequests)
    return asked


@pytest.mark.asyncio
async def test_get_best_asks_for_the_slug(monkeypatch: pytest.MonkeyPatch):
    asked = fake_requests(monkeypatch, FakeResponse(200, {"plans": []}))
    assert await get_best("email-finder", 2) == {"plans": []}
    assert asked == [
        ("https://api.datacircle.dev/v1/apis/email-finder/best", {"limit": 2})
    ]


@pytest.mark.asyncio
async def test_get_best_quotes_the_slug(monkeypatch: pytest.MonkeyPatch):
    asked = fake_requests(monkeypatch, FakeResponse(200, {"plans": []}))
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
async def test_rate_limit_says_how_long_to_wait(monkeypatch: pytest.MonkeyPatch):
    fake_requests(
        monkeypatch,
        FakeResponse(429, {"error": "too many calls"}, {"Retry-After": "17"}),
    )
    with pytest.raises(DatacircleError, match="Try again in 17 seconds"):
        await get_best("email-finder", 1)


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
