"""A stand-in for Meta's Graph API that the other test files share."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from pydantic_core import to_jsonable_python

from backend.blocks._base import Block
from backend.blocks.facebook._api import GRAPH_URL
from backend.blocks.facebook._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.data.execution import ExecutionContext
from backend.data.model import OAuth2Credentials
from backend.util import json

PAGES = "GET /me/accounts"
PAGE = {"id": "101", "name": "Maple Florist", "access_token": "mock-page-token"}
CAFE = {"id": "102", "name": "Maple Cafe", "access_token": "mock-cafe-token"}
# A connection made with both Pages.
BOTH_PAGES = TEST_CREDENTIALS.model_copy(update={"username": "101,102"})
# Checks in these tests happen at noon.
NOON = int(datetime(2026, 12, 20, 12, tzinfo=timezone.utc).timestamp())

Answer = Callable[[dict[str, Any]], object]


def moment(at: int) -> str:
    """A time the way Meta writes it."""
    return datetime.fromtimestamp(at, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+0000")


def reply(body: object, status: int = 200) -> Mock:
    response = Mock(ok=200 <= status < 300, status=status, headers={})
    response.content = body if isinstance(body, bytes) else json.dumps(body).encode()
    return response


def refusal(code: int, subcode: int = 0, status: int = 400, message: str = "") -> Mock:
    error = {
        "message": message,
        "type": "OAuthException",
        "code": code,
        "error_subcode": subcode,
        "fbtrace_id": "AbCdEf",
    }
    return reply({"error": error}, status)


def listing(rows: list[Any], after: str | None, size: int) -> dict[str, Any]:
    """One page of a list, with Meta's paging. The cursor is the row to go on from."""
    start = int(after or 0)
    body: dict[str, Any] = {"data": rows[start : start + size]}
    if rows:
        end = str(start + size)
        body["paging"] = {"cursors": {"before": str(start), "after": end}}
        if start + size < len(rows):
            body["paging"]["next"] = f"https://x/?access_token=secret&after={end}"
    return body


class FakeFacebook:
    """Answers each "METHOD /path" with its queued replies in order, or for as long
    as the test runs with what a function makes of the request."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.client = Mock(
            return_value=Mock(request=AsyncMock(side_effect=self._answer))
        )
        self._queued: dict[str, list[object]] = {}
        self._serving: dict[str, Answer] = {}
        self.serve(PAGES, lambda request: {"data": [PAGE]})

    def on(self, route: str, *replies: object) -> None:
        self._serving.pop(route, None)
        self._queued[route] = list(replies)

    def serve(self, route: str, answer: Answer) -> None:
        self._serving[route] = answer

    def serve_list(self, route: str, rows: list[Any], size: int = 100) -> None:
        """`rows` may change between calls."""

        def answer(request: dict[str, Any]) -> object:
            params = request["params"]
            wanted = min(int(params.get("limit", size)), size)
            return listing(rows, params.get("after"), wanted)

        self.serve(route, answer)

    def sent(self, route: str) -> list[dict[str, Any]]:
        return [call for name, call in self.calls if name == route]

    async def _answer(self, method: str, url: str, **request: Any) -> object:
        route = f"{method} {url.removeprefix(GRAPH_URL)}"
        self.calls.append((route, request))
        if serve := self._serving.get(route):
            answer = serve(request)
        else:
            assert self._queued.get(route), f"unexpected call: {route}"
            answer = self._queued[route].pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, Mock) else reply(answer)


@contextmanager
def fake_facebook(now: int = NOON) -> Iterator[FakeFacebook]:
    fake = FakeFacebook()
    with (
        patch("backend.blocks.facebook._api.Requests", fake.client),
        patch("backend.blocks.facebook._api.sleep", AsyncMock()),
        patch("backend.blocks.facebook._checkpoint.time", lambda: now),
    ):
        yield fake


async def run(
    block: Block, credentials: OAuth2Credentials = TEST_CREDENTIALS, **inputs: Any
) -> dict[str, list[Any]]:
    """Each output's values as JSON, by way of `execute`, which checks the inputs."""
    outputs: dict[str, list[Any]] = {}
    async for name, value in block.execute(
        {"credentials": TEST_CREDENTIALS_INPUT, **inputs},
        credentials=credentials,
        execution_context=ExecutionContext(),
    ):
        outputs.setdefault(name, []).append(to_jsonable_python(value))
    return outputs
