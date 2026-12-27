"""A stand-in for Clover's HTTP API that the other test files share."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from pydantic_core import to_jsonable_python

from backend.blocks._base import Block
from backend.blocks.clover._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.data.execution import ExecutionContext
from backend.util import json

BASE = "https://api.clover.com/v3/merchants/MOCKMERCHANT1"
PROPERTIES = {"timezone": "America/Chicago", "defaultCurrency": "USD", "vat": False}


def elements(*records: Any) -> dict[str, Any]:
    return {"elements": list(records)}


def reply(
    body: object, status: int = 200, headers: dict[str, str] | None = None
) -> Mock:
    response = Mock(ok=200 <= status < 300, status=status, headers=headers or {})
    response.content = body if isinstance(body, bytes) else json.dumps(body).encode()
    return response


class FakeClover:
    """Answers each "METHOD /path" with its queued replies, in order; the last
    one repeats. A route given with `on_list` pages through its records as
    Clover does, and `on_search` says what it lists when asked with a filter."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.sleep = AsyncMock()
        self._replies: dict[str, list[Any]] = {}
        self._lists: dict[str, list[Any]] = {}
        self._searches: dict[str, dict[str, list[Any]]] = {}
        self.on("GET /properties", PROPERTIES)

    def on(self, route: str, *replies: Any) -> None:
        self._replies[route] = list(replies)

    def on_list(self, route: str, *records: Any) -> None:
        self._lists[route] = list(records)

    def on_search(self, route: str, filter: str, *records: Any) -> None:
        self._searches.setdefault(route, {})[filter] = list(records)

    def sent(self, route: str) -> list[dict[str, Any]]:
        return [call for name, call in self.calls if name == route]

    def filters(self, route: str) -> list[list[str]]:
        return [
            [value for name, value in call["params"] if name == "filter"]
            for call in self.sent(route)
        ]

    async def request(self, method: str, url: str, **kwargs: Any) -> Mock:
        assert url.startswith(BASE)
        route = f"{method} {url.removeprefix(BASE)}"
        self.calls.append((route, kwargs))
        if route in self._lists:
            page = dict(kwargs["params"])
            start = int(page["offset"])
            listed = self._searches.get(route, {}).get(
                page.get("filter", ""), self._lists[route]
            )
            records = listed[start : start + int(page["limit"])]
            return reply(elements(*records))
        assert route in self._replies, f"unexpected call: {route}"
        queue = self._replies[route]
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, Mock) else reply(answer)


@contextmanager
def fake_clover() -> Iterator[FakeClover]:
    fake = FakeClover()
    client = Mock(return_value=Mock(request=fake.request))
    with (
        patch("backend.blocks.clover._api.Requests", client),
        patch("backend.blocks.clover._api.sleep", fake.sleep),
        patch.dict("os.environ", {"CLOVER_USE_SANDBOX": "false"}),
    ):
        yield fake


async def run(block: Block, **inputs: Any) -> dict[str, Any]:
    """The block's outputs as JSON, by way of `execute`, which checks its inputs."""
    return {
        name: to_jsonable_python(value)
        async for name, value in block.execute(
            {"credentials": TEST_CREDENTIALS_INPUT, **inputs},
            credentials=TEST_CREDENTIALS,
            execution_context=ExecutionContext(),
        )
    }
