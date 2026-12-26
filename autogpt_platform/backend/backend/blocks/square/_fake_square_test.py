"""A stand-in for Square's HTTP API that the other test files share."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from pydantic_core import to_jsonable_python

from backend.blocks._base import Block
from backend.blocks.square._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.data.execution import ExecutionContext
from backend.util import json

LOCATION = {
    "id": "LOC-MAIN",
    "name": "Main Street",
    "status": "ACTIVE",
    "currency": "USD",
    "timezone": "America/Chicago",
    "country": "US",
}
SECOND_LOCATION = {**LOCATION, "id": "LOC-MALL", "name": "Mall Kiosk"}


def usd(amount: int) -> dict[str, Any]:
    return {"amount": amount, "currency": "USD"}


def reply(body: object, status: int = 200) -> Mock:
    response = Mock(ok=200 <= status < 300, status=status)
    response.content = body if isinstance(body, bytes) else json.dumps(body).encode()
    return response


def refusal(code: str, detail: str = "", status: int = 400) -> Mock:
    error = {"category": "INVALID_REQUEST_ERROR", "code": code, "detail": detail}
    return reply({"errors": [error]}, status)


class FakeSquare:
    """Answers each "METHOD /path" with its queued replies, in order; the last
    one repeats. Locations are answered without being asked to."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.sleep = AsyncMock()
        self._replies: dict[str, list[Any]] = {}
        self.on("GET /v2/locations", {"locations": [LOCATION]})

    def on(self, route: str, *replies: Any) -> None:
        self._replies[route] = list(replies)

    def sent(self, route: str) -> list[dict[str, Any]]:
        return [call for name, call in self.calls if name == route]

    async def request(self, method: str, url: str, **kwargs: Any) -> Mock:
        host, _, path = url.partition("/v2/")
        assert host == "https://connect.squareup.com"
        route = f"{method} /v2/{path}"
        self.calls.append((route, kwargs))
        assert route in self._replies, f"unexpected call: {route}"
        queue = self._replies[route]
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, Mock) else reply(answer)


@contextmanager
def fake_square() -> Iterator[FakeSquare]:
    fake = FakeSquare()
    client = Mock(return_value=Mock(request=fake.request))
    with (
        patch("backend.blocks.square._api.Requests", client),
        patch("backend.blocks.square._api.sleep", fake.sleep),
        patch.dict("os.environ", {"SQUARE_USE_SANDBOX": "false"}),
    ):
        yield fake


async def run(block: Block, node_exec_id: str = "run-1", **inputs) -> dict[str, Any]:
    """The block's outputs as JSON, by way of `execute`, which checks its inputs."""
    return {
        name: to_jsonable_python(value)
        async for name, value in block.execute(
            {"credentials": TEST_CREDENTIALS_INPUT, **inputs},
            credentials=TEST_CREDENTIALS,
            node_exec_id=node_exec_id,
            execution_context=ExecutionContext(),
        )
    }
