"""A stand-in for ShipStation's HTTP API that the other test files share."""

from collections.abc import Iterator
from contextlib import contextmanager
from inspect import iscoroutinefunction
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from pydantic import SecretStr
from pydantic_core import to_jsonable_python

from backend.blocks._base import Block
from backend.blocks.shipstation._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.data.execution import ExecutionContext
from backend.sdk import APIKeyCredentials
from backend.util import json

LIVE_KEY = "live-key-not-for-messages"
SANDBOX_KEY = "TEST_sandbox-key-not-for-messages"


def reply(body: object, status: int = 200, **headers: str) -> Mock:
    response = Mock(ok=200 <= status < 300, status=status)
    response.headers = {name.replace("_", "-"): text for name, text in headers.items()}
    response.content = body if isinstance(body, bytes) else json.dumps(body).encode()
    return response


def refusal(code: str, message: str = "", status: int = 400) -> Mock:
    error = {
        "error_source": "shipengine",
        "error_type": "business_rules",
        "error_code": code,
        "message": message,
    }
    return reply({"request_id": "5a8d3073", "errors": [error]}, status)


def page(name: str, records: list[Any], number: int = 1, pages: int = 1) -> dict:
    return {name: records, "total": 101, "page": number, "pages": pages, "links": {}}


def usd(amount: float) -> dict[str, Any]:
    return {"currency": "usd", "amount": amount}


class FakeRedis:
    """Just enough of Redis for the claim on a shipment."""

    def __init__(self) -> None:
        self.seconds_left: dict[str, int] = {}
        self.down = False

    async def set(self, key: str, value: str, *, nx: bool, ex: int) -> bool:
        if self.down:
            raise ConnectionError
        if nx and key in self.seconds_left:
            return False
        self.seconds_left[key] = ex
        return True

    async def expire(self, key: str, seconds: int) -> None:
        if seconds:
            self.seconds_left[key] = seconds
        else:
            self.seconds_left.pop(key, None)


class FakeShipStation:
    """Answers each "METHOD /path" with its queued replies, in order; the last
    one repeats."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.sleep = AsyncMock()
        self.redis = FakeRedis()
        self._replies: dict[str, list[Any]] = {}

    def on(self, route: str, *replies: Any) -> None:
        self._replies[route] = list(replies)

    def sent(self, route: str) -> list[dict[str, Any]]:
        return [call for name, call in self.calls if name == route]

    @property
    def routes(self) -> list[str]:
        return [name for name, _ in self.calls]

    async def request(self, method: str, url: str, **kwargs: Any) -> Mock:
        host, _, path = url.partition("/v2/")
        assert host == "https://api.shipstation.com"
        assert kwargs["allow_redirects"] is False
        assert kwargs["timeout"].total
        route = f"{method} /{path}"
        self.calls.append((route, kwargs))
        assert route in self._replies, f"unexpected call: {route}"
        queue = self._replies[route]
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        if iscoroutinefunction(answer):
            answer = await answer()
        return answer if isinstance(answer, Mock) else reply(answer)


@contextmanager
def fake_shipstation() -> Iterator[FakeShipStation]:
    fake = FakeShipStation()
    client = Mock(return_value=Mock(request=fake.request))
    with (
        patch("backend.blocks.shipstation._api.Requests", client),
        patch("backend.blocks.shipstation._api.sleep", fake.sleep),
        patch(
            "backend.blocks.shipstation._claim.get_redis_async",
            AsyncMock(return_value=fake.redis),
        ),
    ):
        yield fake


def credentials(key: str = LIVE_KEY) -> APIKeyCredentials:
    return TEST_CREDENTIALS.model_copy(
        update={"id": f"connection-{key}", "api_key": SecretStr(key)}
    )


async def run(block: Block, key: str = LIVE_KEY, **inputs: Any) -> dict[str, Any]:
    """The block's outputs as JSON, by way of `execute`, which checks its inputs."""
    return {
        name: to_jsonable_python(value)
        async for name, value in block.execute(
            {"credentials": TEST_CREDENTIALS_INPUT, **inputs},
            credentials=credentials(key),
            execution_context=ExecutionContext(),
        )
    }
