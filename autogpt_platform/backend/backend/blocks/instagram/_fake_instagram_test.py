"""A stand-in for Instagram's HTTP API that the other test files share."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from pydantic_core import to_jsonable_python

from backend.blocks._base import Block
from backend.blocks.instagram._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.data.execution import ExecutionContext
from backend.data.model import OAuth2Credentials
from backend.util import json

GRAPH = "https://graph.facebook.com/v27.0"
ACCOUNT_ID = TEST_CREDENTIALS.metadata["accounts"][0]["id"]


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


class FakeInstagram:
    """Answers each "METHOD url" with its queued replies, in order."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.client = Mock(
            return_value=Mock(request=AsyncMock(side_effect=self._answer))
        )
        self._replies: dict[str, list[Any]] = {}

    def on(self, route: str, *replies: Any) -> None:
        self._replies[route] = list(replies)

    def sent(self, route: str) -> list[dict[str, Any]]:
        return [call for name, call in self.calls if name == route]

    async def _answer(self, method: str, url: str, **kwargs: Any) -> Mock:
        route = f"{method} {url.replace(GRAPH, '')}"
        self.calls.append((route, kwargs))
        assert self._replies.get(route), f"unexpected call: {route}"
        answer = self._replies[route].pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, Mock) else reply(answer)


@contextmanager
def fake_instagram() -> Iterator[FakeInstagram]:
    fake = FakeInstagram()
    with patch("backend.blocks.instagram._api.Requests", fake.client):
        yield fake


async def run(
    block: Block, credentials: OAuth2Credentials = TEST_CREDENTIALS, **inputs: Any
) -> list[tuple[str, Any]]:
    """The block's outputs as JSON, by way of `execute`, which checks its inputs."""
    return [
        (name, to_jsonable_python(value))
        async for name, value in block.execute(
            {"credentials": TEST_CREDENTIALS_INPUT, **inputs},
            credentials=credentials,
            execution_context=ExecutionContext(),
        )
    ]
