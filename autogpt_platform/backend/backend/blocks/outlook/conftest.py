"""A stand-in for Microsoft Graph, reached where the client sends requests."""

import re
from typing import Any
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, unquote, urlsplit

import pytest
from pydantic import BaseModel

from backend.blocks._base import Block
from backend.blocks.outlook._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.data.execution import ExecutionContext
from backend.data.model import OAuth2Credentials
from backend.util import json


class Call(BaseModel):
    method: str
    url: str
    path: str
    query: dict[str, str]
    headers: dict[str, str]
    body: Any = None
    data: bytes | None = None


class FakeGraph:
    """Answers each call from the replies given for its method and path, in
    order, repeating the last. A call nobody expected fails the test."""

    def __init__(self):
        self.calls: list[Call] = []
        self.waits: list[float] = []
        self._routes: list[tuple[str, str, list[Any]]] = []

    def on(self, method: str, path: str, *replies: Any) -> None:
        self._routes.append((method, path, list(replies) or [reply({})]))

    async def request(self, method: str, url: str, **kwargs: Any) -> Any:
        assert kwargs["allow_redirects"] is False
        assert kwargs["timeout"].total
        parts = urlsplit(url)
        path = unquote(parts.path.removeprefix("/v1.0"))
        self.calls.append(
            Call(
                method=method,
                url=url,
                path=path,
                query={k: v[0] for k, v in parse_qs(parts.query).items()},
                headers=kwargs["headers"],
                body=kwargs.get("json"),
                data=kwargs.get("data"),
            )
        )
        for route_method, pattern, replies in self._routes:
            if route_method == method and re.fullmatch(pattern, path):
                answer = replies.pop(0) if len(replies) > 1 else replies[0]
                if isinstance(answer, Exception):
                    raise answer
                return answer
        raise AssertionError(f"Unexpected call: {method} {path}")

    def sent(self, method: str) -> list[str]:
        return [call.path for call in self.calls if call.method == method]

    def only(self, method: str, path: str) -> Call:
        (call,) = [c for c in self.calls if (c.method, c.path) == (method, path)]
        return call


def reply(
    body: Any = None, status: int = 200, headers: dict[str, str] | None = None
) -> Mock:
    content = b"" if body is None else json.dumps(body).encode()
    return Mock(
        ok=200 <= status < 300, status=status, headers=headers or {}, content=content
    )


def refusal(status: int, code: str, message: str = "Secret detail") -> Mock:
    return reply({"error": {"code": code, "message": message}}, status)


def listing(*items: dict, next_link: str | None = None) -> Mock:
    more = {"@odata.nextLink": next_link} if next_link else {}
    return reply({"value": list(items), **more})


@pytest.fixture
def graph():
    fake = FakeGraph()
    waiting = AsyncMock(side_effect=lambda seconds: fake.waits.append(seconds))
    with (
        patch(
            "backend.blocks.outlook._api.Requests",
            side_effect=lambda **options: _client(fake, options),
        ),
        patch("backend.blocks.outlook._api.sleep", waiting),
    ):
        yield fake


def _client(fake: FakeGraph, options: dict[str, Any]) -> Mock:
    # The client's own loop does the retrying, so nothing below it may.
    assert options == {"raise_for_status": False, "retry_max_attempts": 1}
    return Mock(request=fake.request)


async def run_block(
    block: Block,
    zone: str = "America/New_York",
    credentials: OAuth2Credentials = TEST_CREDENTIALS,
    node_exec_id: str = "",
    **inputs: Any,
) -> dict[str, Any]:
    """The block's outputs by name; the last one wins for a repeated name."""
    context = ExecutionContext(
        user_id="user-1", graph_exec_id="outlook-test-run", user_timezone=zone
    )
    return {
        name: value
        async for name, value in block.execute(
            {"credentials": TEST_CREDENTIALS_INPUT, **inputs},
            credentials=credentials,
            execution_context=context,
            node_exec_id=node_exec_id,
        )
    }
