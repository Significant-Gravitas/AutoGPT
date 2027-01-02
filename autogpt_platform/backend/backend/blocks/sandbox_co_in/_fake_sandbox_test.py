"""A stand-in for Sandbox's HTTP API that the other test files share."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import Mock, patch

import pytest
from pydantic import SecretStr
from pydantic_core import to_jsonable_python

from backend.blocks._base import Block
from backend.blocks.sandbox_co_in._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
)
from backend.blocks.sandbox_co_in._errors import SandboxError
from backend.data.execution import ExecutionContext
from backend.sdk import UserPasswordCredentials
from backend.util import json
from backend.util.exceptions import BlockExecutionError, BlockUnknownError
from backend.util.request import HTTPServerError

TEST_HOST = "https://test-api.sandbox.co.in"
LIVE_HOST = "https://api.sandbox.co.in"
SIGN_IN = "POST /authenticate"
# Shaped like Sandbox's tokens, which are JWTs, and made up.
TOKEN = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.bm90LWEtcmVhbC1zaWduYXR1cmU"  # pragma: allowlist secret
TRANSACTION_ID = "3a31716a-6a4d-4670-83fe-849d8209e35a"
LIVE_CREDENTIALS = UserPasswordCredentials(
    id="6f5a1c1e-7f0b-4b3e-9d57-2d3b8f0c4a11",
    provider="sandbox_co_in",
    title="Mock Sandbox.co.in live key",
    username=SecretStr("key_live_mock"),
    password=SecretStr("secret_live_mock"),  # pragma: allowlist secret
)


def envelope(data: Any, code: int = 200) -> dict[str, Any]:
    return {"code": code, "data": data, "timestamp": 1, "transaction_id": "t"}


def refusal(code: int, message: str) -> dict[str, Any]:
    return {
        "code": code,
        "message": message,
        "timestamp": 1,
        "transaction_id": TRANSACTION_ID,
    }


def reply(body: object, status: int = 200) -> Mock:
    response = Mock(status=status, ok=200 <= status < 300)
    response.content = body if isinstance(body, bytes) else json.dumps(body).encode()
    return response


class FakeSandbox:
    """Answers each "METHOD /path" with its queued replies, in order; the last
    one repeats. Signing in works unless a test says otherwise."""

    def __init__(self, host: str) -> None:
        self.host = host
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._replies: dict[str, list[Any]] = {}
        self.on(SIGN_IN, envelope({"access_token": TOKEN}))

    def on(self, route: str, *replies: Any) -> None:
        self._replies[route] = list(replies)

    def sent(self, route: str) -> list[dict[str, Any]]:
        return [call for name, call in self.calls if name == route]

    def only(self, route: str) -> dict[str, Any]:
        [call] = self.sent(route)
        return call

    async def request(self, method: str, url: str, **kwargs: Any) -> Mock:
        assert url.startswith(self.host), f"went to {url}, not {self.host}"
        route = f"{method} {url.removeprefix(self.host)}"
        self.calls.append((route, kwargs))
        assert route in self._replies, f"unexpected call: {route}"
        queue = self._replies[route]
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, Mock) else reply(answer)


@contextmanager
def fake_sandbox(host: str = TEST_HOST) -> Iterator[FakeSandbox]:
    fake = FakeSandbox(host)
    client = Mock(return_value=Mock(request=fake.request))
    with patch("backend.blocks.sandbox_co_in._api.Requests", client):
        yield fake
    # One try each, as a second could spend credits twice, and no redirects,
    # as every request carries the key.
    one_try = {"raise_for_status": False, "retry_max_attempts": 1}
    assert all(call.kwargs == one_try for call in client.call_args_list)
    assert all(call["allow_redirects"] is False for _, call in fake.calls)


async def run(
    block: Block,
    credentials: UserPasswordCredentials = TEST_CREDENTIALS,
    **inputs: Any,
) -> dict[str, Any]:
    """The block's outputs as JSON, by way of `execute`, which checks its inputs."""
    return {
        name: to_jsonable_python(value)
        async for name, value in block.execute(
            {"credentials": TEST_CREDENTIALS_INPUT, **inputs},
            credentials=credentials,
            execution_context=ExecutionContext(),
        )
    }


@contextmanager
def refused(status: int, match: str) -> Iterator[None]:
    """A block run Sandbox refused: the user's to fix, caused by a SandboxError
    with *status*."""
    with pytest.raises(BlockExecutionError, match=match) as failed:
        yield
    assert isinstance(failed.value.__cause__, SandboxError)
    assert failed.value.__cause__.status_code == status


@contextmanager
def service_fault(status: int, match: str) -> Iterator[None]:
    """A block run that failed on Sandbox's side: a platform fault, caused by an
    HTTPServerError with *status*."""
    with pytest.raises(BlockUnknownError, match=match) as failed:
        yield
    assert isinstance(failed.value.__cause__, HTTPServerError)
    assert failed.value.__cause__.status_code == status
