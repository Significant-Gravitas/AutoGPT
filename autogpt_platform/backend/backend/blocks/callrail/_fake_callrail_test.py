"""A stand-in for CallRail's HTTP API that the other test files share."""

from collections.abc import Iterator
from contextlib import contextmanager
from inspect import iscoroutinefunction
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from pydantic_core import to_jsonable_python

from backend.blocks._base import Block
from backend.blocks.callrail._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.data.execution import ExecutionContext
from backend.util import json

BASE = "https://api.callrail.com/v3"
ACCOUNT_ID = "ACC8154748ae6bd4e278a7cddd38a662f4f"
OTHER_ACCOUNT_ID = "ACC8154748ae6bd4e278a7cddd38a662d4d"
ACCOUNT = f"/a/{ACCOUNT_ID}"
CALL_ID = "CAL8154748ae6bd4e278a7cddd38a662f4f"
CALL = f"{ACCOUNT}/calls/{CALL_ID}.json"


def reply(body: object, status: int = 200) -> Mock:
    response = Mock(status=status)
    response.content = body if isinstance(body, bytes) else json.dumps(body).encode()
    return response


def accounts(*names_and_ids: tuple[str, str], total: int | None = None) -> dict:
    listed = [{"name": name, "id": one} for name, one in names_and_ids]
    return {
        "accounts": listed,
        "total_records": len(listed) if total is None else total,
    }


class FakeCallRail:
    """Answers each "METHOD /path" with its queued replies, in order; the last
    one repeats. The key reaches one account unless a test says otherwise."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.sleep = AsyncMock()
        self._replies: dict[str, list[Any]] = {}
        self.on("GET /a.json", accounts(("Patel Marketing", ACCOUNT_ID)))

    def on(self, route: str, *replies: Any) -> None:
        self._replies[route] = list(replies)

    def sent(self, route: str) -> list[dict[str, Any]]:
        return [call for name, call in self.calls if name == route]

    def params(self, route: str) -> dict[str, str]:
        """What the only request to a route asked for."""
        [call] = self.sent(route)
        return dict(call["params"])

    async def request(self, method: str, url: str, **kwargs: Any) -> Mock:
        assert url.startswith(BASE)
        route = f"{method} {url.removeprefix(BASE)}"
        self.calls.append((route, kwargs))
        assert route in self._replies, f"unexpected call: {route}"
        queue = self._replies[route]
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        if iscoroutinefunction(answer):
            answer = await answer(dict(kwargs["params"]))
        return answer if isinstance(answer, Mock) else reply(answer)


@contextmanager
def fake_callrail() -> Iterator[FakeCallRail]:
    fake = FakeCallRail()
    client = Mock(return_value=Mock(request=fake.request))
    with (
        patch("backend.blocks.callrail._api.Requests", client),
        patch("backend.blocks.callrail._api.sleep", fake.sleep),
    ):
        yield fake
        # Only one try: a second one could make the same change twice.
        one_try = {"raise_for_status": False, "retry_max_attempts": 1}
        assert all(call.kwargs == one_try for call in client.call_args_list)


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
