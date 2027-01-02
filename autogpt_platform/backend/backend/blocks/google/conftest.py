"""Fixtures for the Google Business Profile block tests."""

import json
from collections import defaultdict
from typing import Any

import pytest

from backend.blocks._base import Block
from backend.blocks.google._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.google._business_profile_api import RawReply
from backend.data.execution import ExecutionContext


class FakeGoogle:
    """Stands in for Google's Business Profile APIs and records each request.

    ``routes`` maps (method, URL) to a reply: a JSON object, a ``RawReply`` for
    an error, a list of either, answered one per request in order, or a
    function of the request's parameters that returns one.
    """

    def __init__(self) -> None:
        self.routes: dict[tuple[str, str], Any] = {}
        self.calls: list[dict[str, Any]] = []

    async def send(
        self, method: str, url: str, credentials: Any, **kwargs: Any
    ) -> RawReply:
        self.calls.append({"method": method, "url": url, **kwargs})
        reply = self.routes[(method, url)]
        if isinstance(reply, list):
            reply = reply.pop(0)
        if callable(reply):
            reply = reply(kwargs.get("params") or {})
        if isinstance(reply, RawReply):
            return reply
        return RawReply(status=200, content=json.dumps(reply).encode())

    def sent(self, method: str, url: str) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["method"] == method and c["url"] == url]


@pytest.fixture
def fake_google(monkeypatch: pytest.MonkeyPatch) -> FakeGoogle:
    fake = FakeGoogle()
    monkeypatch.setattr("backend.blocks.google._business_profile_api._send", fake.send)
    return fake


async def run_block(block: Block, **fields: Any) -> dict[str, list[Any]]:
    """Run a block on the test credentials; every output, by name."""
    input_data = block.input_schema.model_validate(
        {"credentials": TEST_CREDENTIALS_INPUT, **fields}
    )
    outputs: dict[str, list[Any]] = defaultdict(list)
    async for name, value in block.run(
        input_data, credentials=TEST_CREDENTIALS, execution_context=ExecutionContext()
    ):
        outputs[name].append(value)
    return outputs


@pytest.fixture
def run() -> Any:
    return run_block
