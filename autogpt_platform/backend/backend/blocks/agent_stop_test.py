"""Stopping a sub-run sends each database call as often as its answer needs,
and no more: the database manager's client sends a call again when its
answer was lost, and nothing around it sends the stop again on top."""

import asyncio
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import httpx
import pytest

from backend.blocks.agent import AgentExecutorBlock
from backend.data.db_manager import DatabaseManagerAsyncClient
from backend.executor import utils as execution_utils
from backend.util import service as service_module
from backend.util.exceptions import NotFoundError
from backend.util.service import get_service_client

Answer = Callable[[httpx.Request], httpx.Response]


def _lost(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadError("connection reset", request=request)


def _no_such_run(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text="null")


def _a_bug(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        500, json={"type": "RuntimeError", "module": "builtins", "args": ["a bug"]}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answers, raised, sends",
    [
        pytest.param([_lost, _no_such_run], NotFoundError, 2, id="a-lost-answer"),
        pytest.param([_a_bug], RuntimeError, 1, id="a-server-error"),
    ],
)
async def test_a_stop_sends_its_call_only_as_often_as_the_answer_needs(
    database_manager_answering, answers: list[Answer], raised, sends
):
    """A lost answer makes two sends, the second answered; a 500 is the
    call's answer, sent once. Tried again around them, the stop would send
    each call that many times more."""
    sent = await database_manager_answering(answers)

    with pytest.raises(raised):
        await AgentExecutorBlock()._stop(
            graph_exec_id="child-exec-1", user_id="user-1", logger=MagicMock()
        )

    assert sent == ["/get_graph_execution_meta"] * sends


@pytest.fixture
async def database_manager_answering(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[Callable[[list[Answer]], Any]]:
    """Answer the executor's database manager calls with the next of the
    answers given, the last again once they run out, through the real
    retrying client, sending a call again without a wait; and keep the path
    of each call sent."""
    monkeypatch.setattr(service_module, "api_comm_max_wait", 0)
    client = get_service_client(DatabaseManagerAsyncClient, request_retry=True)
    monkeypatch.setattr(
        execution_utils, "prisma", SimpleNamespace(is_connected=lambda: False)
    )
    monkeypatch.setattr(
        execution_utils, "get_database_manager_async_client", lambda *_a: client
    )
    sent: list[str] = []

    async def answering(answers: list[Answer]) -> list[str]:
        def answer(request: httpx.Request) -> httpx.Response:
            sent.append(request.url.path)
            return answers[min(len(sent), len(answers)) - 1](request)

        inner = cast(Any, client)
        inner._async_clients[asyncio.get_running_loop()] = httpx.AsyncClient(
            transport=httpx.MockTransport(answer), base_url=inner.base_url
        )
        return sent

    try:
        yield answering
    finally:
        await cast(Any, client).aclose()
