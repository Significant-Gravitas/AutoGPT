"""A RabbitMQ connection closes with the event loop it was opened on.

Every backend service stops on each deploy, and a publisher it cached
(``backend.util.clients``) is never disconnected. A connection still open when
the service's loop closes has its tasks destroyed at exit, with "Event loop is
closed" tracebacks that Error Reporting files as new errors. The service test
needs a broker and skips without one; the rest stand in for the connection.
"""

import asyncio
import gc
import threading
import weakref
from collections.abc import Coroutine
from typing import Any, TypeVar
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.data import rabbitmq
from backend.data.rabbitmq import AsyncRabbitMQ, RabbitMQConfig
from backend.util.clients import get_async_notification_queue
from backend.util.process import AppProcess
from backend.util.service import AppService
from backend.util.settings import Config
from backend.util.testing import is_tcp_port_reachable

_config = Config()

T = TypeVar("T")


class _PublishingService(AppService):
    @classmethod
    def get_port(cls) -> int:
        return 0


@pytest.mark.skipif(
    not is_tcp_port_reachable(_config.rabbitmq_host, _config.rabbitmq_port),
    reason="RabbitMQ is not reachable",
)
def test_a_service_that_published_stops_with_no_rabbitmq_task_left(mocker):
    mocker.patch.object(AppProcess, "cleanup")
    service = _PublishingService()
    loop = service.shared_event_loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=service._run_shared_event_loop, daemon=True)
    loop_thread.start()
    try:
        _run_on(loop, get_async_notification_queue())
        tasks = _run_on(loop, _other_tasks())
    finally:
        service.cleanup()
        loop_thread.join(timeout=30)

    assert tasks, "the publisher's connection runs tasks of its own"
    assert loop.is_closed()
    assert [task for task in tasks if not task.done()] == []


def _run_on(loop: asyncio.AbstractEventLoop, coroutine: Coroutine[Any, Any, T]) -> T:
    return asyncio.run_coroutine_threadsafe(coroutine, loop).result(timeout=30)


async def _other_tasks() -> set[asyncio.Task]:
    return asyncio.all_tasks() - {asyncio.current_task()}


_NO_INFRASTRUCTURE = RabbitMQConfig(exchanges=[], queues=[])


@pytest.fixture
def connection(mocker) -> MagicMock:
    """The connection ``aio_pika.connect_robust`` hands ``AsyncRabbitMQ.connect``."""
    channel = MagicMock(is_closed=False)
    channel.set_qos = AsyncMock()
    connection = MagicMock(is_closed=False)
    connection.channel = AsyncMock(return_value=channel)
    connection.close = AsyncMock()
    mocker.patch(
        "backend.data.rabbitmq.aio_pika.connect_robust",
        AsyncMock(return_value=connection),
    )
    return connection


def test_a_connection_closes_when_its_loop_shuts_down(connection: MagicMock):
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(AsyncRabbitMQ(_NO_INFRASTRUCTURE).connect())
        connection.close.assert_not_awaited()

        loop.run_until_complete(loop.shutdown_asyncgens())
    finally:
        loop.close()

    connection.close.assert_awaited_once()


def test_a_connection_the_client_closes_is_not_kept_by_its_loop(mocker):
    opened: list[weakref.ref] = []

    async def connect_robust(**_kwargs) -> _Connection:
        connection = _Connection()
        opened.append(weakref.ref(connection))
        return connection

    mocker.patch("backend.data.rabbitmq.aio_pika.connect_robust", connect_robust)
    client = AsyncRabbitMQ(_NO_INFRASTRUCTURE)
    loop = asyncio.new_event_loop()
    try:
        for _ in range(3):
            loop.run_until_complete(client.connect())
            loop.run_until_complete(client.disconnect())
        gc.collect()

        assert [ref() for ref in opened] == [None, None, None]
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


class _Connection:
    """Closes as aio_pika's does; a mock would keep every call made to it."""

    def __init__(self) -> None:
        self.is_closed = False

    async def channel(self) -> MagicMock:
        channel = MagicMock(is_closed=False)
        channel.set_qos = AsyncMock()
        channel.close = AsyncMock()
        return channel

    async def close(self) -> None:
        self.is_closed = True


async def _never_returns(*_args, **_kwargs) -> None:
    await asyncio.Event().wait()


@pytest.mark.parametrize(
    "close",
    [
        pytest.param(ConnectionResetError("connection reset"), id="close fails"),
        pytest.param(_never_returns, id="close never returns"),
    ],
)
def test_a_connection_that_will_not_close_only_logs_a_warning(
    connection: MagicMock,
    close,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """The loop still shuts down, and reports nothing to its exception
    handler, which logs an error: that is what Error Reporting files."""
    monkeypatch.setattr(rabbitmq, "LOOP_SHUTDOWN_CLOSE_TIMEOUT", 0.05)
    connection.close.side_effect = close
    reported: list[dict] = []
    loop = asyncio.new_event_loop()
    loop.set_exception_handler(lambda _loop, context: reported.append(context))
    try:
        loop.run_until_complete(AsyncRabbitMQ(_NO_INFRASTRUCTURE).connect())
        loop.run_until_complete(asyncio.wait_for(loop.shutdown_asyncgens(), 30))
    finally:
        loop.close()

    assert reported == []
    assert "Could not close a RabbitMQ connection at loop shutdown" in caplog.text
