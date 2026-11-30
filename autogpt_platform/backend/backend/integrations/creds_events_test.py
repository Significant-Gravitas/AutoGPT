"""Tests for the credentials-changed bus — the cross-process half of invalidation."""

import asyncio
import contextlib
import itertools
import logging
import socket
import subprocess
import sys
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from backend.data.model import OAuth2Credentials
from backend.data.sharded_pubsub import ShardedSubscription
from backend.integrations.creds_events import (
    CREDS_CHANGED_CHANNEL,
    CredentialsChangedEvent,
    listen_creds_changed,
    publish_creds_changed,
)
from backend.integrations.creds_manager import IntegrationCredentialsManager

_USER = "user-creds-events-test"


@pytest.mark.asyncio
async def test_publish_spublishes_on_the_broadcast_channel():
    cluster = MagicMock()
    cluster.execute_command = AsyncMock()

    with patch("backend.data.event_bus.redis.get_redis_async", return_value=cluster):
        await publish_creds_changed(_USER, "github")

    command, channel, message = cluster.execute_command.await_args[0]
    assert command == "SPUBLISH"
    assert channel == f"creds_changed/{CREDS_CHANGED_CHANNEL}"
    assert _USER in message and "github" in message


@pytest.mark.asyncio
async def test_a_dead_redis_does_not_fail_the_credential_write():
    """A write is durable before it is announced, so a broadcast failure must
    stay non-fatal — loudly, since the fallback is then the 60 s TTL."""
    manager = IntegrationCredentialsManager()
    manager.store = MagicMock()
    manager.store.update_creds = AsyncMock()
    manager._locked = lambda *args, **kwargs: contextlib.nullcontext()

    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append
    bus_logger = logging.getLogger("backend.data.event_bus")
    bus_logger.addHandler(handler)
    try:
        with patch(
            "backend.data.event_bus.redis.get_redis_async",
            side_effect=ConnectionError("redis down"),
        ):
            await manager.update(_USER, _oauth_creds())
    finally:
        bus_logger.removeHandler(handler)

    manager.store.update_creds.assert_awaited_once()
    assert [r for r in records if r.levelno >= logging.ERROR and r.exc_info]


@pytest.mark.asyncio
async def test_credential_write_publishes_creds_changed():
    """Every write through the manager announces itself, hook or no hook."""
    manager = IntegrationCredentialsManager()
    manager.store = MagicMock()
    manager.store.update_creds = AsyncMock()
    manager._locked = lambda *args, **kwargs: contextlib.nullcontext()

    with patch(
        "backend.integrations.creds_manager.publish_creds_changed",
        new_callable=AsyncMock,
    ) as publish:
        await manager.update(_USER, _oauth_creds())

    publish.assert_awaited_once_with(_USER, "github")


@pytest.mark.parametrize(
    "module", ["backend.api.rest_api", "backend.copilot.executor.manager"]
)
def test_every_process_holding_the_cache_broadcasts_its_writes(module: str):
    """The regression: the API server and the copilot executor each hold their
    own copy of the token cache, so the in-process hook only ever evicts the
    writer's copy and the OAuth callback could not reach the executor's."""
    result = subprocess.run(
        [sys.executable, "-c", _PROCESS_PROBE.replace("__MODULE__", module)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "cache=True hook=True published=('user-1', 'github')" in result.stdout


def _has_live_cluster() -> bool:
    """Probe the socket, not ``redis_client.connect()``: this runs at collection
    time and that helper retries a dead host for ~45 minutes before giving up."""
    from backend.data import redis_client

    try:
        socket.create_connection((redis_client.HOST, redis_client.PORT), 1).close()
    except OSError:
        return False
    return True


@pytest.mark.asyncio
@pytest.mark.skipif(
    not _has_live_cluster(),
    reason="local redis cluster not reachable; skip creds-changed round trip",
)
async def test_publish_reaches_a_subscriber_in_another_event_loop(
    monkeypatch: pytest.MonkeyPatch, backend_warnings: list[logging.LogRecord]
):
    from backend.data import redis_client

    redis_client.get_redis.cache_clear()
    redis_client._async_clients.clear()

    loop = asyncio.get_running_loop()
    started = loop.time()
    seen: list[str] = []
    published = 0

    def note(what: str) -> None:
        seen.append(f"{loop.time() - started:.1f} s: {what}")

    _note_the_listeners_stream(monkeypatch, note)
    received: list[CredentialsChangedEvent] = []

    async def consume() -> None:
        async for event in listen_creds_changed():
            if event is not None:
                received.append(event)
                return

    async def publish() -> None:
        # A publish before the subscription is confirmed is dropped, and a
        # None can also follow a failed attempt: publish until it arrives.
        nonlocal published
        while True:
            await publish_creds_changed(_USER, "github")
            published += 1
            await asyncio.sleep(0.1)

    listener = asyncio.create_task(consume())
    publisher = asyncio.create_task(publish())
    try:
        # The event usually arrives within a second. The wait returns at its
        # timeout whatever the two are doing, with no cancel to lose: a first
        # publish can spend about 48 minutes reconnecting through conn_retry,
        # and on Python 3.11 redis-py's wait_for can drop a cancel.
        await asyncio.wait(
            {listener, publisher}, timeout=30, return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        problems = await _stop({listener: "the listener", publisher: "the publisher"})
        # A publisher still stuck after both cancels can hold the lock this
        # needs. Async tests share one session-scoped loop, so with a bound
        # the test reports that first, and a hang moves to session teardown.
        problems += await _within(redis_client.disconnect_async(), "the disconnect")

    saw = _what_happened(seen, published, backend_warnings)
    assert not problems, f"{'; '.join(problems)}. {saw}"
    assert received, (
        f"no creds-changed event for {_USER}/github reached the listener "
        f"in 30 s. {saw}"
    )
    assert received[0].user_id == _USER


async def _stop(tasks: dict[asyncio.Task, str]) -> list[str]:
    """Cancel the tasks and wait for them, at most 5 s at a time, cancelling
    once more any that ignored the first cancel, as one whose cancel Python
    3.11's wait_for dropped does. Returns what went wrong: a task still
    running after both, or one that ended with an error."""
    running = set(tasks)
    for _ in range(2):
        for task in running:
            task.cancel()
        _, running = await asyncio.wait(running, timeout=5)
        if not running:
            break
    problems = [f"{tasks[task]} still ran after two cancels" for task in running]
    for task in tasks.keys() - running:
        if not task.cancelled() and (error := task.exception()) is not None:
            problems.append(f"{tasks[task]} raised {error!r}")
    return problems


async def _within(work: Coroutine[Any, Any, None], what: str) -> list[str]:
    """Run *work* as a task for at most 5 s, then stop it as ``_stop`` does
    if it is still running. Returns what went wrong."""
    task = asyncio.create_task(work)
    done, _ = await asyncio.wait({task}, timeout=5)
    if not done:
        return [f"{what} took over 5 s", *await _stop({task: what})]
    if not task.cancelled() and (error := task.exception()) is not None:
        return [f"{what} raised {error!r}"]
    return []


@pytest.fixture
def backend_warnings() -> Iterator[list[logging.LogRecord]]:
    """The warnings and errors backend modules log during the test."""
    records: list[logging.LogRecord] = []
    handler = logging.Handler(logging.WARNING)
    handler.emit = records.append
    backend_logger = logging.getLogger("backend")
    backend_logger.addHandler(handler)
    yield records
    backend_logger.removeHandler(handler)


def _note_the_listeners_stream(
    monkeypatch: pytest.MonkeyPatch, note: Callable[[str], None]
) -> None:
    """Note each subscription the listener opens and each message its stream
    reads, so a round trip that fails can say what the listener saw."""
    real_open = ShardedSubscription.open
    real_messages = ShardedSubscription.messages

    async def open_noting(channel: str) -> ShardedSubscription:
        subscription = await real_open(channel)
        note(f"subscribed to {channel}")
        return subscription

    async def messages_noting(
        self: ShardedSubscription,
    ) -> AsyncIterator[dict[str, Any]]:
        async with contextlib.aclosing(real_messages(self)) as messages:
            async for message in messages:
                note(f"{message['type']} on {message['channel']}")
                yield message

    monkeypatch.setattr(ShardedSubscription, "open", open_noting)
    monkeypatch.setattr(ShardedSubscription, "messages", messages_noting)


def _what_happened(
    seen: list[str], published: int, warnings: list[logging.LogRecord]
) -> str:
    logged = [
        f"{record.name}: {record.getMessage()}"
        + (f" ({record.exc_info[1]!r:.200})" if record.exc_info else "")
        for record in warnings
    ]
    return (
        f"The listener saw: {_listed(seen) or 'nothing'}. "
        f"Publishes that returned: {published}. "
        f"The backend logged: {_listed(logged) or 'no warnings'}."
    )


def _listed(lines: list[str], shown: int = 20) -> str:
    """The lines in order, with a run of the same line given once, counted."""
    runs = [(line, len(list(group))) for line, group in itertools.groupby(lines)]
    listed = "; ".join(
        line if count == 1 else f"{line} ({count} times)"
        for line, count in runs[:shown]
    )
    if len(runs) <= shown:
        return listed
    return f"{listed}; and {len(runs) - shown} more"


def _oauth_creds(token: str = "tok") -> OAuth2Credentials:
    return OAuth2Credentials(
        id="creds-oauth2",
        provider="github",
        title="Test OAuth",
        access_token=SecretStr(token),
        refresh_token=SecretStr("test-refresh"),
        access_token_expires_at=None,
        refresh_token_expires_at=None,
        scopes=[],
    )


_PROCESS_PROBE = """
import asyncio
import sys
from unittest.mock import AsyncMock, patch

import __MODULE__  # noqa: F401 - the process under test loads this
import backend.integrations.creds_manager as cm

with patch.object(cm, "publish_creds_changed", new_callable=AsyncMock) as publish:
    asyncio.run(cm._invoke_creds_changed_hook("user-1", "github"))

cached = "backend.copilot.integration_creds" in sys.modules
print(
    "cache=" + str(cached)
    + " hook=" + str(cm._on_creds_changed is not None)
    + " published=" + str(publish.await_args[0])
)
"""
