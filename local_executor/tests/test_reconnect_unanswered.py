"""A platform that is away is retried quickly while nothing answers.

A backend restarted on the same computer is back within seconds, but the
reconnect backoff had grown to a minute by then, so the shim stayed offline
for a minute or more after it. A connect that nothing answered (refused, or
closed unheard) is retried after a short wait; every other failure keeps the
long backoff.
"""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path
from typing import Any

import pytest
import websockets
from pydantic import ValidationError
from websockets.asyncio.client import connect

import autogpt_local_executor.daemon as daemon_module
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.daemon import ShimDaemon, _nothing_answered


def _invalid_message(cause: BaseException | None) -> websockets.exceptions.InvalidMessage:
    exc = websockets.exceptions.InvalidMessage("did not receive a valid HTTP response")
    exc.__cause__ = cause
    return exc


@pytest.mark.parametrize(
    "exc",
    [
        ConnectionRefusedError(61, "Connect call failed"),
        # What asyncio raises when localhost has two addresses and neither
        # answers: a plain OSError with no errno, as in the shim's log.
        OSError("Multiple exceptions: [Errno 61] Connect call failed ('::1', 8006, 0, 0)"),
        OSError(65, "No route to host"),
        socket.gaierror(8, "nodename nor servname provided"),
        _invalid_message(EOFError("connection closed while reading HTTP status line")),
        _invalid_message(ConnectionResetError("reset")),
    ],
    ids=["refused", "two-addresses", "no-route", "dns", "closed-unheard", "reset"],
)
def test_a_connect_nothing_answered(exc: BaseException) -> None:
    assert _nothing_answered(exc)


@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError("timed out during opening handshake"),
        _invalid_message(None),
        _invalid_message(ValueError("garbage")),
        websockets.exceptions.ConnectionClosedError(None, None),
        PermissionError(13, "Permission denied"),
        FileNotFoundError(2, "No such file"),
        RuntimeError("boom"),
    ],
    ids=[
        "handshake-timeout",
        "no-cause",
        "garbled-answer",
        "closed-after-handshake",
        "permission",
        "missing-file",
        "other",
    ],
)
def test_other_failures_keep_the_long_backoff(exc: BaseException) -> None:
    assert not _nothing_answered(exc)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def test_a_real_refused_connect_is_nothing_answered() -> None:
    """Whatever the system raises for a port nothing listens on."""
    with pytest.raises(Exception) as caught:  # noqa: PT011
        await connect(f"ws://localhost:{_free_port()}", open_timeout=5)

    assert _nothing_answered(caught.value)


async def test_a_real_connection_closed_unheard_is_nothing_answered() -> None:
    """A port forwarded before the program behind it is up: accepted, then
    closed with no HTTP answer."""

    async def close_at_once(_reader: Any, writer: asyncio.StreamWriter) -> None:
        writer.close()

    server = await asyncio.start_server(close_at_once, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        with pytest.raises(websockets.exceptions.InvalidMessage) as caught:
            await connect(f"ws://127.0.0.1:{port}", open_timeout=5)
    finally:
        server.close()
        await server.wait_closed()

    assert _nothing_answered(caught.value)


@pytest.fixture()
def shim_config(tmp_path: Path) -> ShimConfig:
    return ShimConfig(
        allowed_root=tmp_path / "workspace",
        audit_log_path=tmp_path / "audit.log",
        session_id="test-session",
        machine_id="test-machine",
        reconnect_jitter_seconds=0,
    )


class _Audit:
    def set_machine_id(self, _mid: str) -> None:
        pass

    def set_session_id(self, _sid: str) -> None:
        pass

    async def write(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def __getattr__(self, _name: str) -> Any:
        async def noop(*_args: Any, **_kwargs: Any) -> None:
            return None

        return noop


async def _delays_after(
    shim_config: ShimConfig, monkeypatch: pytest.MonkeyPatch, failures: list[BaseException]
) -> list[float]:
    """The waits the reconnect loop asks for, one per failure given."""
    daemon = ShimDaemon(shim_config, token_store=None, audit=_Audit())
    waits: list[float] = []
    calls = 0

    async def session() -> None:
        nonlocal calls
        calls += 1
        if calls <= len(failures):
            raise failures[calls - 1]
        daemon._running = False

    async def wait(delay: float) -> bool:
        waits.append(delay)
        return False

    monkeypatch.setattr(daemon, "_session", session)
    monkeypatch.setattr(daemon, "_wait_to_reconnect", wait)
    await asyncio.wait_for(daemon.run(), timeout=30)
    return waits


async def test_a_platform_that_is_away_is_retried_every_few_seconds(
    shim_config: ShimConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The log: 5.5, 3.5, 7.5, 8.5, 16, 35, 62, 62 s while the backend on
    this computer was restarting."""
    refused = [ConnectionRefusedError(61, "refused")] * 9

    waits = await _delays_after(shim_config, monkeypatch, refused)

    assert waits == [1, 2, 4, 5, 5, 5, 5, 5, 5]


async def test_a_wait_that_nothing_answered_never_passes_the_backoff(
    shim_config: ShimConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    shim_config.reconnect_max_delay = 3.0

    waits = await _delays_after(shim_config, monkeypatch, [OSError("refused")] * 5)

    assert waits == [1, 2, 3, 3, 3]


async def test_the_other_failures_keep_growing_to_the_cap(
    shim_config: ShimConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeouts = [TimeoutError("timed out during opening handshake")] * 8

    waits = await _delays_after(shim_config, monkeypatch, timeouts)

    assert waits == [1, 2, 4, 8, 16, 32, 60, 60]


async def test_an_error_in_a_connection_that_opened_keeps_the_long_backoff(
    shim_config: ShimConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OSError after the socket was up (a full disk on the audit log, a
    reset mid-session) is the session's, not the way to the platform's."""
    daemon = ShimDaemon(shim_config, token_store=None, audit=_Audit())
    waits: list[float] = []
    calls = 0

    async def session() -> None:
        nonlocal calls
        calls += 1
        if calls <= 7:
            daemon._connection_opened = True
            raise OSError(28, "No space left on device")
        daemon._running = False

    async def wait(delay: float) -> bool:
        waits.append(delay)
        return False

    monkeypatch.setattr(daemon, "_session", session)
    monkeypatch.setattr(daemon, "_wait_to_reconnect", wait)
    await asyncio.wait_for(daemon.run(), timeout=30)

    assert waits == [1, 2, 4, 8, 16, 32, 60]


async def test_a_failed_connect_after_a_failed_session_is_judged_by_itself(
    shim_config: ShimConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The flag is per try: a session that opened and failed must not make
    the refused connect after it look like one that opened."""
    daemon = ShimDaemon(shim_config, token_store=None, audit=_Audit())
    waits: list[float] = []
    calls = 0

    async def session() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            daemon._connection_opened = True
            raise TimeoutError("ping timeout")
        if calls <= 8:
            raise ConnectionRefusedError(61, "refused")
        daemon._running = False

    async def wait(delay: float) -> bool:
        waits.append(delay)
        return False

    monkeypatch.setattr(daemon, "_session", session)
    monkeypatch.setattr(daemon, "_wait_to_reconnect", wait)
    await asyncio.wait_for(daemon.run(), timeout=30)

    assert waits[1:] == [2, 4, 5, 5, 5, 5, 5]


def test_the_unanswered_delay_has_the_jitter_of_the_backoff(
    shim_config: ShimConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    shim_config.reconnect_jitter_seconds = 5.0
    shim_config.reconnect_unanswered_max_delay = 4.0
    daemon = ShimDaemon(shim_config, token_store=None, audit=_Audit())
    monkeypatch.setattr(daemon_module.random, "uniform", lambda low, high: high)

    assert daemon._unanswered_delay() == 9.0


def test_the_unanswered_delay_defaults_to_five_seconds(tmp_path: Path) -> None:
    assert ShimConfig(allowed_root=tmp_path).reconnect_unanswered_max_delay == 5.0


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), 86_401])
def test_the_unanswered_delay_is_a_real_delay(tmp_path: Path, value: float) -> None:
    """Zero is a tight loop, infinity a sleep that never ends."""
    with pytest.raises(ValidationError):
        ShimConfig(allowed_root=tmp_path, reconnect_unanswered_max_delay=value)
