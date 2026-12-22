"""A platform that is away is retried quickly while nothing answers.

A backend restarted on the same computer is back within seconds, but the
reconnect backoff had grown to a minute by then, so the shim stayed offline
for a minute or more after it. A connect that nothing answered (refused, or
closed unheard) is retried after a short wait; every other failure keeps the
long backoff.
"""

from __future__ import annotations

import asyncio
import json
import socket
import ssl
from pathlib import Path
from typing import Any

import pytest
import websockets
from pydantic import ValidationError
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

import autogpt_local_executor.daemon as daemon_module
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.daemon import ShimDaemon, _nothing_answered
from autogpt_local_executor.local_state import CONNECTED
from autogpt_local_executor.protocol import now_ts


def _invalid_message(cause: BaseException | None) -> websockets.exceptions.InvalidMessage:
    exc = websockets.exceptions.InvalidMessage("did not receive a valid HTTP response")
    exc.__cause__ = cause
    return exc


def _eof(what: str, after_bytes: int) -> EOFError:
    """The EOFError websockets raises when the connection closes while it
    reads `what`, as it chains the reader's own count of what came."""
    eof = EOFError(f"connection closed while reading {what}")
    eof.__cause__ = EOFError(f"stream ends after {after_bytes} bytes, before end of line")
    return eof


@pytest.mark.parametrize(
    "exc",
    [
        ConnectionRefusedError(61, "Connect call failed"),
        # What asyncio raises when localhost has two addresses and neither
        # answers: a plain OSError with no errno, as in the shim's log.
        OSError("Multiple exceptions: [Errno 61] Connect call failed ('::1', 8006, 0, 0)"),
        OSError(65, "No route to host"),
        socket.gaierror(8, "nodename nor servname provided"),
        _invalid_message(_eof("HTTP status line", 0)),
        _eof("HTTP status line", 0),
    ],
    ids=["refused", "two-addresses", "no-route", "dns", "closed-unheard", "eof-direct"],
)
def test_a_connect_nothing_answered(exc: BaseException) -> None:
    assert _nothing_answered(exc)


@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError("timed out during opening handshake"),
        _invalid_message(None),
        _invalid_message(ValueError("garbage")),
        # Something answered, if not all of it: half a status line, half the
        # headers, a body that stops short of its Content-Length.
        _invalid_message(_eof("HTTP status line", 11)),
        _invalid_message(_eof("HTTP headers", 0)),
        _invalid_message(EOFError("stream ends after 4 bytes, expected 10 bytes")),
        _invalid_message(EOFError("connection closed while reading HTTP status line")),
        _invalid_message(ConnectionResetError("reset")),
        EOFError("connection closed while reading HTTP headers"),
        ssl.SSLError("handshake failure"),
        ssl.SSLCertVerificationError("certificate verify failed"),
        websockets.exceptions.ConnectionClosedError(None, None),
        PermissionError(13, "Permission denied"),
        FileNotFoundError(2, "No such file"),
        RuntimeError("boom"),
    ],
    ids=[
        "handshake-timeout",
        "no-cause",
        "garbled-answer",
        "half-a-status-line",
        "half-the-headers",
        "cut-off-body",
        "eof-with-no-byte-count",
        "reset-after-handshake-start",
        "direct-eof-mid-headers",
        "tls-failure",
        "rejected-certificate",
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


async def test_a_real_truncated_http_answer_is_an_answer() -> None:
    """A 503 cut off inside its body came from a platform that is there."""

    async def cut_off(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 10\r\n\r\nbusy")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(cut_off, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        with pytest.raises((websockets.exceptions.InvalidMessage, EOFError)) as caught:
            await connect(f"ws://127.0.0.1:{port}", open_timeout=5)
    finally:
        server.close()
        await server.wait_closed()

    assert not _nothing_answered(caught.value)


async def test_a_real_connection_closed_unheard_is_nothing_answered() -> None:
    """A port forwarded before the program behind it is up: accepted, then
    closed with no HTTP answer."""

    async def close_at_once(_reader: Any, writer: asyncio.StreamWriter) -> None:
        writer.close()

    server = await asyncio.start_server(close_at_once, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        with pytest.raises((websockets.exceptions.InvalidMessage, EOFError)) as caught:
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
        # The short wait is for a platform on this computer.
        platform_url="http://localhost:8006",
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


async def test_an_oserror_after_a_real_handshake_keeps_the_long_backoff(
    shim_config: ShimConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The production session marks the socket open; an OSError after that
    handshake is not a connect nothing answered."""

    async def platform(ws: Any) -> None:
        hello = json.loads(await ws.recv())
        await ws.send(
            json.dumps(
                {
                    "type": "HELLO_ACK",
                    "id": hello["id"],
                    "ts": now_ts(),
                    "payload": {
                        "session_id": "test-session",
                        "granted_capabilities": hello["payload"].get("capabilities") or [],
                    },
                }
            )
        )
        await asyncio.sleep(30)

    async with serve(platform, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        shim_config.platform_url = f"http://127.0.0.1:{port}"
        daemon = ShimDaemon(shim_config, token_store=None, audit=_Audit())
        waits: list[float] = []

        async def token(**_kwargs: Any) -> str:
            return "test-token"

        orig_report = daemon._report

        def report(*args: Any, **kwargs: Any) -> None:
            orig_report(*args, **kwargs)
            if args and args[0] == CONNECTED:
                raise OSError(28, "No space left on device")

        async def wait(delay: float) -> bool:
            waits.append(delay)
            if len(waits) >= 7:
                daemon._running = False
            return False

        monkeypatch.setattr(daemon, "_get_access_token", token)
        monkeypatch.setattr(daemon, "_report", report)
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


async def test_a_platform_on_another_computer_keeps_the_long_backoff(
    shim_config: ShimConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refused, unresolved or closed unheard at a remote platform is an outage
    that a whole fleet of shims is waiting out: no reconnect storm."""
    shim_config.platform_url = "https://platform.example.com"
    refused = [ConnectionRefusedError(61, "refused")] * 8

    waits = await _delays_after(shim_config, monkeypatch, refused)

    assert waits == [1, 2, 4, 8, 16, 32, 60, 60]


async def test_a_tls_failure_keeps_the_long_backoff(
    shim_config: ShimConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rejected = [ssl.SSLCertVerificationError("certificate verify failed")] * 8

    waits = await _delays_after(shim_config, monkeypatch, rejected)

    assert waits == [1, 2, 4, 8, 16, 32, 60, 60]


@pytest.mark.parametrize(
    ("platform_url", "on_this_computer"),
    [
        ("http://localhost:8006", True),
        ("http://LOCALHOST:8006", True),
        ("http://127.0.0.1:8006", True),
        ("http://127.0.0.2:8006", True),
        ("http://[::1]:8006", True),
        ("https://platform.example.com", False),
        ("https://192.168.1.20:8006", False),
        ("https://localhost.example.com", False),
        ("https://127.0.0.1.example.com", False),
        ("https://localhost.:8006", True),
        ("https://LOCALHOST.:8006", True),
    ],
)
def test_the_platform_is_on_this_computer_only_at_a_loopback_host(
    shim_config: ShimConfig, platform_url: str, on_this_computer: bool
) -> None:
    shim_config.platform_url = platform_url
    daemon = ShimDaemon(shim_config, token_store=None, audit=_Audit())

    assert daemon._platform_is_on_this_computer() is on_this_computer


def test_an_explicit_websocket_url_decides_where_the_platform_is(
    shim_config: ShimConfig,
) -> None:
    shim_config.platform_url = "http://localhost:8006"
    shim_config.platform_ws_url = "wss://platform.example.com/ws/local-executor"
    daemon = ShimDaemon(shim_config, token_store=None, audit=_Audit())

    assert not daemon._platform_is_on_this_computer()
