import asyncio
import inspect
import os
import socket
import subprocess
import sys
from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import urlparse

import pytest
from prisma import Prisma
from prisma.engine.errors import EngineConnectionError

from backend.data import db as db_module
from backend.data.db import DISCONNECT_TIMEOUT, connect, disconnect, session_pooler_url
from backend.util.retry import conn_retry


# The root conftest spins a full test server for every test via an autouse
# session fixture. None of these tests needs the app stack, so shadow it here the way `backend/util/conftest.py` does for its directory
# -- narrowed to this module so the rest of `backend/data` is unaffected.
@pytest.fixture(scope="session")
def server():
    yield None


async def test_disconnect_bounds_the_engine_shutdown(monkeypatch):
    """Prisma's shutdown wait is unbounded unless a timeout is handed to it.

    The blocking wait sits inside an async function, so an engine that ignores
    the SIGINT takes the event loop down with it.
    """
    prisma = MagicMock()
    prisma.is_connected.side_effect = [True, False]
    prisma.disconnect = AsyncMock()
    monkeypatch.setattr(db_module, "prisma", prisma)

    await disconnect()

    prisma.disconnect.assert_awaited_once_with(DISCONNECT_TIMEOUT)


async def test_disconnect_is_a_noop_when_not_connected(monkeypatch):
    prisma = MagicMock()
    prisma.is_connected.return_value = False
    prisma.disconnect = AsyncMock()
    monkeypatch.setattr(db_module, "prisma", prisma)

    await disconnect()

    prisma.disconnect.assert_not_awaited()


async def test_connect_retries_an_unreachable_database_then_raises(monkeypatch):
    with _refusing_socket() as sock:
        port = sock.getsockname()[1]
        client = _CountingPrisma(_url_at_port(port), timedelta(seconds=1))
        monkeypatch.setattr(db_module, "prisma", client)

        with pytest.raises(EngineConnectionError):
            await _connect(max_retry=2)

    assert client.attempts == 3
    assert not db_module.is_connected()


async def test_connect_succeeds_once_the_database_comes_up(monkeypatch):
    """The case the retry exists for: Postgres refuses the first attempt and
    accepts the second."""
    sock = _refusing_socket()
    port = sock.getsockname()[1]
    proxies: list[asyncio.Server] = []

    async def start_database_on_second_attempt(attempt: int) -> None:
        if attempt == 2:
            proxies.append(await _forward_to_database(sock))

    client = _CountingPrisma(
        _url_at_port(port), timedelta(seconds=5), start_database_on_second_attempt
    )
    monkeypatch.setattr(db_module, "prisma", client)
    try:
        await _connect(max_retry=2)

        assert await client.query_raw("SELECT 1 AS one") == [{"one": 1}]
        assert client.attempts == 2
    finally:
        await client.disconnect(DISCONNECT_TIMEOUT)
        for proxy in proxies:
            proxy.close()
            await proxy.wait_closed()
        sock.close()


class _CountingPrisma(Prisma):
    def __init__(
        self,
        url: str,
        connect_timeout: timedelta,
        before_attempt: Callable[[int], Awaitable[None]] | None = None,
    ):
        super().__init__(datasource={"url": url}, connect_timeout=connect_timeout)
        self.attempts = 0
        self._before_attempt = before_attempt

    async def connect(self, *args: Any, **kwargs: Any) -> None:
        self.attempts += 1
        if self._before_attempt:
            await self._before_attempt(self.attempts)
        await super().connect(*args, **kwargs)


async def _connect(max_retry: int) -> None:
    """The real `connect()`, under a smaller retry budget than production's."""
    retried = conn_retry(
        "Prisma", "Acquiring connection", max_retry=max_retry, max_wait=0.1
    )
    await retried(inspect.unwrap(db_module.connect))()


def _refusing_socket() -> socket.socket:
    """Bound, not listening: connects are refused and the port stays ours."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    return s


def _url_at_port(port: int) -> str:
    url = urlparse(db_module.DATABASE_URL)
    userinfo, _, _ = url.netloc.rpartition("@")
    host = f"127.0.0.1:{port}"
    return url._replace(netloc=f"{userinfo}@{host}" if userinfo else host).geturl()


async def _forward_to_database(sock: socket.socket) -> asyncio.Server:
    url = urlparse(db_module.DATABASE_URL)

    async def forward(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        upstream_reader, upstream_writer = await asyncio.open_connection(
            url.hostname, url.port or 5432
        )
        await asyncio.gather(
            _pipe(reader, upstream_writer), _pipe(upstream_reader, writer)
        )

    return await asyncio.start_server(forward, sock=sock)


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except ConnectionError:
        pass
    finally:
        writer.close()


@pytest.mark.parametrize(
    ("pool_mode", "level", "says"),
    [
        ("Session", "WARNING", "Ignored DB_POOL_MODE='Session'"),
        ("", None, None),
    ],
    ids=["a mistyped mode", "unset"],
)
async def test_connect_says_which_pooler_mode_it_took(
    monkeypatch, caplog, pool_mode, level, says
):
    """A rollout that flips the setting can read in the logs whether it took."""
    prisma = MagicMock()
    prisma.is_connected.side_effect = [False, True]
    prisma.connect = AsyncMock()
    monkeypatch.setattr(db_module, "prisma", prisma)
    monkeypatch.setattr(db_module, "DB_POOL_MODE", pool_mode)
    caplog.set_level("INFO", logger=db_module.__name__)

    await connect()

    said = [r for r in caplog.records if r.name == db_module.__name__]
    if says is None:
        assert said == []
    else:
        assert [r.levelname for r in said] == [level]
        assert says in said[0].getMessage()


@pytest.mark.parametrize(
    ("port", "level", "says"),
    [
        (":6543", "INFO", "rewrote database port 6543 to 5432"),
        (":5432", "WARNING", "database port was not 6543"),
        (":6432", "WARNING", "database port was not 6543"),
        ("", "WARNING", "database port was not 6543"),
    ],
)
def test_session_mode_logs_the_url_change_without_credentials(port, level, says):
    env = {
        **os.environ,
        "DATABASE_URL": f"postgresql://user:private-password@pooler.example.com{port}"
        "/postgres?pgbouncer=true",
        "DB_POOL_MODE": "session",
        "DB_CONNECTION_LIMIT": "4",
        "DB_CONNECT_TIMEOUT": "",
        "DB_POOL_TIMEOUT": "",
        "DB_STATEMENT_CACHE_SIZE": "",
    }
    printed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import asyncio, logging; from unittest.mock import AsyncMock, MagicMock; "
            "from backend.data import db; logging.basicConfig(level=logging.INFO); "
            "db.prisma = MagicMock(); db.prisma.is_connected.side_effect = [False, True]; "
            "db.prisma.connect = AsyncMock(); asyncio.run(db.connect())",
        ],
        env=env,
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert f"{level}:backend.data.db:DB_POOL_MODE=session: {says}" in printed.stderr
    assert "Verify it supports session pooling." in printed.stderr
    assert "private-password" not in printed.stderr
    assert "pooler.example.com" not in printed.stderr


@pytest.mark.parametrize(
    ("pool_mode", "separator"),
    [
        ("session", "/"),
        ("session", "?"),
        ("session", "#"),
        ("session", "／"),
        ("", "／"),
    ],
)
def test_pool_mode_rejects_malformed_urls_without_exposing_passwords(
    pool_mode, separator
):
    env = {
        **os.environ,
        "DATABASE_URL": f"postgresql://user:private-password{separator}suffix"
        "@pooler.example.com:6543/postgres?pgbouncer=true",
        "DB_POOL_MODE": pool_mode,
        "DB_CONNECTION_LIMIT": "4",
        "DB_CONNECT_TIMEOUT": "",
        "DB_POOL_TIMEOUT": "",
        "DB_STATEMENT_CACHE_SIZE": "",
    }
    result = subprocess.run(
        [sys.executable, "-c", "from backend.data import db"],
        env=env,
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode != 0
    assert "private-password" not in result.stdout + result.stderr
    assert "percent-encode special characters in the password" in result.stderr


@pytest.mark.parametrize("pool_mode", ["session", ""])
def test_pool_mode_and_limits_preserve_unrelated_query_values(pool_mode):
    env = {
        **os.environ,
        "DATABASE_URL": "postgresql://u:p@pooler.example.com:6543/postgres"
        "?pgbouncer=true&options=&options=-csearch_path%3Dplatform"
        "&socket_timeout=0&max_connection_lifetime=0&max_idle_connection_lifetime=60"
        "&application_name=&sslpassword=&custom_option="
        "&connection_limit=1&connection_limit=2&connect_timeout=1"
        "&pool_timeout=1&statement_cache_size=1",
        "DB_POOL_MODE": pool_mode,
        "DB_CONNECTION_LIMIT": "4",
        "DB_CONNECT_TIMEOUT": "5",
        "DB_POOL_TIMEOUT": "6",
        "DB_STATEMENT_CACHE_SIZE": "7",
    }
    printed = subprocess.run(
        [sys.executable, "-c", "from backend.data import db; print(db.DATABASE_URL)"],
        env=env,
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    port = 5432 if pool_mode == "session" else 6543
    pgbouncer = "" if pool_mode == "session" else "pgbouncer=true&"
    assert printed.stdout.strip().splitlines()[-1] == (
        f"postgresql://u:p@pooler.example.com:{port}/postgres?{pgbouncer}"
        "options=&options=-csearch_path%3Dplatform"
        "&socket_timeout=0&max_connection_lifetime=0&max_idle_connection_lifetime=60"
        "&application_name=&sslpassword=&custom_option=&connection_limit=4"
        "&connect_timeout=5&pool_timeout=6&statement_cache_size=7"
    )


class TestSessionPoolerUrl:
    def test_the_transaction_pooler_becomes_the_session_pooler(self):
        url = (
            "postgresql://postgres.ref:p%40ss@aws-0-us-east-2.pooler.supabase.com:6543"
            "/postgres?pgbouncer=true&schema=platform&connection_limit=16"
        )

        assert session_pooler_url(url) == (
            "postgresql://postgres.ref:p%40ss@aws-0-us-east-2.pooler.supabase.com:5432"
            "/postgres?schema=platform&connection_limit=16"
        )

    def test_a_url_on_another_port_keeps_it(self):
        url = "postgresql://postgres:postgres@localhost:5432/postgres?schema=platform"

        assert session_pooler_url(url) == url

    def test_session_mode_preserves_other_query_parameters(self):
        url = (
            "postgresql://u:p@[::1]:6543/postgres"
            "?pgbouncer=true&options=&options=-csearch_path%3Dplatform&sslmode=require"
        )

        assert session_pooler_url(url) == (
            "postgresql://u:p@[::1]:5432/postgres"
            "?options=&options=-csearch_path%3Dplatform&sslmode=require"
        )

    def test_pgbouncer_mode_is_dropped_wherever_the_url_points(self):
        url = "postgresql://u:p@db.example.com:6432/postgres?pgbouncer=true"

        assert (
            session_pooler_url(url) == "postgresql://u:p@db.example.com:6432/postgres"
        )


@pytest.mark.parametrize(
    ("pool_mode", "expected"),
    [
        (
            "session",
            (
                "postgresql://u:p@pooler.example.com:5432/postgres"
                "?schema=platform&connection_limit=4"
            ),
        ),
        (
            "",
            (
                "postgresql://u:p@pooler.example.com:6543/postgres"
                "?pgbouncer=true&schema=platform&connection_limit=4"
            ),
        ),
        (
            "Session",
            (
                "postgresql://u:p@pooler.example.com:6543/postgres"
                "?pgbouncer=true&schema=platform&connection_limit=4"
            ),
        ),
    ],
    ids=["session mode", "default", "unsupported mode"],
)
def test_db_pool_mode_decides_the_url_prisma_connects_with(pool_mode, expected):
    """In a process of its own: the URL is built when the module is imported."""
    env = {
        **os.environ,
        "DATABASE_URL": "postgresql://u:p@pooler.example.com:6543/postgres"
        "?pgbouncer=true&schema=platform",
        "DB_POOL_MODE": pool_mode,
        "DB_CONNECTION_LIMIT": "4",
        # Set empty so a developer's .env can't add its own.
        "DB_CONNECT_TIMEOUT": "",
        "DB_POOL_TIMEOUT": "",
        "DB_STATEMENT_CACHE_SIZE": "",
    }
    printed = subprocess.run(
        [sys.executable, "-c", "from backend.data import db; print(db.DATABASE_URL)"],
        env=env,
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )

    assert printed.stdout.strip().splitlines()[-1] == expected
