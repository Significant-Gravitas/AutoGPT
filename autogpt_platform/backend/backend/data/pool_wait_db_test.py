"""A query that finds no pooled connection within the pool's bound raises
busy (`DatabasePoolBusyError`), which the database manager answers as busy and
its clients ask again on; the database manager's own bound is short
(`backend.data.db.bound_pool_wait`)."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi import FastAPI

from backend.data import db
from backend.data.db_errors import DatabasePoolBusyError, RetryablePrisma
from backend.data.db_manager import DatabaseManager
from backend.util.service import AppService

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_a_query_with_no_connection_free_raises_busy_at_the_pools_bound():
    """A pool of one connection, held by a transaction: a query outside it
    waits the pool's bound for a connection, then raises busy."""
    url = db.add_param(
        db.add_param(db.DATABASE_URL, "connection_limit", "1"), "pool_timeout", "1"
    )
    client = RetryablePrisma(datasource={"url": url})
    await client.connect()
    try:
        async with asyncio.timeout(20):
            async with client.tx(timeout=timedelta(seconds=30)) as tx:
                await tx.query_raw("SELECT 1")
                with pytest.raises(DatabasePoolBusyError):
                    await client.query_raw("SELECT 1")
    finally:
        await client.disconnect(db.DISCONNECT_TIMEOUT)


def test_bounding_the_pool_wait_sets_it_on_the_url_the_client_connects_with(
    monkeypatch: pytest.MonkeyPatch,
):
    """The bound reaches the URL Prisma's ``connect`` uses
    (`Prisma._prepare_connect_args`), not only the attribute it is set on, so
    a Prisma that stops reading that attribute fails here."""
    monkeypatch.setattr(db.prisma, "_datasource", dict(db.prisma._datasource or {}))

    db.bound_pool_wait(10)

    _, datasources = db.prisma._prepare_connect_args()
    [datasource] = datasources or []
    url = urlparse(datasource["url"])
    assert parse_qs(url.query)["pool_timeout"] == ["10"]
    assert url._replace(query="") == urlparse(db.DATABASE_URL)._replace(query="")


def test_bounding_the_pool_wait_fails_loudly_without_prismas_datasource(
    monkeypatch: pytest.MonkeyPatch,
):
    """A Prisma whose client keeps its URL elsewhere stops the database
    manager's start, rather than leave its pool wait unbounded."""
    monkeypatch.setattr(db, "prisma", SimpleNamespace())

    with pytest.raises(RuntimeError, match="_datasource"):
        db.bound_pool_wait(10)


class _Stop(Exception):
    """Ends the database manager's startup once it connects."""


async def test_the_database_manager_bounds_its_pool_wait_before_it_connects(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[Any] = []

    async def connect() -> None:
        calls.append("connect")
        raise _Stop

    @asynccontextmanager
    async def no_startup(_self: Any, _app: Any) -> AsyncIterator[None]:
        yield

    monkeypatch.setattr(db, "bound_pool_wait", lambda seconds: calls.append(seconds))
    monkeypatch.setattr(db, "connect", connect)
    monkeypatch.setattr(AppService, "lifespan", no_startup)

    with pytest.raises(_Stop):
        async with DatabaseManager().lifespan(MagicMock(spec=FastAPI)):
            pass

    assert calls == [db.DATABASE_MANAGER_POOL_WAIT_SECONDS, "connect"]
    assert db.DATABASE_MANAGER_POOL_WAIT_SECONDS == 10
