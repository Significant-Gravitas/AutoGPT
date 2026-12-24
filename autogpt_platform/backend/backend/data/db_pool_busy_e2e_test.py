"""A database manager call that finds every pooled connection taken, end to
end: a real database manager process and its real pool, a real lock held in
the database, and the real client over HTTP.

The call waits at most 10 s for a connection
(`backend.data.db.DATABASE_MANAGER_POOL_WAIT_SECONDS`), however long the
deployment's own pool wait (``DB_POOL_TIMEOUT``); it is then answered busy,
503 "ask again", and its client sends it again until the pool frees and the
call is answered. The service counts each pool wait it gave up on, and each
call it was sent again."""

import asyncio
import os
import time
from collections.abc import AsyncIterator
from datetime import timedelta
from typing import Any, cast
from urllib.parse import parse_qsl, urlparse
from uuid import uuid4

import pytest
from prisma.models import AgentNodeExecutionKeyValueData

from backend.data import db
from backend.data.db_manager import DatabaseManager, DatabaseManagerAsyncClient
from backend.data.execution import set_execution_kv_data
from backend.util.service import get_service_client
from backend.util.service_e2e_test_support import (
    HANG_SECONDS,
    attempts,
    counted_since,
    metric,
    ready,
    serve_metrics,
    until,
)

PORT = 18985
# The pool wait a deployment gives every process (``DB_POOL_TIMEOUT`` in
# .env.default), far past what the database manager's callers wait for.
_DEPLOYED_POOL_WAIT_SECONDS = "300"
# Ten times the database manager's own 10 s wait: only a pool wait it left
# unbounded reaches it.
_BUSY_WITHIN_SECONDS = 100.0
# How a read's attempts may end: answered, or answered busy.
_ANSWERED_OR_BUSY = {
    "first answered",
    "retry answered",
    "first unavailable",
    "retry unavailable",
}


class _PoolBusyDatabaseManager(DatabaseManager):
    """The database manager, on a port of its own, deployed as production
    deploys it: its metrics served, and its pool told to wait as long as
    ``DB_POOL_TIMEOUT=300`` says, which it has to bound for itself."""

    # A service serves the methods its own class names, so name the real one.
    get_execution_kv_data = DatabaseManager.get_execution_kv_data

    @classmethod
    def get_port(cls) -> int:
        return PORT

    def before_threads(self) -> None:
        # What `prisma` reads as it connects, had DB_POOL_TIMEOUT=300 been
        # set when `backend.data.db` built its URL.
        db.prisma._datasource = {
            "url": db.add_param(
                db.DATABASE_URL, "pool_timeout", _DEPLOYED_POOL_WAIT_SECONDS
            )
        }
        super().before_threads()

    def run(self) -> None:
        serve_metrics()
        super().run()


class _PoolBusyDatabaseManagerClient(DatabaseManagerAsyncClient):
    @classmethod
    def get_service_type(cls):
        return _PoolBusyDatabaseManager


@pytest.fixture
async def pool_busy_manager(server) -> AsyncIterator[None]:
    manager = _PoolBusyDatabaseManager()
    manager.start(background=True)
    try:
        await ready(PORT)
        yield
    finally:
        manager.stop()


def _pool_size() -> int:
    """The most connections a process's pool opens: the database URL's
    ``connection_limit``, else no more than Prisma's default of two per CPU
    and one."""
    query = dict(parse_qsl(urlparse(db.DATABASE_URL).query))
    return int(query.get("connection_limit") or 2 * (os.cpu_count() or 1) + 1)


async def _sent_again() -> float:
    return await metric(
        PORT,
        "autogpt_rpc_replayed_calls_total",
        service="_PoolBusyDatabaseManager",
        method="get_execution_kv_data",
    )


def _reads_counted() -> dict[tuple[str, str], float]:
    return attempts("_PoolBusyDatabaseManager", "get_execution_kv_data")


async def test_a_call_that_finds_the_pool_busy_waits_10_s_then_is_asked_again(
    pool_busy_manager: None,
):
    """More reads than the pool has connections, of a table the test holds
    locked: the first take every connection and wait on the lock, and each
    of the rest waits 10 s for a connection, is answered busy, and is sent
    again. Once the lock is let go, every read is answered. The client's busy
    answers are the service's pool timeouts, and its resends the calls the
    service counted as sent again."""
    user_id, key = f"pool-busy-{uuid4()}", "value"
    await set_execution_kv_data(user_id, "node-exec-1", key, {"n": 7})
    reads = _pool_size() + 3
    counted = _reads_counted()
    timed_out = await metric(PORT, "autogpt_db_pool_timeouts_total")
    sent_again = await _sent_again()
    client = get_service_client(_PoolBusyDatabaseManagerClient, request_retry=True)
    calls: list[asyncio.Task[Any]] = []

    async def answered_busy() -> bool:
        busy = _reads_counted()["first", "unavailable"]
        return busy > counted["first", "unavailable"]

    try:
        async with db.transaction(
            timeout=timedelta(seconds=_BUSY_WITHIN_SECONDS + HANG_SECONDS)
        ) as tx:
            await db.execute_raw_with_schema(
                'LOCK TABLE {schema_prefix}"AgentNodeExecutionKeyValueData" '
                "IN ACCESS EXCLUSIVE MODE",
                client=tx,
            )
            sent = time.monotonic()
            calls = [
                asyncio.create_task(client.get_execution_kv_data(user_id, key))
                for _ in range(reads)
            ]
            await until(answered_busy, "a read answered busy", _BUSY_WITHIN_SECONDS)
            busy_after = time.monotonic() - sent
        async with asyncio.timeout(HANG_SECONDS):
            answers = await asyncio.gather(*calls)
    finally:
        for call in calls:
            call.cancel()
        await asyncio.gather(*calls, return_exceptions=True)
        await cast(Any, client).aclose()
        await AgentNodeExecutionKeyValueData.prisma().delete_many(
            where={"userId": user_id}
        )

    tally = counted_since(counted, _reads_counted())
    busy = tally.get("first unavailable", 0) + tally.get("retry unavailable", 0)
    resent = sum(n for kind, n in tally.items() if kind.startswith("retry "))
    assert {
        "answers": answers,
        "waited for a connection first": busy_after >= 9,
        "reads answered": tally.get("first answered", 0)
        + tally.get("retry answered", 0),
        "attempts that ended otherwise": set(tally) - _ANSWERED_OR_BUSY,
        "answered busy": busy > 0,
        "pool timeouts the service counted": (
            await metric(PORT, "autogpt_db_pool_timeouts_total") - timed_out
        ),
        "calls the service counted sent again": await _sent_again() - sent_again,
    } == {
        "answers": [{"n": 7}] * reads,
        "waited for a connection first": True,
        "reads answered": reads,
        "attempts that ended otherwise": set(),
        "answered busy": True,
        "pool timeouts the service counted": busy,
        "calls the service counted sent again": resent,
    }
