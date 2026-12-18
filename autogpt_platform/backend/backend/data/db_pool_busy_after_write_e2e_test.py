"""A call that writes, then finds every pooled connection taken, end to end:
the real `create_graph_in_library` through the database manager's real client,
against a real database manager whose pool the test holds busy from the moment
the new graph's transaction commits.

"Ask again" says the call did nothing that lasts (`backend.util.service`). Here
the graph has landed when the read after it finds the pool busy: answered
"ask again", the client would send the whole call again, which makes a second
graph and leaves the first with no library entry. So once a call has written,
its busy pool is its answer, sent once: one graph, and the call's error
(`backend.data.db_errors.tracking_writes`).

How the pool is held: the test locks the table the graph is inserted into, so
the call's transaction waits there holding one connection; two reads of a
table the test also locks hold the others; and one more read, sent then,
queues for the next connection free. The test lets the insert go: the
transaction commits, its connection goes to the queued read, and the call's
next query waits out the pool. Nothing tells the test that the queued read has
reached the pool's queue, only the service, so a run where the call gets
through first is told apart and run again, at most `_TRIES` times."""

import asyncio
from collections.abc import AsyncIterator
from datetime import timedelta
from typing import Any, cast
from uuid import uuid4

import pytest
from prisma.models import AgentGraph, LibraryAgent

from backend.blocks.basic import StoreValueBlock
from backend.data import db
from backend.data.db_manager import DatabaseManager, DatabaseManagerAsyncClient
from backend.data.graph import Graph, Node
from backend.data.user import get_or_create_user_with_status
from backend.util.service import get_service_client
from backend.util.service_e2e_test_support import (
    attempts,
    counted_since,
    metric,
    ready,
    serve_metrics,
    until,
)

PORT = 18986
# The database manager's pool here: small, so the test can take all of it.
_POOL = 3
# How long its queries wait for a connection, as the database manager's own
# wait has them (`backend.data.db.DATABASE_MANAGER_POOL_WAIT_SECONDS`).
_POOL_WAIT_SECONDS = "10"
# Runs of the flow, at most, for one where the pool was held after the commit.
_TRIES = 3
# Ten times the pool's wait: the longest a held flow waits for the call.
_HELD_SECONDS = 100.0
_HELD_TABLE = "AgentNodeExecutionKeyValueData"


class _SmallPoolDatabaseManager(DatabaseManager):
    """The database manager, on a port of its own, deployed with a pool of
    three connections (``DB_CONNECTION_LIMIT=3``) and its metrics served."""

    # A service serves the methods its own class names, so name the real ones.
    create_graph_in_library = DatabaseManager.create_graph_in_library
    get_execution_kv_data = DatabaseManager.get_execution_kv_data

    @classmethod
    def get_port(cls) -> int:
        return PORT

    def before_threads(self) -> None:
        # The URL `backend.data.db` would have built from that deployment.
        db.DATABASE_URL = db.add_param(
            db.add_param(db.DATABASE_URL, "connection_limit", str(_POOL)),
            "pool_timeout",
            _POOL_WAIT_SECONDS,
        )
        db.prisma._datasource = {"url": db.DATABASE_URL}
        super().before_threads()

    def run(self) -> None:
        serve_metrics()
        super().run()


class _SmallPoolDatabaseManagerClient(DatabaseManagerAsyncClient):
    @classmethod
    def get_service_type(cls):
        return _SmallPoolDatabaseManager


@pytest.fixture
async def small_pool_manager(server) -> AsyncIterator[None]:
    manager = _SmallPoolDatabaseManager()
    manager.start(background=True)
    try:
        await ready(PORT)
        yield
    finally:
        manager.stop()


async def test_a_call_that_wrote_then_finds_the_pool_busy_is_sent_once(
    small_pool_manager: None,
):
    """`create_graph_in_library` commits its graph, then waits out the pool
    for its next query. That is the call's answer, an error, from its one
    send: one graph, never a second."""
    client = get_service_client(_SmallPoolDatabaseManagerClient, request_retry=True)
    users: list[str] = []
    try:
        for _ in range(_TRIES):
            user_id = await _a_user()
            users.append(user_id)
            counted = _creates_counted()
            outcome = await _create_with_the_pool_held(client, user_id)
            graphs = await AgentGraph.prisma().count(where={"userId": user_id})
            entries = await LibraryAgent.prisma().count(where={"userId": user_id})
            if not (outcome == "answered" and (graphs, entries) == (1, 1)):
                break
            # The call got through before the queued read took its
            # connection: the pool was never held after the commit.
        else:
            pytest.fail(f"The pool was never held after the commit in {_TRIES} runs")
    finally:
        await cast(Any, client).aclose()
        await LibraryAgent.prisma().delete_many(where={"userId": {"in": users}})
        await AgentGraph.prisma().delete_many(where={"userId": {"in": users}})

    assert {
        "came to": outcome,
        "graphs": graphs,
        "sent": counted_since(counted, _creates_counted()),
    } == {
        "came to": "raised DataError",
        "graphs": 1,
        "sent": {"first client_error": 1},
    }


async def _create_with_the_pool_held(client: Any, user_id: str) -> str:
    """Run `create_graph_in_library` for *user_id* with the pool held from
    the moment its graph's transaction commits until the call has waited out
    the pool, or got through; what it came to."""
    timed_out = await metric(PORT, "autogpt_db_pool_timeouts_total")
    tasks: list[asyncio.Task[Any]] = []
    try:
        async with db.transaction(timeout=timedelta(seconds=2 * _HELD_SECONDS)) as tx:
            await db.execute_raw_with_schema(
                f'LOCK TABLE {{schema_prefix}}"{_HELD_TABLE}" IN ACCESS EXCLUSIVE MODE',
                client=tx,
            )
            tasks += [_read(client, user_id) for _ in range(_POOL - 1)]
            await until(_waiting(_HELD_TABLE, _POOL - 1), "two reads holding the pool")
            create = await _create_held_at_its_insert(client, user_id, tasks)

            async def held_or_through() -> bool:
                timeouts = await metric(PORT, "autogpt_db_pool_timeouts_total")
                return timeouts > timed_out or create.done()

            await until(held_or_through, "the call's next query held", _HELD_SECONDS)
        # Let go: the held reads are answered, and a call sent again goes through.
        done, _ = await asyncio.wait({create}, timeout=_HELD_SECONDS)
        assert done, "the call never ended"
        error = create.exception()
        return "answered" if error is None else f"raised {type(error).__name__}"
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _create_held_at_its_insert(
    client: Any, user_id: str, tasks: list[asyncio.Task[Any]]
) -> asyncio.Task[Any]:
    """Start the call with the graph table locked, so its transaction waits
    at its insert holding the last connection; send one more read, which
    queues for the next connection free; then let the insert go. The call
    and the read join *tasks*."""
    async with db.transaction(timeout=timedelta(seconds=_HELD_SECONDS)) as tx:
        await db.execute_raw_with_schema(
            'LOCK TABLE {schema_prefix}"AgentGraph" IN SHARE MODE', client=tx
        )
        create = asyncio.create_task(
            client.create_graph_in_library(_a_graph(), user_id)
        )
        tasks.append(create)
        await until(_waiting("AgentGraph", 1, "INSERT"), "the graph's insert waiting")
        tasks.append(_read(client, user_id))

        async def queued() -> bool:
            calls = await metric(
                PORT, "autogpt_rpc_calls_in_flight", service="_SmallPoolDatabaseManager"
            )
            return calls == _POOL + 1

        await until(queued, "the last read at the database manager")
    return create


def _read(client: Any, user_id: str) -> asyncio.Task[Any]:
    """A read of the table the test holds locked, sent as a task."""
    return asyncio.create_task(client.get_execution_kv_data(user_id, "held"))


def _waiting(table: str, count: int, statement: str = ""):
    """A check, for `until`, that *count* queries of *table* (starting with
    *statement*) wait on a lock in the database."""

    async def check() -> bool:
        rows = await db.query_raw_with_schema(
            "SELECT count(*)::int AS waiting FROM pg_stat_activity "
            "WHERE datname = current_database() AND wait_event_type = 'Lock' "
            "AND query LIKE $1",
            f'{statement}%"{table}"%',
        )
        return rows[0]["waiting"] == count

    return check


def _creates_counted() -> dict[tuple[str, str], float]:
    return attempts("_SmallPoolDatabaseManager", "create_graph_in_library")


async def _a_user() -> str:
    user_id = str(uuid4())
    await get_or_create_user_with_status(
        {
            "sub": user_id,
            "email": f"pool-after-write-{user_id}@example.com",
            "user_metadata": {"name": "Pool after a write"},
        }
    )
    return user_id


def _a_graph() -> Graph:
    return Graph(
        name="Held after its commit",
        description="",
        nodes=[Node(block_id=StoreValueBlock().id, input_default={"input": "x"})],
    )
