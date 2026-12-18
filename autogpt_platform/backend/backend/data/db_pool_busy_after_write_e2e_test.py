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

The bad order is forced, one step at a time. Two reads of a table the test holds
locked take two of the pool's three connections. The call runs to its commit
and stops just after it, as `create_graph` reads the graph it made: the
database manager here pauses that read until the test lets it go, the one thing
it adds to the real one. A third read then takes the connection the commit gave
back. With every connection held by a query the database shows waiting on the
test's lock, the test lets the call go, and its read waits out the pool."""

import asyncio
import inspect
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pytest
from prisma.models import AgentGraph, LibraryAgent, Organization, OrgMember, User

from backend.blocks.basic import StoreValueBlock
from backend.data import db
from backend.data import graph as graph_db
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
# Ten times the pool's wait: a cap on each wait here, only against a hang.
_HELD_SECONDS = 100.0
_HELD_TABLE = "AgentNodeExecutionKeyValueData"


class _SmallPoolDatabaseManager(DatabaseManager):
    """The database manager, on a port of its own, deployed with a pool of
    three connections (``DB_CONNECTION_LIMIT=3``) and its metrics served. It
    steps with the test through files in *steps*: armed (``armed``), it holds
    the first read `create_graph` makes after its commit, says so
    (``committed``), and lets it go on ``go``."""

    # A service serves the methods its own class names, so name the real ones.
    create_graph_in_library = DatabaseManager.create_graph_in_library
    get_execution_kv_data = DatabaseManager.get_execution_kv_data

    def __init__(self, steps: str) -> None:
        super().__init__()
        self.steps = steps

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
        graph_db.get_graph = _held_after_the_commit(graph_db.get_graph, self.steps)
        super().before_threads()

    def run(self) -> None:
        serve_metrics()
        super().run()


def _held_after_the_commit(
    get_graph: Callable[..., Awaitable[Any]], steps: str
) -> Callable[..., Awaitable[Any]]:
    """*get_graph*, which, once armed, holds the first read `create_graph`
    makes through it, of the graph it has just committed, until the test
    lets it go; every other read goes straight on."""
    folder = Path(steps)

    async def held(*args: Any, **kwargs: Any) -> Any:
        caller = inspect.currentframe()
        made_by = caller.f_back if caller is not None else None
        if (
            made_by is not None
            and made_by.f_code.co_name == "create_graph"
            and (folder / "armed").exists()
            and not (folder / "committed").exists()
        ):
            (folder / "committed").touch()
            give_up_at = time.monotonic() + _HELD_SECONDS
            while not (folder / "go").exists() and time.monotonic() < give_up_at:
                await asyncio.sleep(0.02)
        return await get_graph(*args, **kwargs)

    return held


class _SmallPoolDatabaseManagerClient(DatabaseManagerAsyncClient):
    @classmethod
    def get_service_type(cls):
        return _SmallPoolDatabaseManager


@pytest.fixture
async def small_pool_manager(server, tmp_path: Path) -> AsyncIterator[Path]:
    manager = _SmallPoolDatabaseManager(str(tmp_path))
    manager.start(background=True)
    try:
        await ready(PORT)
        yield tmp_path
    finally:
        manager.stop()


async def test_a_call_that_wrote_then_finds_the_pool_busy_is_sent_once(
    small_pool_manager: Path,
):
    """`create_graph_in_library` commits its graph, then waits out the pool
    for its next query. That is the call's answer, an error, from its one
    send: one graph, never a second."""
    steps = small_pool_manager
    user_id = await _a_user()
    counted = _creates_counted()
    timed_out = await _pool_timeouts()
    client = get_service_client(_SmallPoolDatabaseManagerClient, request_retry=True)
    tasks: list[asyncio.Task[Any]] = []
    try:
        async with db.transaction(timeout=timedelta(seconds=2 * _HELD_SECONDS)) as tx:
            await db.execute_raw_with_schema(
                f'LOCK TABLE {{schema_prefix}}"{_HELD_TABLE}" IN ACCESS EXCLUSIVE MODE',
                client=tx,
            )
            tasks += [_read(client, user_id) for _ in range(_POOL - 1)]
            await until(_waiting(_POOL - 1), "two reads holding two connections")
            (steps / "armed").touch()
            create = asyncio.create_task(
                client.create_graph_in_library(_a_graph(), user_id)
            )
            tasks.append(create)
            await until(_created(steps / "committed"), "the call past its commit")
            tasks.append(_read(client, user_id))
            await until(_waiting(_POOL), "a third read holding the last connection")
            (steps / "go").touch()

            async def waited_out_or_ended() -> bool:
                return create.done() or await _pool_timeouts() > timed_out

            await until(waited_out_or_ended, "the call's read past the pool's wait")
        # The lock let go: the reads are answered, and a call sent again goes
        # through.
        done, _ = await asyncio.wait({create}, timeout=_HELD_SECONDS)
        assert done, "the call never ended"
        error = create.exception()
        came_to = "answered" if error is None else f"raised {type(error).__name__}"
        pool_timeouts = await _pool_timeouts() - timed_out
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await cast(Any, client).aclose()
        graphs = await AgentGraph.prisma().count(where={"userId": user_id})
        await _delete_user(user_id)

    assert {
        "came to": came_to,
        "graphs": graphs,
        "sent": counted_since(counted, _creates_counted()),
        "pool waits it ran out": pool_timeouts,
    } == {
        "came to": "raised DataError",
        "graphs": 1,
        "sent": {"first client_error": 1},
        "pool waits it ran out": 1,
    }


def _read(client: Any, user_id: str) -> asyncio.Task[Any]:
    """A read of the table the test holds locked, sent as a task."""
    return asyncio.create_task(client.get_execution_kv_data(user_id, "held"))


def _waiting(count: int):
    """A check, for `until`, that *count* queries of the table the test holds
    locked wait on its lock in the database: each holds a pooled connection."""

    async def check() -> bool:
        rows = await db.query_raw_with_schema(
            "SELECT count(*)::int AS waiting FROM pg_stat_activity "
            "WHERE datname = current_database() AND wait_event_type = 'Lock' "
            "AND query LIKE $1",
            f'%"{_HELD_TABLE}"%',
        )
        return rows[0]["waiting"] == count

    return check


def _created(marker: Path):
    """A check, for `until`, that *marker* exists."""

    async def check() -> bool:
        return marker.exists()

    return check


async def _pool_timeouts() -> float:
    return await metric(PORT, "autogpt_db_pool_timeouts_total")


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


async def _delete_user(user_id: str) -> None:
    """The user, with what it made here: its graphs and library entries, and
    the organizations it was given."""
    orgs = [
        m.orgId for m in await OrgMember.prisma().find_many(where={"userId": user_id})
    ]
    await LibraryAgent.prisma().delete_many(where={"userId": user_id})
    await AgentGraph.prisma().delete_many(where={"userId": user_id})
    await User.prisma().delete_many(where={"id": user_id})
    await Organization.prisma().delete_many(where={"id": {"in": orgs}})


def _a_graph() -> Graph:
    return Graph(
        name="Held after its commit",
        description="",
        nodes=[Node(block_id=StoreValueBlock().id, input_default={"input": "x"})],
    )
