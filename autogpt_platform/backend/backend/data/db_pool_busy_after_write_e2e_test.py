"""A call that writes, then finds every pooled connection taken, end to end: a
real database manager whose pool the test holds busy, called through its real
client (`db_pool_busy_e2e_test_support.SmallPoolDatabaseManager`).

"Ask again" says the call did nothing that lasts (`backend.util.service`). Once
a call has started a write, sent again it would write twice, so its busy pool
is its answer, sent once (`backend.data.db_errors.tracking_writes`). That holds
for every kind of write: the real `create_graph_in_library`, whose graph has
landed when its next read finds the pool busy; a write of each kind there is,
model or raw, in a transaction or not; and a write still on its way when
another query of the same call finds the pool busy.

The bad order is forced, one step at a time, through steps the test takes with
the service. Reads of a table the test holds locked take the connections the
call won't need: two of the pool's three, or one for `create_graph_in_library`,
a checked write on this branch, whose barrier holds a connection beside the
transaction its graph is written in. The call writes and stops. Another read
takes the last connection, or the call's own write holds it, waiting on a lock
the test holds too; the database shows each of them waiting on the test. Only
then does the test let the call go, so its read waits out the pool."""

import asyncio
from collections.abc import AsyncIterator, Callable, Coroutine
from datetime import timedelta
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pytest
from prisma.models import (
    AgentGraph,
    AgentNodeExecutionKeyValueData,
    LibraryAgent,
    Organization,
    OrgMember,
    User,
)

from backend.blocks.basic import StoreValueBlock
from backend.data import db
from backend.data.db_pool_busy_e2e_test_support import (
    HELD_SECONDS,
    HELD_TABLE,
    POOL,
    PORT,
    SEEDED,
    WRITES,
    WRITTEN,
    WRITTEN_TABLE,
    SmallPoolDatabaseManager,
    SmallPoolDatabaseManagerClient,
    counts,
    seed,
)
from backend.data.graph import Graph, Node
from backend.data.user import get_or_create_user_with_status
from backend.util.service import get_service_client
from backend.util.service_e2e_test_support import (
    attempts,
    counted_since,
    metric,
    ready,
    until,
)

_SERVICE = "SmallPoolDatabaseManager"
# What a call that wrote comes to when its next query waits out the pool:
# Prisma's own error, from one send, after the one wait.
_SENT_ONCE = {
    "came to": "raised DataError",
    "sent": {"first client_error": 1},
    "pool waits it ran out": 1,
}


@pytest.fixture(scope="module")
async def small_pool_manager(
    server, tmp_path_factory: pytest.TempPathFactory
) -> AsyncIterator[Path]:
    steps = tmp_path_factory.mktemp("steps")
    manager = SmallPoolDatabaseManager(str(steps))
    manager.start(background=True)
    try:
        await ready(PORT)
        yield steps
    finally:
        manager.stop()


async def test_a_call_that_wrote_then_finds_the_pool_busy_is_sent_once(
    small_pool_manager: Path,
):
    """`create_graph_in_library` commits its graph, then waits out the pool
    for its next query. That is the call's answer, an error, from its one
    send: one graph, never a second. On this branch it is a checked write:
    the scope's barrier holds a connection of its own, which the workflow's
    attachment lock shares, beside the transaction its graph is written in."""
    user_id = await _a_user()
    try:
        (small_pool_manager / "armed").touch()
        outcome = await _held_call(
            small_pool_manager,
            "create_graph_in_library",
            lambda client: client.create_graph_in_library(_a_graph(), user_id),
            "committed",
            call_connections=2,
        )
        graphs = await AgentGraph.prisma().count(where={"userId": user_id})
    finally:
        await _delete_user(user_id)

    assert {**outcome, "graphs": graphs} == {**_SENT_ONCE, "graphs": 1}


@pytest.mark.parametrize("kind", sorted(WRITES))
async def test_a_write_of_any_kind_then_a_busy_pool_is_sent_once(
    small_pool_manager: Path, kind: str
):
    """A call writes, of *kind* (`db_pool_busy_e2e_test_support.WRITES`), then
    waits out the pool for its next query: its answer is that error, from
    its one send, and its write is made once."""
    user_id = await _a_user()
    try:
        if kind in SEEDED:
            await seed(user_id)
        outcome = await _held_call(
            small_pool_manager,
            "write_then_read",
            lambda client: client.write_then_read(kind, user_id),
            f"{user_id}-written",
        )
        written = await counts(user_id)
    finally:
        await _delete_user(user_id)

    assert {**outcome, "written": written} == {**_SENT_ONCE, "written": WRITTEN[kind]}


async def test_a_write_on_its_way_when_the_pool_is_busy_is_made_once(
    small_pool_manager: Path,
):
    """A call's write is still on its way, held at a lock, when another query
    of the same call waits out the pool. The write counts from the moment it
    was sent: the call's answer is that error, from its one send, and once
    the write lands it has added one, not two."""
    user_id = await _a_user()
    try:
        await seed(user_id)
        outcome = await _held_call(
            small_pool_manager,
            "write_while_reading",
            lambda client: client.write_while_reading(user_id),
            f"{user_id}-writing",
            write_held=True,
        )

        async def landed() -> bool:
            return (await counts(user_id))["seed"] > 0

        await until(landed, "the write that was on its way landed")
        written = await counts(user_id)
    finally:
        await _delete_user(user_id)

    assert {**outcome, "written": written} == {**_SENT_ONCE, "written": {"seed": 1}}


async def _held_call(
    steps: Path,
    method: str,
    send: Callable[[Any], Coroutine[Any, Any, Any]],
    step: str,
    *,
    write_held: bool = False,
    call_connections: int = 1,
) -> dict[str, Any]:
    """Send a call (*send*, of *method*) with the pool held from its *step*
    on: held reads take every connection but the *call_connections* the call
    holds at once until *step*, and at *step*, with one of them given back,
    the last one is taken (`_take_the_last_connection`); then the call goes
    on, and its next query waits out the pool. What the call came to
    (`_came_to`)."""
    counted = attempts(_SERVICE, method)
    timed_out = await _pool_timeouts()
    client = get_service_client(SmallPoolDatabaseManagerClient, request_retry=True)
    tasks: list[asyncio.Task[Any]] = []
    held = POOL - call_connections
    try:
        async with db.transaction(timeout=timedelta(seconds=2 * HELD_SECONDS)) as tx:
            await _lock(tx, HELD_TABLE, "ACCESS EXCLUSIVE")
            if write_held:
                await _lock(tx, WRITTEN_TABLE, "SHARE")
            tasks += [asyncio.create_task(client.held_read()) for _ in range(held)]
            await until(_waiting(HELD_TABLE, held), "the reads holding theirs")
            call = asyncio.create_task(send(client))
            tasks.append(call)
            await until(_created(steps / f"{step}.arrived"), f"the call at {step}")
            await _take_the_last_connection(client, tasks, write_held, held)
            (steps / f"{step}.go").touch()

            async def waited_out_or_ended() -> bool:
                return call.done() or await _pool_timeouts() > timed_out

            await until(waited_out_or_ended, "the call's query past the pool's wait")
        # The locks let go: the held reads are answered, and a call sent again
        # goes through.
        return await _came_to(call, method, counted, timed_out)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await cast(Any, client).aclose()


async def _take_the_last_connection(
    client: Any, tasks: list[asyncio.Task[Any]], write_held: bool, held: int
) -> None:
    """The pool's last connection taken: by the call's own write, waiting on
    the test's lock of the written table (*write_held*), or by one more held
    read beside the *held* ones, added to *tasks*."""
    if write_held:
        await until(
            _waiting(WRITTEN_TABLE, 1, "UPDATE"),
            "the call's write holding the last connection",
        )
        return
    tasks.append(asyncio.create_task(client.held_read()))
    await until(_waiting(HELD_TABLE, held + 1), "a read holding the last")


async def _came_to(
    call: asyncio.Task[Any],
    method: str,
    counted: dict[tuple[str, str], float],
    timed_out: float,
) -> dict[str, Any]:
    """What *call* came to, its attempts of *method* since *counted*, and the
    pool waits run out since *timed_out*."""
    done, _ = await asyncio.wait({call}, timeout=HELD_SECONDS)
    assert done, "the call never ended"
    error = call.exception()
    return {
        "came to": "answered" if error is None else f"raised {type(error).__name__}",
        "sent": counted_since(counted, attempts(_SERVICE, method)),
        "pool waits it ran out": await _pool_timeouts() - timed_out,
    }


async def _lock(tx: Any, table: str, mode: str) -> None:
    await db.execute_raw_with_schema(
        f'LOCK TABLE {{schema_prefix}}"{table}" IN {mode} MODE', client=tx
    )


def _waiting(table: str, count: int, statement: str = ""):
    """A check, for `until`, that *count* queries of *table* (starting with
    *statement*) wait on a lock in the database: each holds a pooled
    connection."""

    async def check() -> bool:
        rows = await db.query_raw_with_schema(
            "SELECT count(*)::int AS waiting FROM pg_stat_activity "
            "WHERE datname = current_database() AND wait_event_type = 'Lock' "
            "AND query LIKE $1",
            f'{statement}%"{table}"%',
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
    """The user, with what it made here: its rows of the written table, its
    graphs and library entries, and the organizations it was given."""
    orgs = [
        member.orgId
        for member in await OrgMember.prisma().find_many(where={"userId": user_id})
    ]
    await AgentNodeExecutionKeyValueData.prisma().delete_many(where={"userId": user_id})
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
