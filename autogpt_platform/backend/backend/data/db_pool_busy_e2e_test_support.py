"""What the end-to-end tests of a call that writes, then finds the pool busy,
share: a real database manager on a port of its own, deployed with a pool of
three connections, with a few calls of its own beside the real ones
(`SmallPoolDatabaseManager`); the writes of every kind those calls make; and
the steps a test takes with the service through files in a folder they share
(`SmallPoolDatabaseManager.step`)."""

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, LiteralString, cast

from prisma.models import AgentNodeExecutionKeyValueData, SearchTerms
from prisma.types import AgentNodeExecutionKeyValueDataCreateInput

from backend.data import db
from backend.data import graph as graph_db
from backend.data.db_manager import DatabaseManager, DatabaseManagerAsyncClient
from backend.util.json import SafeJson
from backend.util.service import endpoint_to_async, expose
from backend.util.service_e2e_test_support import serve_metrics

PORT = 18986
# The database manager's pool here: small, so a test can take all of it.
POOL = 3
# How long its queries wait for a connection, as the database manager's own
# wait has them (`backend.data.db.DATABASE_MANAGER_POOL_WAIT_SECONDS`).
POOL_WAIT_SECONDS = "10"
# Ten times the pool's wait: a cap on each wait here, only against a hang.
HELD_SECONDS = 100.0
# The table the held reads wait on, locked by the test: one nothing else here
# reads or writes.
HELD_TABLE = "SearchTerms"
# The table the writes go to (`WRITES`).
WRITTEN_TABLE = "AgentNodeExecutionKeyValueData"
# The transaction `create_graph` commits its graph in, held after it commits.
_CREATE_GRAPHS_TRANSACTION = graph_db.transaction
_KV = AgentNodeExecutionKeyValueData
_INSERT = (
    f'INSERT INTO {{schema_prefix}}"{WRITTEN_TABLE}" '
    '("userId", "key", "agentNodeExecutionId", "data") '
    "VALUES ($1, 'made', 'write-sweep', jsonb_build_object('n', 1))"
)


class SmallPoolDatabaseManager(DatabaseManager):
    """The database manager, on a port of its own, deployed with a pool of
    three connections (``DB_CONNECTION_LIMIT=3``) and its metrics served. Beside
    the real calls it serves a read of the held table (`held_read`), and calls
    that write, of each kind there is, then read (`write_then_read`,
    `write_while_reading`). Armed (``armed`` in *steps*), it holds the call that
    creates a graph just after its transaction commits (``committed``)."""

    # A service serves the methods its own class names, so name the real ones.
    create_graph_in_library = vars(DatabaseManager)["create_graph_in_library"]

    def __init__(self, steps: str) -> None:
        super().__init__()
        self.steps = steps

    @classmethod
    def get_port(cls) -> int:
        return PORT

    def before_threads(self) -> None:
        # The URL `backend.data.db` would have built from that deployment.
        db.DATABASE_URL = db.add_param(
            db.add_param(db.DATABASE_URL, "connection_limit", str(POOL)),
            "pool_timeout",
            POOL_WAIT_SECONDS,
        )
        db.prisma._datasource = {"url": db.DATABASE_URL}
        graph_db.transaction = self._held_after_its_commit
        super().before_threads()

    def run(self) -> None:
        serve_metrics()
        super().run()

    async def step(self, name: str) -> None:
        """Say *name* is reached (``<name>.arrived``), then wait for the test
        to let it go (``<name>.go``)."""
        folder = Path(self.steps)
        (folder / f"{name}.arrived").touch()
        give_up_at = time.monotonic() + HELD_SECONDS
        while not (folder / f"{name}.go").exists() and time.monotonic() < give_up_at:
            await asyncio.sleep(0.02)

    @asynccontextmanager
    async def _held_after_its_commit(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[Any]:
        """The transaction `create_graph` writes its graph in; once armed, the
        first to commit is held just after, until the test lets it go."""
        async with _CREATE_GRAPHS_TRANSACTION(*args, **kwargs) as tx:
            yield tx
        folder = Path(self.steps)
        if (folder / "armed").exists() and not (folder / "committed.arrived").exists():
            await self.step("committed")

    @expose
    async def held_read(self) -> None:
        """A read of the held table, which waits while the test holds it."""
        await SearchTerms.prisma().find_first()

    @expose
    async def write_then_read(self, kind: str, user_id: str) -> None:
        """Write for *user_id* as *kind* says (`WRITES`), then, once the test
        lets it go (``<user_id>-written``), read: with the pool held, the read
        waits it out."""
        await WRITES[kind](user_id)
        await self.step(f"{user_id}-written")
        await SearchTerms.prisma().find_first()

    @expose
    async def write_while_reading(self, user_id: str) -> None:
        """Start a write that the test holds on its way (it adds one to the
        count of *user_id*'s seeded row), then, once the test lets it go
        (``<user_id>-writing``), read: with the pool held, the read waits it
        out while the write is still on its way. The write lands whenever the
        test lets it."""
        writing = asyncio.create_task(_add_one(user_id))
        _STILL_WRITING.add(writing)
        writing.add_done_callback(_STILL_WRITING.discard)
        await self.step(f"{user_id}-writing")
        await SearchTerms.prisma().find_first()


class SmallPoolDatabaseManagerClient(DatabaseManagerAsyncClient):
    @classmethod
    def get_service_type(cls):
        return SmallPoolDatabaseManager

    held_read = endpoint_to_async(SmallPoolDatabaseManager.held_read)
    write_then_read = endpoint_to_async(SmallPoolDatabaseManager.write_then_read)
    write_while_reading = endpoint_to_async(
        SmallPoolDatabaseManager.write_while_reading
    )


# The writes a held call leaves on its way, kept until they land.
_STILL_WRITING: set[asyncio.Task[None]] = set()


def _row(user_id: str, key: str) -> AgentNodeExecutionKeyValueDataCreateInput:
    return {
        "userId": user_id,
        "key": key,
        "agentNodeExecutionId": "write-sweep",
        "data": SafeJson({"n": 1}),
    }


def _key(user_id: str, key: str) -> Any:
    return {"userId_key": {"userId": user_id, "key": key}}


async def _create(user_id: str) -> None:
    await _KV.prisma().create(data=_row(user_id, "made"))


async def _create_many(user_id: str) -> None:
    await _KV.prisma().create_many(
        data=[_row(user_id, "made"), _row(user_id, "made-too")]
    )


async def _update(user_id: str) -> None:
    await _KV.prisma().update(
        where=_key(user_id, "seed"), data={"data": SafeJson({"n": 1})}
    )


async def _update_many(user_id: str) -> None:
    await _KV.prisma().update_many(
        where={"userId": user_id}, data={"data": SafeJson({"n": 1})}
    )


async def _upsert(user_id: str) -> None:
    await _KV.prisma().upsert(
        where=_key(user_id, "seed"),
        data={"create": _row(user_id, "seed"), "update": {"data": SafeJson({"n": 1})}},
    )


async def _delete(user_id: str) -> None:
    await _KV.prisma().delete(where=_key(user_id, "seed"))


async def _delete_many(user_id: str) -> None:
    await _KV.prisma().delete_many(where={"userId": user_id})


async def _execute_raw(user_id: str) -> None:
    await db.execute_raw_with_schema(_INSERT, user_id)


async def _query_raw(user_id: str) -> None:
    await db.query_raw_with_schema(_INSERT + ' RETURNING "key"', user_id)


async def _query_first(user_id: str) -> None:
    # Formatted as `db.query_raw_with_schema` formats its query.
    schema = db.get_database_schema()
    prefix = f'"{schema}".' if schema != "public" else ""
    query = (_INSERT + ' RETURNING "key"').format(schema_prefix=prefix)
    await db.prisma.query_first(cast(LiteralString, query), user_id)


async def _in_a_transaction(user_id: str) -> None:
    async with db.transaction() as tx:
        await _KV.prisma(tx).create(data=_row(user_id, "made"))


async def _in_a_batch(user_id: str) -> None:
    async with db.prisma.batch_() as batch:
        batch.agentnodeexecutionkeyvaluedata.create(data=_row(user_id, "made"))


async def _add_one(user_id: str) -> None:
    await db.execute_raw_with_schema(
        f'UPDATE {{schema_prefix}}"{WRITTEN_TABLE}" '
        """SET "data" = jsonb_build_object('n', ("data"->>'n')::int + 1) """
        """WHERE "userId" = $1 AND "key" = 'seed'""",
        user_id,
    )


# Each kind of write a call can make, by the Prisma method it goes through, a
# transaction that commits one, and a batch.
WRITES: dict[str, Callable[[str], Awaitable[None]]] = {
    "create": _create,
    "create_many": _create_many,
    "update": _update,
    "update_many": _update_many,
    "upsert": _upsert,
    "delete": _delete,
    "delete_many": _delete_many,
    "execute_raw": _execute_raw,
    "query_raw": _query_raw,
    "query_first": _query_first,
    "transaction": _in_a_transaction,
    "batch": _in_a_batch,
}
# What each kind leaves of the user's rows, by key, with the count each holds:
# a row seeded with a count of 0 first where the kind changes one.
WRITTEN: dict[str, dict[str, int]] = {
    "create": {"made": 1},
    "create_many": {"made": 1, "made-too": 1},
    "update": {"seed": 1},
    "update_many": {"seed": 1},
    "upsert": {"seed": 1},
    "delete": {},
    "delete_many": {},
    "execute_raw": {"made": 1},
    "query_raw": {"made": 1},
    "query_first": {"made": 1},
    "transaction": {"made": 1},
    "batch": {"made": 1},
}
SEEDED = {"update", "update_many", "upsert", "delete", "delete_many"}


async def seed(user_id: str) -> None:
    """The row the kinds that change one start from: a count of 0."""
    await _KV.prisma().create(
        data={**_row(user_id, "seed"), "data": SafeJson({"n": 0})}
    )


async def counts(user_id: str) -> dict[str, int]:
    """The user's rows, by key, with the count each holds."""
    rows = await _KV.prisma().find_many(where={"userId": user_id})
    return {row.key: cast(dict[str, int], row.data or {}).get("n", 0) for row in rows}
