"""Test support only, imported by the database tests of checked writes and by
nothing else: a service's own app, served as another process would serve it,
behind the retrying client its callers use (`served`, `database_manager`), and
a transaction a write makes outlive its bound (`open_transaction`,
`until_it_has_ended`). For keyed writes (`backend.data.keyed_writes`): an
answer lost on its way back (`LosesTheFirstAnswer`), a send answered as a
given attempt (`as_attempt`), and a row or lock held until sends wait behind
it (`row_held`, `advisory_lock_held`)."""

import asyncio
from collections.abc import AsyncIterator, Coroutine
from contextlib import asynccontextmanager
from contextvars import copy_context
from datetime import timedelta
from typing import Any, LiteralString, TypeVar, cast

import httpx
import pytest
from prisma import Prisma
from prometheus_client import REGISTRY

from backend.data import tenancy
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManager, DatabaseManagerAsyncClient
from backend.data.scoped_writes_test import AnotherProcess
from backend.util import service as service_module
from backend.util.rpc_metrics import CALL_ATTEMPT_HEADER, answering_attempt
from backend.util.service import AppServiceClient, get_service_client
from backend.util.service_auth import internal_auth_headers

# A checked write's transaction bound, shortened so a write can outlive it
# here. What runs before the write in it, the scope's lock and a membership
# read, takes a small fraction of it even on a slow runner.
SHORT_BOUND = timedelta(seconds=5)
# How long the engine may take to end a transaction once it is past its
# bound, before a test gives up: twelve times the bound.
ENDS_WITHIN = SHORT_BOUND * 12

ClientT = TypeVar("ClientT", bound=AppServiceClient)
T = TypeVar("T")
# Far above anything a keyed write's test waits for, so a wrong answer fails
# rather than hangs.
KEYED_WAIT = timedelta(seconds=30)


class LosesTheFirstAnswer(AnotherProcess):
    """Serves the app as another process would, but loses the answer to the
    first call of *method* on its way back: the call is made and committed,
    and the client sees the connection drop, as a lost answer looks, so it
    sends the call again. Keeps the attempt each call of *method* named
    (`CALL_ATTEMPT_HEADER`)."""

    def __init__(self, app, method: str) -> None:
        super().__init__(app)
        self.method = method
        self.lost: list[str] = []
        self.attempts: list[str | None] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await super().handle_async_request(request)
        if request.url.path.endswith(f"/{self.method}"):
            self.attempts.append(request.headers.get(CALL_ATTEMPT_HEADER))
            if not self.lost:
                self.lost.append(self.method)
                await response.aclose()
                raise httpx.ReadError("the answer was lost", request=request)
        return response


def as_attempt(attempt: int, call: Coroutine[Any, Any, T]) -> "asyncio.Task[T]":
    """*call*, in a task of its own, answered as the database manager answers
    attempt *attempt* of a call (`rpc_metrics.answering_attempt`): 1 for a
    first send, 2 for a resend."""
    context = copy_context()
    context.run(answering_attempt.set, attempt)
    return asyncio.create_task(call, context=context)


# The sessions waiting behind the one that runs this, read live: blocked by
# it, or by a session it blocks.
_WAITING_BEHIND_THIS_SESSION = """
WITH RECURSIVE behind(pid) AS (
    SELECT pid FROM pg_locks
    WHERE NOT granted AND pg_backend_pid() = ANY(pg_blocking_pids(pid))
    UNION
    SELECT waiting.pid FROM pg_locks waiting, behind
    WHERE NOT waiting.granted AND behind.pid = ANY(pg_blocking_pids(waiting.pid))
)
SELECT count(*)::int AS n FROM behind
"""


async def sessions_waiting_behind(tx: Prisma) -> int:
    """How many sessions wait behind *tx*, asked on its own connection."""
    (behind,) = await tx.query_raw(_WAITING_BEHIND_THIS_SESSION)
    return behind["n"]


class SideBySide:
    """Two requests at once, each stopping here (`meet`) until the other is here too,
    or stands at a lock behind it. They do so once; after that nobody waits."""

    def __init__(self) -> None:
        self.here = 0
        self.met = asyncio.Event()

    async def meet(self, tx: Prisma | None = None) -> None:
        """*tx* is the transaction this one has open, if any."""
        if self.met.is_set():
            return
        self.here += 1
        if self.here == 2:
            self.met.set()
        async with asyncio.timeout(KEYED_WAIT.total_seconds()):
            while not self.met.is_set():
                if tx is not None and await sessions_waiting_behind(tx):
                    self.met.set()
                await asyncio.sleep(0.05)


class HeldLock:
    """A lock held (`lock_held`, `row_held`): wait until sessions wait behind
    it, and let it go."""

    def __init__(self) -> None:
        self.held, self.asked, self.reached, self.release = (
            asyncio.Event() for _ in range(4)
        )
        self.wanted: list[int] = []

    async def waiting(self, waiters: int) -> None:
        """Return once *waiters* sessions wait behind the lock, still held."""
        self.reached.clear()
        self.wanted.append(waiters)
        self.asked.set()
        async with asyncio.timeout(2 * KEYED_WAIT.total_seconds()):
            await self.reached.wait()

    async def let_go(self, waiters: int) -> None:
        """Let the lock go once *waiters* sessions wait behind it."""
        try:
            await self.waiting(waiters)
        finally:
            self.release.set()
            self.asked.set()


@asynccontextmanager
async def lock_held(statement: LiteralString, *args: Any) -> AsyncIterator[HeldLock]:
    """Hold the lock *statement* takes, in a transaction of its own, until the
    block ends at the latest. The waits are read on the holder's own
    connection, from `pg_locks` and `pg_blocking_pids`: live on every read,
    where `pg_stat_activity` keeps one snapshot for the transaction."""
    lock = HeldLock()

    async def hold() -> None:
        try:
            async with prisma.tx(timeout=KEYED_WAIT * 3) as tx:
                await tx.execute_raw(statement, *args)
                lock.held.set()
                while True:
                    await lock.asked.wait()
                    lock.asked.clear()
                    if lock.release.is_set():
                        break
                    async with asyncio.timeout(KEYED_WAIT.total_seconds()):
                        while True:
                            behind = await sessions_waiting_behind(tx)
                            if lock.release.is_set() or behind >= lock.wanted[-1]:
                                break
                            await asyncio.sleep(0.05)
                    lock.reached.set()
        finally:
            # A hold that failed lets its waiter go too; the failure is
            # raised where the hold is awaited.
            lock.held.set()
            lock.reached.set()

    holding = asyncio.create_task(hold())
    try:
        async with asyncio.timeout(KEYED_WAIT.total_seconds()):
            await lock.held.wait()
        yield lock
    finally:
        lock.release.set()
        lock.asked.set()
        await holding


@asynccontextmanager
async def row_held(table: LiteralString, key: str) -> AsyncIterator[HeldLock]:
    """Hold *table*'s row *key* (its ``id``) locked FOR UPDATE (`lock_held`).
    A write that inserts a row referring to it waits at its foreign key
    check, its own key already in place, and a second insert of the same key
    waits behind that one."""
    async with lock_held(
        f'SELECT 1 FROM "{table}" WHERE id = $1 FOR UPDATE', key
    ) as lock:
        yield lock


@asynccontextmanager
async def advisory_lock_held(key: str) -> AsyncIterator[HeldLock]:
    """Hold the transaction advisory lock *key* names, as
    ``pg_advisory_xact_lock(hashtextextended(key, 0))`` takes it
    (`lock_held`)."""
    async with lock_held(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", key
    ) as lock:
        yield lock


@asynccontextmanager
async def served(
    monkeypatch: pytest.MonkeyPatch,
    client_type: type[ClientT],
    transport: AnotherProcess,
) -> AsyncIterator[ClientT]:
    """*client_type*'s retrying client, sending a call again without a wait,
    answered through *transport*, which serves its service's own app as
    another process would."""
    monkeypatch.setattr(service_module, "instrument_fastapi", lambda *_a, **_k: None)
    monkeypatch.setattr(service_module, "api_comm_max_wait", 0)
    client = get_service_client(client_type, request_retry=True)
    inner = cast(Any, client)
    inner._async_clients[asyncio.get_running_loop()] = httpx.AsyncClient(
        transport=transport, base_url=inner.base_url, headers=internal_auth_headers()
    )
    try:
        yield client
    finally:
        await inner.aclose()


@asynccontextmanager
async def database_manager(
    monkeypatch: pytest.MonkeyPatch, transport: AnotherProcess | None = None
) -> AsyncIterator[tuple[DatabaseManagerAsyncClient, AnotherProcess]]:
    """The executor's retrying client, answered by the database manager's own
    app as another process would serve it, or through *transport*, which
    serves that app; and the transport, which keeps each answer's status."""
    transport = transport or AnotherProcess(DatabaseManager().build_fastapi_app())
    async with served(monkeypatch, DatabaseManagerAsyncClient, transport) as client:
        yield client, transport


async def open_transaction() -> dict[str, Any]:
    """The backend that runs the transaction open on this task, the checked
    write's or one a barrier inside it opened, and when that transaction
    started: read on the transaction itself."""
    active = tenancy._active_live_request_transaction.get()
    assert active is not None, "no transaction is open on this task"
    (started,) = await active.tx.query_raw(
        "SELECT pid, xact_start::text AS started FROM pg_stat_activity "
        "WHERE pid = pg_backend_pid()"
    )
    return started


async def until_it_has_ended(started: dict[str, Any]) -> None:
    """Return once the transaction *started* names has ended: its backend runs
    no transaction, or another one. The engine ends it once it is past its
    bound; one that outlasts ``ENDS_WITHIN`` fails the test."""
    try:
        async with asyncio.timeout(ENDS_WITHIN.total_seconds()):
            while True:
                now = await prisma.query_raw(
                    "SELECT xact_start::text AS started FROM pg_stat_activity "
                    "WHERE pid = $1",
                    started["pid"],
                )
                if not now or now[0]["started"] != started["started"]:
                    return
                await asyncio.sleep(0.1)
    except TimeoutError:
        raise AssertionError(
            "The transaction was still open after ENDS_WITHIN "
            f"({ENDS_WITHIN.total_seconds():g}s): the engine never ended it"
        ) from None


def calls(method: str, outcome: str) -> float:
    """How many of *method*'s checked calls have ended with *outcome*
    (`backend.data.scoped_writes.SCOPED_WRITE_CALLS`)."""
    return (
        REGISTRY.get_sample_value(
            "autogpt_scoped_write_calls_total",
            {"method": method, "outcome": outcome},
        )
        or 0.0
    )
