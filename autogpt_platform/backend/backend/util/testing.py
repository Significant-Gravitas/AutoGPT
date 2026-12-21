"""Lightweight helpers for tests that must inspect local infrastructure, break
it on purpose, prove that reads run side by side, run on a clock they
control, or read the SQL of a migration."""

import asyncio
import re
import selectors
import socket
from asyncio import open_connection
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager
from functools import cache
from pathlib import Path
from typing import Any, NoReturn, Self, TypeVar
from unittest.mock import patch

from backend.data import redis_client
from backend.data.db import prisma

T = TypeVar("T")


@cache
def is_tcp_port_reachable(
    host: str,
    port: int,
    *,
    timeout: float = 1.0,
) -> bool:
    """Return whether a TCP endpoint accepts a connection within ``timeout``.

    This deliberately avoids service clients with retry policies so it is safe
    to call from module-level pytest skip markers during collection. Results
    are cached so modules that share an endpoint only wait for one probe.
    """
    try:
        connection = socket.create_connection((host, port), timeout=timeout)
    except OSError:
        return False

    connection.close()
    return True


async def unreachable_tcp_endpoints(
    endpoints: dict[str, tuple[str, int]], *, within: float
) -> list[str]:
    """The ``endpoints`` that accepted no TCP connection within ``within``
    seconds, each named with its address.

    Each is tried again until then, so a service still starting gets its
    time, and one that is down is reported instead of leaving its clients
    retrying forever. Not cached, unlike :func:`is_tcp_port_reachable`.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + within
    waiting = dict(endpoints)
    while True:
        for name, (host, port) in list(waiting.items()):
            try:
                _, writer = await asyncio.wait_for(
                    asyncio.open_connection(host, port), timeout=1.0
                )
            except (OSError, TimeoutError):
                continue
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
            del waiting[name]
        if not waiting or loop.time() >= deadline:
            break
        await asyncio.sleep(0.5)
    return [f"{name} at {host}:{port}" for name, (host, port) in waiting.items()]


# The Prisma client methods every database use goes through.
_PRISMA_ENTRY_POINTS = ("tx", "query_raw", "execute_raw", "query_first", "_execute")


@contextmanager
def no_local_database() -> Iterator[None]:
    """This process's Prisma client as the platform-linking service and the
    bot have it: never connected (`AppService.lifespan` connects Redis only).
    Any use of it inside fails the test, so a check made locally, from
    `backend.data.tenancy`, instead of over RPC can't pass. Each method it
    stands in for must exist: one that Prisma renamed would be left to work,
    and the test would prove nothing."""
    from backend.data import db

    def touched(*_args, **_kwargs):
        raise AssertionError("Prisma was used in a process with no database")

    with ExitStack() as stack:
        for name in _PRISMA_ENTRY_POINTS:
            if not hasattr(db.prisma, name):
                raise AssertionError(
                    f"Prisma has no {name} to stand in for: update no_local_database"
                )
            stack.enter_context(patch.object(db.prisma, name, new=touched))
        yield


class Rendezvous:
    """Fakes that answer only once all ``parties`` of them are being awaited.

    Proves calls run side by side without timing them: code that awaits the
    fakes one after another never gets past the first, which fails with
    ``TimeoutError`` instead of letting the test pass. ``timeout`` only bounds
    that failure; side-by-side callers meet at once.
    """

    def __init__(self, parties: int, *, timeout: float = 10.0) -> None:
        self._barrier = asyncio.Barrier(parties)
        self._timeout = timeout

    async def arrive(self) -> None:
        async with asyncio.timeout(self._timeout):
            await self._barrier.wait()

    def returning(self, value: T) -> Callable[..., Awaitable[T]]:
        """An async stand-in that arrives here, then answers ``value``."""

        async def fake(*_args: object, **_kwargs: object) -> T:
            await self.arrive()
            return value

        return fake


class DroppedCancel:
    """A stand-in for a call that drops a cancel, as a service RPC does when
    the cancel lands while it opens a connection (anyio before 4.16).

    Once ``armed``, the first call stays in flight until it is cancelled,
    then answers ``True`` instead of raising, leaving its task marked
    cancelling. Every other call answers ``True`` at once.
    """

    def __init__(self, *, armed: bool = True) -> None:
        self.armed = armed
        self.in_flight = asyncio.Event()
        self.dropped = False

    async def call(self, *_args: object, **_kwargs: object) -> bool:
        if not self.armed or self.in_flight.is_set():
            return True
        self.in_flight.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.dropped = True
        return True


async def cancel_left_running(*tasks: asyncio.Task) -> None:
    """For a test's ``finally``: cancel each of *tasks* still running and
    wait for them, at most 10 s.

    A test that waits for a loop's stopper with a timeout leaves the loop
    running when a regression keeps it going, and with a call answering at
    once, as :class:`DroppedCancel`'s do once it has dropped its cancel, the
    loop would spin on into later tests. Its own test fails instead, and this
    cancels it: only the first cancel is dropped, so the next one ends it.
    """
    running = [task for task in tasks if not task.done()]
    for task in running:
        task.cancel()
    if running:
        await asyncio.wait(running, timeout=10)


def run_on_a_controlled_clock(coro: Coroutine[Any, Any, T]) -> T:
    """From a sync test, run *coro* to its end on a new event loop whose clock
    moves only while the loop waits, and return what it returns.

    Each time the loop would wait for its next timer, its clock jumps to that
    timer instead, so ``loop.time()``, ``asyncio.sleep`` and every timeout
    count fake seconds. A sleep of 0.95 s under a 1 s timeout then ends first
    however long the runner holds the thread, where on the real clock both
    can come due while it is held, and the timeout cuts a call that was in
    time; and a hang reaches its test's cap at once.

    Only for code that waits on its own timers and in-memory fakes, since the
    clock jumps past work it cannot see. So the loop refuses
    ``run_in_executor`` (``asyncio.to_thread`` and DNS lookups with it), and
    raises rather than blocks when nothing is scheduled to wake it: give every
    wait a cap. A socket waited on under a timeout is still cut at once.

    What *coro* leaves running is cancelled and the loop closed, as
    ``asyncio.run`` does, but the thread's event loop stays set, so the async
    tests after this one keep theirs.
    """
    with asyncio.Runner(loop_factory=_ControlledClockLoop) as runner:
        return runner.run(coro)


class _ControlledClockLoop(asyncio.SelectorEventLoop):
    """An event loop that tells the time by its ``_SkipAheadSelector``, and
    runs nothing on a thread, whose work its clock would jump past."""

    def __init__(self) -> None:
        self._skipping = _SkipAheadSelector()
        super().__init__(self._skipping)

    def time(self) -> float:
        return self._skipping.now

    def run_in_executor(
        self, executor: object, func: object, *args: object
    ) -> NoReturn:
        raise RuntimeError(
            "No threads on a controlled clock: it jumps to its next timer while "
            "they work, so a timeout around one fires at once"
        )


class _SkipAheadSelector(selectors.DefaultSelector):
    """A selector that never waits out a timeout: it polls, and when nothing
    is ready moves its clock on by the *timeout* the loop would have waited,
    to the loop's next timer."""

    def __init__(self) -> None:
        super().__init__()
        self.now = 0.0

    def select(
        self, timeout: float | None = None
    ) -> list[tuple[selectors.SelectorKey, int]]:
        if timeout is None:
            # No timer to move to, and no thread to wake the loop: it would
            # block for good.
            raise RuntimeError(
                "Nothing is scheduled to wake the controlled clock's loop: the "
                "coroutine waits for something no timer ends; give it a cap"
            )
        events = super().select(0)
        if not events:
            self.now += timeout
        return events


class TcpProxy:
    """Forwards each TCP connection to ``upstream`` until a test breaks it.

    ``drop()`` closes every connection it carries, as a restarting server
    does. ``black_hole`` keeps them open but forwards nothing either way, as a
    network partition does: no FIN, no RST, so only a reply that never comes
    gives it away.
    """

    def __init__(self, upstream: tuple[str, int]) -> None:
        self.upstream = upstream
        self.black_hole = False
        self.address: tuple[str, int] = ("127.0.0.1", 0)
        self._server: asyncio.Server | None = None
        self._writers: set[asyncio.StreamWriter] = set()
        # Accept handlers and pipes, so leaving the context stops them all.
        self._tasks: set[asyncio.Task] = set()
        self._closed = False

    async def __aenter__(self) -> Self:
        self._server = await asyncio.start_server(self._accept, "127.0.0.1", 0)
        self.address = self._server.sockets[0].getsockname()[:2]
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self._closed = True
        if self._server is not None:
            self._server.close()
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        try:
            # Bounded, so a task that outlives its cancel fails the test
            # instead of hanging it: the suite has no per-test timeout.
            async with asyncio.timeout(5):
                await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            self.drop()
            if self._server is not None:
                async with asyncio.timeout(5):
                    await self._server.wait_closed()

    def drop(self) -> None:
        for writer in self._writers:
            writer.close()
        self._writers.clear()

    async def _accept(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        # Registered first, so drop() closes it even if this is cancelled.
        self._writers.add(writer)
        if self._closed:
            writer.close()
            return
        self._track(asyncio.current_task())
        try:
            up_reader, up_writer = await open_connection(*self.upstream)
        except OSError:
            writer.close()
            return
        if self._closed:  # left the context while connecting
            writer.close()
            up_writer.close()
            return
        self._writers.add(up_writer)
        for source, sink in ((reader, up_writer), (up_reader, writer)):
            self._track(asyncio.create_task(self._pipe(source, sink)))

    def _track(self, task: asyncio.Task | None) -> None:
        if task is None:
            return
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _pipe(
        self, source: asyncio.StreamReader, sink: asyncio.StreamWriter
    ) -> None:
        try:
            while data := await source.read(65536):
                if self.black_hole:
                    continue
                sink.write(data)
                await sink.drain()
        except OSError:
            pass
        finally:
            sink.close()


@asynccontextmanager
async def redis_shard_proxies() -> AsyncIterator[Callable[[str], Awaitable[TcpProxy]]]:
    """Yield ``route(channel)``, which sends that channel's shard-pinned
    pub/sub connections through a new ``TcpProxy`` to the shard that really
    owns it, and returns the proxy to break. The cluster client and every
    other channel still go direct."""
    real_resolve = redis_client.resolve_shard_for_channel
    routes: dict[str, TcpProxy] = {}

    def resolve(channel: str) -> tuple[str, int]:
        proxy = routes.get(channel)
        return proxy.address if proxy else real_resolve(channel)

    async with AsyncExitStack() as stack:

        async def route(channel: str) -> TcpProxy:
            proxy = TcpProxy(real_resolve(channel))
            routes[channel] = await stack.enter_async_context(proxy)
            return proxy

        with patch.object(redis_client, "resolve_shard_for_channel", resolve):
            yield route


MIGRATIONS = Path(__file__).parents[2] / "migrations"

# The organization tests name by a fixed ID where the organization itself
# doesn't matter.
TEST_ORG_ID = "org-test"


async def join_test_org(user_id: str, org_id: str = TEST_ORG_ID) -> str:
    """Make *user_id* an active member of the organization *org_id*, made
    first if it isn't there, and return its ID. The database refuses a
    workflow, library entry, preset, folder, expert, API key, listing or
    webhook whose owner isn't an active member of its organization
    (migration 20261222120202_tenancy_guards)."""
    await prisma.organization.upsert(
        where={"id": org_id},
        data={
            "create": {"id": org_id, "name": "Test organization", "slug": org_id},
            "update": {},
        },
    )
    await prisma.orgmember.upsert(
        where={"orgId_userId": {"orgId": org_id, "userId": user_id}},
        data={
            "create": {"orgId": org_id, "userId": user_id, "status": "ACTIVE"},
            "update": {"status": "ACTIVE"},
        },
    )
    return org_id


def moved_migration_sql(source: str, *steps: str) -> str:
    """What the migrations *steps* (folders under ``migrations/``) hold of the
    retired branch migration *source*: each part from its ``-- From <source>,``
    comment to the next ``-- From`` comment, in the order *steps* are given."""
    parts: list[str] = []
    for step in steps:
        text = migration_sql(step)
        parts += [
            part
            for part in re.split(r"(?m)^(?=-- From )", text)[1:]
            if part.startswith(f"-- From {source},")
        ]
    assert parts, f"no part of {steps} came from {source}"
    return "".join(parts)


def migration_sql(step: str) -> str:
    """The SQL of migration folder *step*, under ``migrations/``."""
    return (MIGRATIONS / step / "migration.sql").read_text(encoding="utf-8")


def without_commits(block: str) -> str:
    """A migration that commits between batches (one DO block, see
    20261219140101_personal_chats_to_default_team) without its COMMITs, so a
    test can run it inside a transaction it rolls back."""
    return re.sub(r"(?m)^\s*COMMIT;\n", "", block.replace("\r\n", "\n"))


def sql_statements(sql: str) -> list[str]:
    """The statements of plain *sql*, without its full-line comments. Not for
    a function body or a DO block, which hold semicolons of their own."""
    code = "\n".join(
        line for line in sql.splitlines() if not line.lstrip().startswith("--")
    )
    return [statement.strip() for statement in code.split(";") if statement.strip()]
