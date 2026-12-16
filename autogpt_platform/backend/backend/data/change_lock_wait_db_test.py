"""A membership, role, team or organization change waits a bounded time for its
locks (`backend.data.tenancy.CHANGE_LOCK_TIMEOUT`), once for all of them, then
answers busy, so the writes Postgres queues behind it never wait long. Only
the time its lock statements wait counts, which the tests count on a clock of
their own, not the time it spends between them."""

import asyncio
from datetime import timedelta
from typing import LiteralString, cast
from uuid import uuid4

import pytest
from prisma import Prisma

from backend.data import tenancy
from backend.data.db import prisma
from backend.util.exceptions import OrganizationBusyError

# The test server connects the client the tests share.
pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("server"),
]

_SHARED = "SELECT pg_advisory_xact_lock_shared(hashtextextended($1, 0))"
_TRANSACTION = timedelta(seconds=150)


async def _pid(tx: Prisma) -> int:
    rows = await tx.query_raw("SELECT pg_backend_pid() AS pid")
    return int(rows[0]["pid"])


async def _until_it_waits_for_a_lock(pid: int) -> None:
    """Until the session *pid* waits for a lock, read live from Postgres."""
    while True:
        rows = await prisma.query_raw(
            "SELECT wait_event_type FROM pg_stat_activity WHERE pid = $1", pid
        )
        if rows and rows[0]["wait_event_type"] == "Lock":
            return
        await asyncio.sleep(0.02)


class _Held:
    """A request holding one lock, shared, on a connection of its own, until
    it is let go."""

    def __init__(self, key: str) -> None:
        self.key = key
        self.pid = 0
        self._holding = asyncio.Event()
        self._let_go = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        self._task = asyncio.create_task(self._hold())
        await self._holding.wait()

    async def _hold(self) -> None:
        async with prisma.tx(timeout=_TRANSACTION) as tx:
            self.pid = await _pid(tx)
            await tx.execute_raw(_SHARED, self.key)
            self._holding.set()
            await self._let_go.wait()

    def let_go(self) -> None:
        self._let_go.set()

    async def ended(self) -> None:
        self.let_go()
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)


def test_a_change_waits_five_seconds_for_its_locks():
    assert tenancy.CHANGE_LOCK_TIMEOUT == timedelta(seconds=5)


async def test_a_change_answers_busy_at_its_bound_and_the_writes_behind_it_go_on(
    monkeypatch: pytest.MonkeyPatch,
):
    """A request holds an organization's scope, shared; a removal queues for
    the exclusive side; a write sent after it queues behind the removal, as
    Postgres queues a shared request behind a waiting exclusive one. The
    removal answers busy at its bound, and the write then goes through while
    the request still holds the scope. The bound, 5 s, is many times what the
    write takes to start and queue behind the removal, tens of milliseconds,
    so it queues while the removal still waits; the guard is ten times the
    bound and more."""
    monkeypatch.setattr(tenancy, "CHANGE_LOCK_TIMEOUT", timedelta(seconds=5))
    organization_id = f"busy-org-{uuid4()}"
    key = f"tenancy:org:{organization_id}"
    holding, let_go = asyncio.Event(), asyncio.Event()
    started = {"removal": asyncio.Event(), "write": asyncio.Event()}
    pids: dict[str, int] = {}

    async def request_holding_the_scope() -> None:
        async with prisma.tx(timeout=_TRANSACTION) as tx:
            await tx.execute_raw(_SHARED, key)
            holding.set()
            await let_go.wait()

    async def removal() -> None:
        async with prisma.tx(timeout=_TRANSACTION) as tx:
            pids["removal"] = await _pid(tx)
            started["removal"].set()
            await tenancy.lock_live_org_scope(tx, organization_id)

    async def write() -> str:
        async with prisma.tx(timeout=_TRANSACTION) as tx:
            pids["write"] = await _pid(tx)
            started["write"].set()
            await tx.execute_raw(_SHARED, key)
            return "written"

    tasks = [asyncio.create_task(request_holding_the_scope())]
    try:
        async with asyncio.timeout(60):
            await holding.wait()
            removing = asyncio.create_task(removal())
            tasks.append(removing)
            await started["removal"].wait()
            await _until_it_waits_for_a_lock(pids["removal"])
            writing = asyncio.create_task(write())
            tasks.append(writing)
            await started["write"].wait()
            await _until_it_waits_for_a_lock(pids["write"])

            with pytest.raises(OrganizationBusyError):
                await removing
            written = await writing
            request_still_holds = not tasks[0].done()
    finally:
        let_go.set()
        await asyncio.gather(*tasks, return_exceptions=True)

    assert (written, request_still_holds) == ("written", True)


class _Clock:
    """Stands in for the clock a change's lock waits are counted on
    (`tenancy._monotonic`): it moves only when told to."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class _Recording:
    """A transaction a change takes its locks on, through which each lock
    statement says how long it may wait (its bound, in milliseconds), and
    takes *each_statement* seconds of *clock*'s time. Anything else goes
    straight to the transaction."""

    def __init__(self, tx: Prisma, clock: _Clock, each_statement: float) -> None:
        self.tx = tx
        self.clock = clock
        self.each_statement = each_statement
        self.bounds: list[int] = []

    async def execute_raw(self, query: str, *args: object) -> int:
        if "set_config('lock_timeout'" in query:
            self.bounds.append(int(str(args[1])))
            self.clock.now += self.each_statement
        return await self.tx.execute_raw(cast(LiteralString, query), *args)

    def __getattr__(self, name: str) -> object:
        return getattr(self.tx, name)


def _recording(tx: Prisma, clock: _Clock, each_statement: float) -> Prisma:
    return cast(Prisma, _Recording(tx, clock, each_statement))


def _bounds(client: Prisma) -> list[int]:
    return cast(_Recording, client).bounds


async def _three_lock_statements(client: Prisma, org: str, team: str, member: str):
    """A change's locks in three statements: the member's, the organization's,
    then the team's."""
    await tenancy.lock_live_org_membership_scope(client, org, member)
    await tenancy.lock_live_team_scope(client, team)


async def test_each_lock_statement_of_a_change_waits_only_what_is_left(
    monkeypatch: pytest.MonkeyPatch,
):
    """Each of a change's lock statements waits 3 s of its 5: the second
    may wait the 2 s left, and the third, with none left, still takes the
    team's lock, which nobody holds."""
    clock = _Clock()
    monkeypatch.setattr(tenancy, "_monotonic", clock)
    org, team, member = (f"free-{part}-{uuid4()}" for part in ("org", "team", "member"))

    async with prisma.tx(timeout=_TRANSACTION) as tx:
        client = _recording(tx, clock, each_statement=3.0)
        await _three_lock_statements(client, org, team, member)

    assert _bounds(client) == [5000, 2000, 1]


async def test_a_change_with_no_wait_left_answers_busy_at_a_held_lock(
    monkeypatch: pytest.MonkeyPatch,
):
    """As above, but a request holds the team's lock: the third statement,
    with no wait left, tries it once and answers busy, without waiting."""
    clock = _Clock()
    monkeypatch.setattr(tenancy, "_monotonic", clock)
    org, team, member = (f"held-{part}-{uuid4()}" for part in ("org", "team", "member"))
    held = _Held(f"tenancy:team:{team}")
    await held.start()
    try:
        async with prisma.tx(timeout=_TRANSACTION) as tx:
            client = _recording(tx, clock, each_statement=3.0)
            with pytest.raises(OrganizationBusyError):
                await _three_lock_statements(client, org, team, member)
    finally:
        await held.ended()

    assert _bounds(client) == [5000, 2000, 1]


async def test_work_between_a_changes_lock_statements_spends_none_of_its_wait(
    monkeypatch: pytest.MonkeyPatch,
):
    """A change that takes a minute of work between its lock statements, and
    waits for no lock, still has its whole wait at its last one: only lock
    waits count, so a slow change meets no busy answer nobody caused."""
    clock = _Clock()
    monkeypatch.setattr(tenancy, "_monotonic", clock)
    org, team, member = (f"slow-{part}-{uuid4()}" for part in ("org", "team", "member"))

    async with prisma.tx(timeout=_TRANSACTION) as tx:
        client = _recording(tx, clock, each_statement=0.0)
        await tenancy.lock_live_org_membership_scope(client, org, member)
        clock.now += 60
        await tenancy.lock_live_team_scope(client, team)

    assert _bounds(client) == [5000, 5000, 5000]


@pytest.mark.parametrize("members", [1, 3])
async def test_a_change_that_has_its_locks_keeps_its_transactions_lock_timeout(
    members: int,
):
    """The bound is the lock statements' alone: once the change has its locks,
    one person's or several people's in one statement, its transaction waits
    for any other lock as it would have."""
    org = f"free-org-{uuid4()}"
    async with prisma.tx(timeout=_TRANSACTION) as tx:
        await tx.query_raw("SELECT set_config('lock_timeout', '7s', true)")
        await tenancy.lock_live_org_membership_scopes(
            tx, org, [f"member-{uuid4()}" for _ in range(members)]
        )
        rows = await tx.query_raw("SELECT current_setting('lock_timeout') AS t")

    assert rows[0]["t"] == "7s"
