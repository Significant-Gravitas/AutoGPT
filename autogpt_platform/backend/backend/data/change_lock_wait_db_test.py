"""A membership, role, team or organization change waits a bounded time for its
locks (`backend.data.tenancy.CHANGE_LOCK_TIMEOUT`), once for all of them, then
answers busy, so the writes Postgres queues behind it never wait long."""

import asyncio
from datetime import timedelta
from uuid import uuid4

import pytest
from autogpt_libs.auth.permissions import OrgAction, TeamAction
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


async def _until_blocked_by(pid: int, holder: int, change: asyncio.Task) -> None:
    """Until the session *pid* waits on a lock *holder* holds, read live from
    Postgres, or *change* has ended."""
    while not change.done():
        rows = await prisma.query_raw(
            "SELECT $2::int = ANY(pg_blocking_pids($1::int)) AS blocked", pid, holder
        )
        if rows and rows[0]["blocked"]:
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
    the request still holds the scope. The bound is long here, so the write
    queues while the removal still waits, however slow the runner."""
    monkeypatch.setattr(tenancy, "CHANGE_LOCK_TIMEOUT", timedelta(seconds=30))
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
        async with asyncio.timeout(120):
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


async def test_a_change_waits_one_bound_for_all_of_its_locks(
    monkeypatch: pytest.MonkeyPatch,
):
    """A change takes its locks one statement after another: the member's,
    the organization's, then the team's, each held here by a request that
    lets go once the change has waited on it for most of the bound. The
    statements share one bound, so the change gives up waiting on the second,
    before it reaches the third; with a bound for each, it would have taken
    all three, the writes behind it waiting nearly three bounds."""
    bound = timedelta(seconds=6)
    monkeypatch.setattr(tenancy, "CHANGE_LOCK_TIMEOUT", bound)
    org, team, actor = (f"busy-{part}-{uuid4()}" for part in ("org", "team", "actor"))
    held = [
        _Held(f"tenancy:org-user:{org}:{actor}"),
        _Held(f"tenancy:org:{org}"),
        _Held(f"tenancy:team:{team}"),
    ]
    change_pid, started = 0, asyncio.Event()

    async def change() -> object:
        nonlocal change_pid
        async with prisma.tx(timeout=_TRANSACTION) as tx:
            change_pid = await _pid(tx)
            started.set()
            return await tenancy.lock_live_org_or_team_permission_scope(
                tx,
                actor,
                org,
                team,
                OrgAction.MANAGE_WORKSPACES,
                TeamAction.MANAGE_MEMBERS,
            )

    for request in held:
        await request.start()
    changing = asyncio.create_task(change())
    let_go = 0
    try:
        async with asyncio.timeout(120):
            await started.wait()
            for request in held:
                await _until_blocked_by(change_pid, request.pid, changing)
                await asyncio.sleep(0.6 * bound.total_seconds())
                if changing.done():
                    break
                request.let_go()
                let_go += 1
            outcome = (await asyncio.gather(changing, return_exceptions=True))[0]
    finally:
        for request in held:
            await request.ended()
        changing.cancel()
        await asyncio.gather(changing, return_exceptions=True)

    assert (type(outcome).__name__, let_go) == ("OrganizationBusyError", 1)


async def test_a_change_that_has_its_locks_keeps_its_transactions_lock_timeout():
    """The bound is the lock statements' alone: once the change has its locks,
    its transaction waits for any other lock as it would have."""
    async with prisma.tx(timeout=_TRANSACTION) as tx:
        await tx.query_raw("SELECT set_config('lock_timeout', '7s', true)")
        await tenancy.lock_live_org_scope(tx, f"free-org-{uuid4()}")
        rows = await tx.query_raw("SELECT current_setting('lock_timeout') AS t")

    assert rows[0]["t"] == "7s"
