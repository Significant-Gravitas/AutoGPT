"""A membership, role, team or organization change waits a bounded time for its
locks (`backend.data.tenancy.CHANGE_LOCK_TIMEOUT`), then answers busy, so the
writes Postgres queues behind it never wait long."""

import asyncio
from datetime import timedelta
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
_TRANSACTION = timedelta(seconds=60)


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


async def test_a_change_answers_busy_at_its_bound_and_the_writes_behind_it_go_on():
    """A request holds an organization's scope, shared; a removal queues for
    the exclusive side; a write sent after it queues behind the removal, as
    Postgres queues a shared request behind a waiting exclusive one. The
    removal answers busy at its bound, and the write then goes through while
    the request still holds the scope. The bound is the real one: the write
    has to queue while the removal still waits."""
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
        async with asyncio.timeout(20):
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


async def test_a_change_that_has_its_locks_keeps_its_transactions_lock_timeout():
    """The bound is the lock statement's alone: once the change has its locks,
    its transaction waits for any other lock as it would have."""
    async with prisma.tx(timeout=_TRANSACTION) as tx:
        await tx.query_raw("SELECT set_config('lock_timeout', '7s', true)")
        await tenancy.lock_live_org_scope(tx, f"free-org-{uuid4()}")
        rows = await tx.query_raw("SELECT current_setting('lock_timeout') AS t")

    assert rows[0]["t"] == "7s"
