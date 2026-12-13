"""The rule, against Postgres, through the database manager's own app: a write
made for someone takes the scope's locks, checks their access and writes, all
in its one call, then lets go (`backend.data.scoped_writes`).

Each replica is a `DatabaseManager` app served in process the way another
process would serve it (`AnotherProcess`): the caller's own ``acting_for``
reaches it only as the header its call carries. The write is a node's output
(`upsert_execution_output`); waits are read from ``pg_locks``, not timed.
"""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    asynccontextmanager,
)
from datetime import datetime, timedelta, timezone
from typing import Any, cast

import httpx
import pytest
import pytest_asyncio
from prisma.actions import AgentNodeExecutionInputOutputActions
from prisma.enums import OrgMemberStatus

from backend.api.request_path.conftest import (
    Account,
    Accounts,
    held_exclusively,
    waiting_on,
)
from backend.blocks.io import AgentInputBlock
from backend.data import request_slots, tenancy
from backend.data.acting_for import acting_for
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManager, DatabaseManagerAsyncClient
from backend.data.execution import create_graph_execution
from backend.data.round_trip_count import RoundTrips
from backend.data.scoped_writes import ScopedWriteRefused
from backend.data.scoped_writes_test import AnotherProcess
from backend.util import service as service_module
from backend.util.exceptions import ScopeLocksBusyError
from backend.util.service import get_service_client
from backend.util.service_auth import internal_auth_headers

pytestmark = pytest.mark.asyncio(loop_scope="session")

CountRoundTrips = Callable[[], AbstractContextManager[RoundTrips]]
# Bounds far above anything here takes, so a wrong answer fails rather than
# hangs; nothing is asserted against them.
WAIT = 30
HOLD = timedelta(seconds=120)


class _Runs(Accounts):
    """Accounts, and a node run in a workflow of theirs to write outputs for;
    the runs go first when the test ends."""

    def __init__(self) -> None:
        super().__init__()
        self.run_ids: list[str] = []

    async def node_run(
        self, account: Account, org_id: str | None = None, team_id: str | None = None
    ) -> str:
        """A running node in a workflow *account* made, by default in its
        personal org's default team."""
        org_id, team_id = org_id or account.org_id, team_id or account.team_id
        workflow = await self.workflow(account, org_id, team_id)
        node = await prisma.agentnode.create(
            data={
                "agentBlockId": AgentInputBlock().id,
                "agentGraphId": workflow.graph_id,
                "agentGraphVersion": 1,
            }
        )
        run = await create_graph_execution(
            graph_id=workflow.graph_id,
            graph_version=1,
            starting_nodes_input=[(node.id, {"name": "in", "value": 1})],
            inputs={},
            user_id=account.user_id,
            organization_id=org_id,
            team_id=team_id,
        )
        self.run_ids.append(run.id)
        return run.node_executions[0].node_exec_id

    async def clean_up(self) -> None:
        await prisma.agentgraphexecution.delete_many(where={"id": {"in": self.run_ids}})
        await super().clean_up()


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[_Runs]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    block = AgentInputBlock()
    await prisma.agentblock.upsert(
        where={"id": block.id},
        data={
            "create": {
                "id": block.id,
                "name": block.name,
                "inputSchema": "{}",
                "outputSchema": "{}",
            },
            "update": {},
        },
    )
    made = _Runs()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


@pytest.fixture
def replica(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[], AbstractAsyncContextManager[DatabaseManagerAsyncClient]]:
    """Start a database manager replica of its own, and a client that
    reaches only it, as ``async with replica() as client:``."""
    monkeypatch.setattr(service_module, "instrument_fastapi", lambda *_a, **_k: None)

    @asynccontextmanager
    async def start() -> AsyncIterator[DatabaseManagerAsyncClient]:
        client = get_service_client(DatabaseManagerAsyncClient)
        inner = cast(Any, client)
        inner._async_clients[asyncio.get_running_loop()] = httpx.AsyncClient(
            transport=AnotherProcess(DatabaseManager().build_fastapi_app()),
            base_url=inner.base_url,
            headers=internal_auth_headers(),
        )
        try:
            yield client
        finally:
            await inner.aclose()

    return start


async def _outputs(node_exec_id: str) -> int:
    return await prisma.agentnodeexecutioninputoutput.count(
        where={"referencedByOutputExecId": node_exec_id}
    )


async def _write(
    client: DatabaseManagerAsyncClient,
    account: Account,
    node_exec_id: str,
    org_id: str | None = None,
    team_id: str | None = None,
) -> None:
    """One output, written for *account* in its scope (by default its
    personal org's default team)."""
    with acting_for(
        account.user_id,
        org_id or account.org_id,
        team_id or account.team_id,
        "execute",
    ):
        await client.upsert_execution_output(node_exec_id, "out", {"n": 1})


def _membership_reads(counted: RoundTrips) -> int:
    read = "queryRaw " + " ".join(tenancy._LIVE_MEMBERSHIP.split())[:40]
    return sum(call.startswith(read) for call in counted.calls)


async def _team_org_member(accounts: _Runs) -> tuple[Account, str, str]:
    """Someone in a team org another person made, in its default team."""
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    return member, org_id, team_id


async def test_a_personal_owners_writes_take_no_lock_and_no_transaction(
    accounts: _Runs, replica, round_trips: CountRoundTrips
):
    """At home, no change can end their access, so each write reads their
    membership once, in its own call, and writes: nothing waits on it."""
    me = await accounts.personal()
    node_run = await accounts.node_run(me)

    async with replica() as client:
        with round_trips() as counted:
            for _ in range(3):
                await _write(client, me, node_run)

    made = str(counted)
    assert counted.lock_statements == 0, made
    assert counted.transactions == 0, made
    assert _membership_reads(counted) == 3, made
    assert await _outputs(node_run) == 3


@pytest.mark.parametrize(
    "change, refused",
    [
        ("membership suspended", True),
        ("org deleted", True),
        ("another team of the org", False),
    ],
)
async def test_where_a_personal_owner_takes_the_locks_or_is_refused(
    accounts: _Runs, replica, round_trips: CountRoundTrips, change: str, refused: bool
):
    """The skip is decided from the row read in the call: a membership that
    isn't live is refused, and a team of the personal org other than its
    default can be archived or left, so a write there takes the locks."""
    me = await accounts.personal()
    node_run = await accounts.node_run(me)
    team_id = me.team_id
    if change == "membership suspended":
        await prisma.orgmember.update(
            where={"orgId_userId": {"orgId": me.org_id, "userId": me.user_id}},
            data={"status": OrgMemberStatus.SUSPENDED},
        )
    elif change == "org deleted":
        await prisma.organization.update(
            where={"id": me.org_id}, data={"deletedAt": datetime.now(timezone.utc)}
        )
    else:
        team_id = await accounts.team(me.org_id, me)

    async with replica() as client:
        with round_trips() as counted:
            if refused:
                with pytest.raises(ScopedWriteRefused):
                    await _write(client, me, node_run, team_id=team_id)
            else:
                await _write(client, me, node_run, team_id=team_id)

    made = str(counted)
    assert await _outputs(node_run) == int(not refused)
    if refused:
        # Refused on the first read, before any lock.
        assert counted.lock_statements == 0, made
        assert _membership_reads(counted) == 1, made
    else:
        assert counted.lock_statements_on("tenancy") == 1, made
        assert counted.transactions == 1, made


async def test_a_team_org_write_locks_its_scope_in_one_bounded_transaction(
    accounts: _Runs, replica, round_trips: CountRoundTrips
):
    """Read, begin, bound the lock waits, lock, read again, write, commit: the
    scope's three locks in one statement, then the membership read under
    them. The org's owner too: only a personal org skips the locks."""
    owner = await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    node_run = await accounts.node_run(owner, org_id, team_id)

    async with replica() as client:
        with round_trips() as counted:
            await _write(client, owner, node_run, org_id, team_id)

    made = str(counted)
    assert counted.transactions == 1, made
    assert counted.lock_statements_on("tenancy") == 1, made
    assert _membership_reads(counted) == 2, made
    started = counted.calls.index("transaction start")
    assert counted.calls[started + 1].startswith(
        "queryRaw SELECT set_config('lock_timeout'"
    ), made
    assert await _outputs(node_run) == 1


async def test_the_scope_is_locked_org_user_then_org_then_team(
    accounts: _Runs, replica
):
    """The order membership, role and team changes take them; Postgres
    evaluates the lock statement's columns left to right, which its manual
    doesn't promise, so each wait is read from ``pg_locks`` in turn."""
    member, org_id, team_id = await _team_org_member(accounts)
    node_run = await accounts.node_run(member, org_id, team_id)
    keys = [
        f"tenancy:org-user:{org_id}:{member.user_id}",
        f"tenancy:org:{org_id}",
        f"tenancy:team:{team_id}",
    ]
    waited: list[str] = []

    async with replica() as client:
        async with (
            held_exclusively(keys[0]) as commit_org_user,
            held_exclusively(keys[1]) as commit_org,
            held_exclusively(keys[2]) as commit_team,
        ):
            writing = asyncio.create_task(
                _write(client, member, node_run, org_id, team_id)
            )
            try:
                for commit in (commit_org_user, commit_org, commit_team):
                    waited.append(await waiting_on(keys))
                    await commit()
            finally:
                for commit in (commit_org_user, commit_org, commit_team):
                    await commit()
                async with asyncio.timeout(WAIT):
                    await writing

    assert waited == keys
    assert await _outputs(node_run) == 1


async def test_a_removal_waits_for_a_write_under_way_and_refuses_the_next(
    accounts: _Runs, replica, monkeypatch: pytest.MonkeyPatch
):
    """The write is paused after its check, before it writes. A removal then
    waits for it, seen in ``pg_locks``; once let go, the write lands and the
    removal commits after it. The next write, sent to another replica, reads
    the removal and is refused."""
    member, org_id, team_id = await _team_org_member(accounts)
    node_run = await accounts.node_run(member, org_id, team_id)
    paused, go_on = asyncio.Event(), asyncio.Event()
    create = AgentNodeExecutionInputOutputActions.create

    async def create_after_the_pause(self, *args, **kwargs):
        paused.set()
        await go_on.wait()
        return await create(self, *args, **kwargs)

    monkeypatch.setattr(
        AgentNodeExecutionInputOutputActions, "create", create_after_the_pause
    )
    removed = asyncio.Event()

    async def remove() -> None:
        async with prisma.tx(timeout=HOLD) as tx:
            # Its trigger takes the exclusive side of the scope's locks.
            await tx.orgmember.update(
                where={"orgId_userId": {"orgId": org_id, "userId": member.user_id}},
                data={"status": OrgMemberStatus.SUSPENDED},
            )
        removed.set()

    async with replica() as first, replica() as second:
        writing = asyncio.create_task(_write(first, member, node_run, org_id, team_id))
        removal: asyncio.Task | None = None
        try:
            async with asyncio.timeout(WAIT):
                await paused.wait()
            removal = asyncio.create_task(remove())
            org_user = f"tenancy:org-user:{org_id}:{member.user_id}"
            assert await waiting_on([org_user]) == org_user
            assert not removed.is_set()
        finally:
            # The write goes on before anything waits on the removal.
            go_on.set()
            async with asyncio.timeout(WAIT):
                await writing
                if removal is not None:
                    await removal
        assert await _outputs(node_run) == 1

        monkeypatch.setattr(AgentNodeExecutionInputOutputActions, "create", create)
        with pytest.raises(ScopedWriteRefused):
            await _write(second, member, node_run, org_id, team_id)

    assert await _outputs(node_run) == 1


async def test_a_write_waiting_for_a_removal_reads_it_and_is_refused(
    accounts: _Runs, replica
):
    """The removal has changed the membership and holds its locks. The write
    reads the member as active on its first read, so it takes the locks and
    waits; once the removal commits, its read under the locks is the one
    that decides."""
    member, org_id, team_id = await _team_org_member(accounts)
    node_run = await accounts.node_run(member, org_id, team_id)
    removed, commit = asyncio.Event(), asyncio.Event()

    async def remove() -> None:
        async with prisma.tx(timeout=HOLD) as tx:
            await tx.orgmember.update(
                where={"orgId_userId": {"orgId": org_id, "userId": member.user_id}},
                data={"status": OrgMemberStatus.SUSPENDED},
            )
            removed.set()
            await commit.wait()

    async with replica() as client:
        removal = asyncio.create_task(remove())
        writing: asyncio.Task | None = None
        try:
            async with asyncio.timeout(WAIT):
                await removed.wait()
            writing = asyncio.create_task(
                _write(client, member, node_run, org_id, team_id)
            )
            org_user = f"tenancy:org-user:{org_id}:{member.user_id}"
            assert await waiting_on([org_user]) == org_user
        finally:
            commit.set()
            async with asyncio.timeout(WAIT):
                await removal
                outcome = (
                    (await asyncio.gather(writing, return_exceptions=True))[0]
                    if writing
                    else None
                )

    assert isinstance(outcome, ScopedWriteRefused), outcome
    assert await _outputs(node_run) == 0


async def test_any_replica_answers_from_the_database_alone(accounts: _Runs, replica):
    """Nothing one replica read changes another's answer, or its own: each
    call reads the membership as it is now."""
    member, org_id, team_id = await _team_org_member(accounts)
    node_run = await accounts.node_run(member, org_id, team_id)
    where = {"orgId_userId": {"orgId": org_id, "userId": member.user_id}}

    async with replica() as first, replica() as second:
        await _write(first, member, node_run, org_id, team_id)
        await prisma.orgmember.update(
            where=where, data={"status": OrgMemberStatus.SUSPENDED}
        )
        for client in (second, first):
            with pytest.raises(ScopedWriteRefused):
                await _write(client, member, node_run, org_id, team_id)
        await prisma.orgmember.update(
            where=where, data={"status": OrgMemberStatus.ACTIVE}
        )
        for client in (second, first):
            await _write(client, member, node_run, org_id, team_id)

    assert await _outputs(node_run) == 3


async def test_a_change_held_past_the_bound_fails_the_write_and_frees_its_slot(
    accounts: _Runs, replica, monkeypatch: pytest.MonkeyPatch
):
    """A change stuck holding the scope's locks fails a write outside a
    request once its wait passes the bound, with the busy error its clients
    retry, rather than keeping its slot. With one slot, a write in another
    team org, which needs it, then goes through while the change still
    holds on."""
    monkeypatch.setattr(tenancy, "OUTSIDE_REQUEST_LOCK_TIMEOUT", timedelta(seconds=1))
    monkeypatch.setitem(
        request_slots._slots, asyncio.get_running_loop(), asyncio.Semaphore(1)
    )
    member, org_id, team_id = await _team_org_member(accounts)
    node_run = await accounts.node_run(member, org_id, team_id)
    other_owner = await accounts.personal()
    other_org, other_team = await accounts.team_org(other_owner)
    other_run = await accounts.node_run(other_owner, other_org, other_team)
    org_user = f"tenancy:org-user:{org_id}:{member.user_id}"

    async with replica() as client:
        async with held_exclusively(org_user):
            writing = asyncio.create_task(
                _write(client, member, node_run, org_id, team_id)
            )
            # Ten times the bound: past it the write has failed, or never will.
            done, _ = await asyncio.wait({writing}, timeout=10)
            if writing in done:
                async with asyncio.timeout(WAIT):
                    await _write(client, other_owner, other_run, other_org, other_team)
        outcome = (await asyncio.gather(writing, return_exceptions=True))[0]

    assert writing in done, "the write waited past its bound"
    assert isinstance(outcome, ScopeLocksBusyError), outcome
    assert await _outputs(node_run) == 0
    assert await _outputs(other_run) == 1
