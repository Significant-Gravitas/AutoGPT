"""A team org member's request takes the scope's shared locks in one statement,
then reads the membership in the next (`backend.data.tenancy._lock_live_scope`).

The statement must wait for the locks in the order membership, role, team and
org changes take them, org-user, org, team; Postgres evaluates a select list
left to right, which its manual doesn't promise, so the order is read here from
``pg_locks`` while each lock is held against it in turn. And the read must come
after the wait: a change that commits while the request waits is then what it
reads.
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractContextManager, asynccontextmanager
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from prisma.enums import OrgMemberStatus

from backend.api.request_path.conftest import Account, Accounts
from backend.data import tenancy
from backend.data.db import prisma
from backend.data.round_trip_count import RoundTrips

pytestmark = pytest.mark.asyncio(loop_scope="session")

LIBRARY = "/api/library/agents"
# Bounds far above anything here takes, so a wrong answer fails rather than
# hangs; nothing is asserted against them.
WAIT = 30
HOLD = timedelta(seconds=120)


async def _team_member(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> tuple[Account, str, str]:
    """Me, in a team org someone else made, and the org and its team.
    Organizations are on, so the request may act there."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner, me = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(me, org_id, team_id)
    return me, org_id, team_id


async def _waiting_on(keys: list[str]) -> str:
    """The one of *keys* a session is waiting to lock, once one is."""
    values = ", ".join(f"(${n}::text)" for n in range(1, len(keys) + 1))
    async with asyncio.timeout(WAIT):
        while True:
            rows = await prisma.query_raw(
                f"""
                SELECT k.key
                FROM (VALUES {values}) AS k(key)
                JOIN pg_locks l
                  ON l.locktype = 'advisory'
                 AND NOT l.granted
                 AND l.objsubid = 1
                 AND l.classid::bigint
                     = (hashtextextended(k.key, 0) >> 32) & 4294967295
                 AND l.objid::bigint = hashtextextended(k.key, 0) & 4294967295
                """,
                *keys,
            )
            if rows:
                assert len(rows) == 1, rows
                return rows[0]["key"]
            await asyncio.sleep(0.05)


@asynccontextmanager
async def _held_exclusively(
    key: str,
) -> AsyncIterator[Callable[[], Awaitable[None]]]:
    """Hold the exclusive side of *key* in a transaction of its own, as a
    membership change does, until the yielded call commits it."""
    held, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        async with prisma.tx(timeout=HOLD) as tx:
            await tx.execute_raw(
                "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", key
            )
            held.set()
            await release.wait()

    holding = asyncio.create_task(hold())

    async def commit() -> None:
        release.set()
        await holding

    try:
        async with asyncio.timeout(WAIT):
            await held.wait()
        yield commit
    finally:
        await commit()


async def test_the_locks_are_taken_org_user_then_org_then_team(
    api: httpx.AsyncClient, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """At most six pooled connections at once: the three holders, the
    request's transaction, one query of its own outside it, and the poller.
    The test client's pool is Prisma's default, twice the cores plus one."""
    me, org_id, team_id = await _team_member(accounts, monkeypatch)
    keys = [
        f"tenancy:org-user:{org_id}:{me.user_id}",
        f"tenancy:org:{org_id}",
        f"tenancy:team:{team_id}",
    ]
    headers = me.headers(org_id=org_id, team_id=team_id)
    waited: list[str] = []

    async with (
        _held_exclusively(keys[0]) as commit_org_user,
        _held_exclusively(keys[1]) as commit_org,
        _held_exclusively(keys[2]) as commit_team,
    ):
        reading = asyncio.create_task(api.get(LIBRARY, headers=headers))
        try:
            for commit in (commit_org_user, commit_org, commit_team):
                waited.append(await _waiting_on(keys))
                # Once it has committed, the request holds that lock and
                # asks for the next.
                await commit()
        finally:
            for commit in (commit_org_user, commit_org, commit_team):
                await commit()
            async with asyncio.timeout(WAIT):
                response = await reading

    assert waited == keys
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("membership", ["team", "org"])
async def test_a_read_waits_for_a_removal_under_way_and_then_sees_it(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    membership: str,
):
    """The removal takes its locks and changes the membership, then waits to
    commit. The member's read, already past its request context, waits for
    the removal's locks, and once the removal commits it reads the membership
    as it is then: suspended, so the read is refused."""
    me, org_id, team_id = await _team_member(accounts, monkeypatch)
    headers = me.headers(org_id=org_id, team_id=team_id)
    removed, commit = asyncio.Event(), asyncio.Event()

    async def remove() -> None:
        async with prisma.tx(timeout=HOLD) as tx:
            # Its trigger takes the exclusive side of the scope's locks.
            if membership == "team":
                await tx.teammember.update(
                    where={"teamId_userId": {"teamId": team_id, "userId": me.user_id}},
                    data={"status": OrgMemberStatus.SUSPENDED},
                )
            else:
                await tx.orgmember.update(
                    where={"orgId_userId": {"orgId": org_id, "userId": me.user_id}},
                    data={"status": OrgMemberStatus.SUSPENDED},
                )
            removed.set()
            await commit.wait()

    removal = asyncio.create_task(remove())
    try:
        async with asyncio.timeout(WAIT):
            await removed.wait()
        reading = asyncio.create_task(api.get(LIBRARY, headers=headers))
        try:
            # Returns once the read is waiting for the removal's lock.
            await _waiting_on([f"tenancy:org-user:{org_id}:{me.user_id}"])
        finally:
            commit.set()
            await removal
            async with asyncio.timeout(WAIT):
                response = await reading
    finally:
        commit.set()
        await removal

    assert response.status_code == 403, response.text


@pytest.mark.parametrize("change", ["team archived", "org deleted"])
async def test_a_change_made_while_a_read_waits_is_what_it_reads(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
):
    """The membership read after the locks is the one that decides: a team
    archived, or an org deleted, while the read waits for them refuses it."""
    me, org_id, team_id = await _team_member(accounts, monkeypatch)
    headers = me.headers(org_id=org_id, team_id=team_id)
    org_user = f"tenancy:org-user:{org_id}:{me.user_id}"
    now = datetime.now(timezone.utc)

    async with _held_exclusively(org_user) as commit:
        reading = asyncio.create_task(api.get(LIBRARY, headers=headers))
        try:
            await _waiting_on([org_user])
            if change == "team archived":
                await prisma.team.update(
                    where={"id": team_id}, data={"archivedAt": now}
                )
            else:
                await prisma.organization.update(
                    where={"id": org_id}, data={"deletedAt": now}
                )
        finally:
            await commit()
            async with asyncio.timeout(WAIT):
                response = await reading

    assert response.status_code == 403, response.text


async def test_an_org_level_read_locks_and_reads_the_membership_with_no_team(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    round_trips: Callable[[], AbstractContextManager[RoundTrips]],
):
    """At the org's home the membership read binds no team: Postgres types
    the empty team parameter, the team joins find nothing, and the org
    membership decides."""
    me, org_id, _ = await _team_member(accounts, monkeypatch)

    with round_trips() as counted:
        response = await api.get(
            f"/api/orgs/{org_id}", headers={**me.signed_in(), "X-Org-Id": org_id}
        )

    assert response.status_code == 200, response.text
    made = str(counted)
    assert counted.lock_statements_on("tenancy") == 1, made
    membership_read = "queryRaw " + " ".join(tenancy._LIVE_MEMBERSHIP.split())[:40]
    membership_reads = [
        call for call in counted.calls if call.startswith(membership_read)
    ]
    assert len(membership_reads) == 1, made
