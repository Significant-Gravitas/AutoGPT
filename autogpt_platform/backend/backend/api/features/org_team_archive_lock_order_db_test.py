"""Archiving a team takes its locks in the order every live-tenancy barrier
takes them: each person's org-user lock, then the org's, then the team's
(`team_db.delete_team`).

Deleting a member's row takes that member's org-user lock, the org's and the
team's (the ``TeamMember`` trigger). Taken after the archive already holds the
org's, a member's lock waits on any barrier of theirs holding it shared, which
in turn waits on the org's: Postgres ends one of the two as a deadlock. So the
members' locks come first. The forced orders here read each wait from
``pg_locks``, not from timing. Outside `orgs/`, whose conftest stubs these
locks for its mocked tests.
"""

import asyncio
from collections.abc import AsyncIterator
from datetime import timedelta

import pytest
import pytest_asyncio
from prisma.enums import OrgMemberStatus

from backend.api.features.orgs import team_db
from backend.api.request_path.conftest import (
    Account,
    Accounts,
    held_exclusively,
    waiting_on,
)
from backend.data.db import prisma
from backend.util.exceptions import ConflictError

pytestmark = pytest.mark.asyncio(loop_scope="session")

# Bounds far above anything here takes, so a wrong order fails rather than
# hangs; nothing is asserted against them.
WAIT = 30
HOLD = timedelta(seconds=120)


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = Accounts()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


async def _team_with_a_member(accounts: Accounts) -> tuple[Account, str, str, Account]:
    """An org's owner, the org, a second team in it, and that team's one
    member."""
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, default_team = await accounts.team_org(owner)
    await accounts.join(member, org_id, default_team)
    team_id = await accounts.team(org_id, member)
    return owner, org_id, team_id, member


async def _archive(team_id: str, org_id: str, owner: Account | None) -> None:
    await team_db.delete_team(
        team_id,
        org_id=org_id,
        actor_user_id=owner.user_id if owner else None,
    )


@pytest.mark.parametrize("by", ["the org's owner", "the system"])
async def test_an_archive_waits_for_a_members_barrier_instead_of_deadlocking(
    accounts: Accounts, by: str
):
    """The member's barrier holds their org-user lock shared, as its first
    lock. The archive asks for that lock before the org's, so it waits there
    holding neither the org's nor the team's, and the barrier takes those,
    ends, and lets the archive through."""
    owner, org_id, team_id, member = await _team_with_a_member(accounts)
    org_user = f"tenancy:org-user:{org_id}:{member.user_id}"
    held, go_on = asyncio.Event(), asyncio.Event()

    async def members_barrier() -> None:
        async with prisma.tx(timeout=HOLD) as tx:
            # A bound on its own waits, so a deadlock or a wrong order fails
            # the test rather than hanging it.
            await tx.query_raw("SELECT set_config('lock_timeout', '10s', true)")
            await tx.execute_raw(
                "SELECT pg_advisory_xact_lock_shared(hashtextextended($1, 0))",
                org_user,
            )
            held.set()
            await go_on.wait()
            await tx.execute_raw(
                "SELECT pg_advisory_xact_lock_shared(hashtextextended($1, 0)), "
                "pg_advisory_xact_lock_shared(hashtextextended($2, 0))",
                f"tenancy:org:{org_id}",
                f"tenancy:team:{team_id}",
            )

    barrier = asyncio.create_task(members_barrier())
    archive: asyncio.Task | None = None
    try:
        async with asyncio.timeout(WAIT):
            await held.wait()
        archive = asyncio.create_task(
            _archive(team_id, org_id, owner if by == "the org's owner" else None)
        )
        assert await waiting_on([org_user]) == org_user
    finally:
        # The barrier goes on before anything waits on the archive.
        go_on.set()
        async with asyncio.timeout(WAIT):
            barrier_outcome = (await asyncio.gather(barrier, return_exceptions=True))[0]
            archive_outcome = (
                (await asyncio.gather(archive, return_exceptions=True))[0]
                if archive
                else None
            )

    assert barrier_outcome is None, barrier_outcome
    assert archive_outcome is None, archive_outcome
    team = await prisma.team.find_unique_or_raise(where={"id": team_id})
    assert team.archivedAt is not None
    assert await prisma.teammember.count(where={"teamId": team_id}) == 0


async def test_an_archive_asks_for_everyones_locks_in_order_in_one_statement(
    accounts: Accounts,
):
    """Everyone's org-user lock, sorted, in one statement: held up at one of
    them, the archive holds each one before it and none after it, nor the
    org's, and the statement it waits in asks for them all."""
    owner, org_id, team_id, member = await _team_with_a_member(accounts)
    for _ in range(2):
        await accounts.join(await accounts.personal(), org_id, team_id)
    people = {owner.user_id} | {
        row.userId
        for row in await prisma.teammember.find_many(where={"teamId": team_id})
    }
    keys = sorted(f"tenancy:org-user:{org_id}:{user_id}" for user_id in people)
    assert len(keys) == 4
    held_up_at = keys[1]

    async with held_exclusively(held_up_at) as commit:
        archive = asyncio.create_task(_archive(team_id, org_id, owner))
        try:
            waited_at = await waiting_on(keys)
            granted = await _granted([*keys, f"tenancy:org:{org_id}"])
            waited_in = await _statement_waiting_on(held_up_at)
        finally:
            # The archive ends before the test does, whatever it found.
            await commit()
            async with asyncio.timeout(WAIT):
                outcome = (await asyncio.gather(archive, return_exceptions=True))[0]

    assert waited_at == held_up_at
    assert granted == set(keys[:2])
    assert "unnest" in waited_in
    assert outcome is None, outcome


async def _granted(keys: list[str]) -> set[str]:
    """Those of *keys* whose advisory lock some session holds, from
    `pg_locks`."""
    values = ", ".join(f"(${n}::text)" for n in range(1, len(keys) + 1))
    rows = await prisma.query_raw(
        f"""
        SELECT DISTINCT k.key
        FROM (VALUES {values}) AS k(key)
        JOIN pg_locks l
          ON l.locktype = 'advisory'
         AND l.granted
         AND l.objsubid = 1
         AND l.classid::bigint = (hashtextextended(k.key, 0) >> 32) & 4294967295
         AND l.objid::bigint = hashtextextended(k.key, 0) & 4294967295
        """,
        *keys,
    )
    return {row["key"] for row in rows}


async def _statement_waiting_on(key: str) -> str:
    """The statement a session is running while it waits for *key*'s lock."""
    rows = await prisma.query_raw(
        """
        SELECT a.query
        FROM pg_locks l
        JOIN pg_stat_activity a ON a.pid = l.pid
        WHERE l.locktype = 'advisory'
          AND NOT l.granted
          AND l.objsubid = 1
          AND l.classid::bigint = (hashtextextended($1, 0) >> 32) & 4294967295
          AND l.objid::bigint = hashtextextended($1, 0) & 4294967295
        """,
        key,
    )
    [row] = rows
    return row["query"]


async def test_someone_joining_while_the_archive_waits_makes_it_a_conflict(
    accounts: Accounts,
):
    """The members are read before their locks. Someone who joins between
    that read and the org's lock would have their org-user lock taken after
    the org's, by the trigger, so the archive stops: nothing is archived, and
    asking again reads them."""
    owner, org_id, team_id, member = await _team_with_a_member(accounts)
    joiner = await accounts.personal()
    await prisma.orgmember.create(
        data={"orgId": org_id, "userId": joiner.user_id, "status": "ACTIVE"}
    )
    org_user = f"tenancy:org-user:{org_id}:{member.user_id}"

    async with held_exclusively(org_user) as commit:
        archive = asyncio.create_task(_archive(team_id, org_id, owner))
        try:
            assert await waiting_on([org_user]) == org_user
            await prisma.teammember.create(
                data={
                    "teamId": team_id,
                    "userId": joiner.user_id,
                    "status": OrgMemberStatus.ACTIVE,
                }
            )
        finally:
            # The archive ends before the test does, whatever it found.
            await commit()
            async with asyncio.timeout(WAIT):
                outcome = (await asyncio.gather(archive, return_exceptions=True))[0]

    assert isinstance(outcome, ConflictError), outcome
    team = await prisma.team.find_unique_or_raise(where={"id": team_id})
    assert team.archivedAt is None
    assert await prisma.teammember.count(where={"teamId": team_id}) == 2
