"""Team organizations switched on for the people in them, against the real
database.

A granted account's new team organization is on at once. The account switch
reaches the organizations the account owns at that moment, the organization
switch one organization whoever owns it, and every change reaches the
organization's members at once. A transfer changes nobody's access.
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma import Prisma
from prisma.models import (
    AuditLog,
    Organization,
    OrganizationAccess,
    OrgInvitation,
    OrgMember,
)

from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs.db import create_org, transfer_ownership
from backend.data import org_access, organization_access
from backend.data.db import query_raw_with_schema
from backend.data.org_migration import ensure_personal_org
from backend.data.user import get_or_create_user
from backend.util.exceptions import NotFoundError
from backend.util.test import SpinTestServer


async def _user(label: str) -> tuple[str, str]:
    suffix = uuid.uuid4().hex[:8]
    email = f"organization-access-{label}-{suffix}@example.com"
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": email, "name": label}
    )
    return user.id, email


async def _team_org(owner_id: str) -> str:
    suffix = uuid.uuid4().hex[:8]
    return (await create_org(f"Team {suffix}", f"team-{suffix}", owner_id)).id


async def _personal_org(owner_id: str) -> str:
    await ensure_personal_org(owner_id)
    org = await Organization.prisma().find_first(
        where={"bootstrapUserId": owner_id, "isPersonal": True, "deletedAt": None}
    )
    assert org is not None
    return org.id


async def _member(org_id: str, user_id: str) -> None:
    await OrgMember.prisma().create(
        data={"orgId": org_id, "userId": user_id, "status": "ACTIVE"}
    )


async def _access(user_id: str) -> bool:
    """A fresh answer, for accounts whose access changed through someone else."""
    org_access.has_org_access.cache_delete(user_id)
    return await org_access.has_org_access(user_id)


async def _org_audit(org_id: str) -> list[tuple[str, str, str | None]]:
    """The organization switch's audit rows, in the order they were written."""
    rows = await AuditLog.prisma().find_many(
        where={"entityType": organization_access.AUDIT_ENTITY, "entityId": org_id},
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    )
    return [(row.action, row.actorUserId, row.organizationId) for row in rows]


async def _waits_on_a_lock(task: asyncio.Task, timeout: float = 30) -> bool:
    """True once a transaction in this database waits on an advisory lock (the
    account lock) while *task* runs; False if *task* finishes without one."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if task.done():
            return False
        rows = await query_raw_with_schema(
            """
            SELECT count(*)::int AS waiting
            FROM pg_locks l
            JOIN pg_database d ON d.oid = l.database
            WHERE l.locktype = 'advisory' AND NOT l.granted
              AND d.datname = current_database()
            """
        )
        if rows[0]["waiting"]:
            return True
        await asyncio.sleep(0.05)
    raise AssertionError("it neither waited on the account lock nor finished")


async def _settle(release: asyncio.Event, *tasks: asyncio.Task | None) -> None:
    """Leave nothing running, whatever the test did: release the paused
    transaction first, so nothing waits behind its lock, then cancel what
    is still running and wait for every task."""
    release.set()
    started = [task for task in tasks if task is not None]
    for task in started:
        if not task.done():
            task.cancel()
    await asyncio.gather(*started, return_exceptions=True)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_granted_account_s_new_organization_is_on_at_once(
    server: SpinTestServer,
):
    owner_id, _ = await _user("owner")
    member_id, _ = await _user("member")
    admin_id, _ = await _user("admin")
    await org_access.grant_org_access(owner_id, admin_id, "Invoice 2002")

    org_id = await _team_org(owner_id)
    await _member(org_id, member_id)

    assert await _access(member_id)
    status = await organization_access.get_organization_access_status(org_id)
    assert status.access is not None
    assert (
        status.access.granted_by_user_id,
        status.access.via_user_id,
        status.access.note,
    ) == (admin_id, owner_id, "Invoice 2002")


@pytest.mark.asyncio(loop_scope="session")
async def test_turning_the_new_owner_off_turns_the_company_off(
    server: SpinTestServer,
):
    buyer_id, _ = await _user("buyer")
    new_owner_id, _ = await _user("new-owner")
    member_id, _ = await _user("member")
    admin_id, _ = await _user("admin")
    await org_access.grant_org_access(buyer_id, admin_id, None)
    org_id = await _team_org(buyer_id)
    for user_id in (new_owner_id, member_id):
        await _member(org_id, user_id)
    await transfer_ownership(org_id, buyer_id, new_owner_id)

    # The new owner never held a grant, but turning their account off reaches
    # the organization they own now...
    status = await org_access.revoke_org_access(new_owner_id, admin_id)

    assert status.grant is None
    assert [(o.org_id, o.enabled) for o in status.owned_organizations] == [
        (org_id, False)
    ]
    assert not await _access(new_owner_id)
    assert not await _access(member_id)
    assert await _org_audit(org_id) == [
        ("organization_access.revoke", admin_id, org_id)
    ]
    # ...and the buyer keeps what sales gave them.
    assert await _access(buyer_id)


_PASSES_NOTHING_ON = {
    # Without its creator, so the owner's own personal organization stays theirs.
    "personal": {"isPersonal": True, "bootstrapUserId": None},
    "archived": {"archivedAt": datetime.now(timezone.utc)},
    "deleted": {"deletedAt": datetime.now(timezone.utc)},
}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("state", list(_PASSES_NOTHING_ON))
async def test_a_switched_on_organization_passes_nothing_on_once_it_is(
    server: SpinTestServer, state: str
):
    owner_id, _ = await _user("owner")
    member_id, _ = await _user("member")
    invitee_id, invitee_email = await _user("invitee")
    org_id = await _team_org(owner_id)
    await _member(org_id, member_id)
    await OrgInvitation.prisma().create(
        data={
            "orgId": org_id,
            "email": invitee_email,
            "invitedByUserId": owner_id,
            "teamIds": [],
            "expiresAt": datetime.now(timezone.utc) + timedelta(days=7),
        }
    )
    await OrganizationAccess.prisma().create(
        data={"organizationId": org_id, "grantedByUserId": owner_id}
    )
    assert await _access(member_id) and await _access(invitee_id)

    await Organization.prisma().update(
        where={"id": org_id}, data=_PASSES_NOTHING_ON[state]
    )

    assert not await _access(member_id)
    assert not await _access(invitee_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_the_organization_switch_records_each_change_once(
    server: SpinTestServer,
):
    owner_id, _ = await _user("owner")
    admin_id, _ = await _user("admin")
    org_id = await _team_org(owner_id)

    for _ in range(2):
        status = await organization_access.set_organization_access(
            org_id, admin_id, True, " Invoice 3003 "
        )
    assert status.access is not None
    assert (
        status.access.granted_by_user_id,
        status.access.via_user_id,
        status.access.note,
    ) == (admin_id, None, "Invoice 3003")
    assert await _org_audit(org_id) == [("organization_access.grant", admin_id, org_id)]

    for _ in range(2):
        status = await organization_access.set_organization_access(
            org_id, admin_id, False, None
        )
    assert not status.enabled
    assert await _org_audit(org_id) == [
        ("organization_access.grant", admin_id, org_id),
        ("organization_access.revoke", admin_id, org_id),
    ]


async def _switch_the_owner(
    org_id: str, owner_id: str, admin_id: str, on: bool
) -> None:
    if on:
        await org_access.grant_org_access(owner_id, admin_id, None)
    else:
        await org_access.revoke_org_access(owner_id, admin_id)


async def _switch_the_org(org_id: str, owner_id: str, admin_id: str, on: bool) -> None:
    await organization_access.set_organization_access(org_id, admin_id, on, None)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "switch", [_switch_the_owner, _switch_the_org], ids=["account", "organization"]
)
@pytest.mark.parametrize("on", [True, False], ids=["on", "off"])
async def test_a_switch_reaches_the_organization_s_members_at_once(
    server: SpinTestServer,
    switch: Callable[[str, str, str, bool], Awaitable[None]],
    on: bool,
):
    owner_id, _ = await _user("owner")
    member_id, _ = await _user("member")
    admin_id, _ = await _user("admin")
    org_id = await _team_org(owner_id)
    await _member(org_id, member_id)
    await switch(org_id, owner_id, admin_id, not on)
    # The member's answer is cached for every process...
    assert await _access(member_id) is not on

    await switch(org_id, owner_id, admin_id, on)

    # ...and the switch drops it, so their next request sees the change.
    assert await org_access.has_org_access(member_id) is on


@pytest.mark.asyncio(loop_scope="session")
async def test_a_transfer_leaves_every_cached_answer_right(server: SpinTestServer):
    buyer_id, _ = await _user("buyer")
    new_owner_id, _ = await _user("new-owner")
    admin_id, _ = await _user("admin")
    await org_access.grant_org_access(buyer_id, admin_id, None)
    org_id = await _team_org(buyer_id)
    await _member(org_id, new_owner_id)
    assert await _access(new_owner_id)

    await transfer_ownership(org_id, buyer_id, new_owner_id)

    # Nothing was forgotten, and nothing had to be: the cached yes is still
    # what the database answers.
    assert await org_access.has_org_access(new_owner_id)
    assert await org_access.query_org_access(new_owner_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_granting_again_switches_the_owned_organizations_back_on(
    server: SpinTestServer,
):
    owner_id, _ = await _user("owner")
    member_id, _ = await _user("member")
    admin_id, _ = await _user("admin")
    org_id = await _team_org(owner_id)
    await _member(org_id, member_id)
    await org_access.grant_org_access(owner_id, admin_id, "First")
    await organization_access.set_organization_access(org_id, admin_id, False, None)
    assert not await _access(member_id)

    status = await org_access.grant_org_access(owner_id, admin_id, "Renewed")

    assert await _access(member_id)
    assert status.grant is not None and status.grant.note == "First"
    assert [(o.org_id, o.enabled) for o in status.owned_organizations] == [
        (org_id, True)
    ]
    # The organization records the grant as it was kept, note included...
    org_status = await organization_access.get_organization_access_status(org_id)
    assert org_status.access is not None and org_status.access.note == "First"
    # ...and the admin's every switch of it is on record.
    assert await _org_audit(org_id) == [
        ("organization_access.grant", admin_id, org_id),
        ("organization_access.revoke", admin_id, org_id),
        ("organization_access.grant", admin_id, org_id),
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_an_account_s_status_lists_the_organizations_its_switch_reaches(
    server: SpinTestServer,
):
    owner_id, _ = await _user("owner")
    other_owner_id, _ = await _user("other-owner")
    admin_id, _ = await _user("admin")
    await org_access.grant_org_access(owner_id, admin_id, None)
    on_id = await _team_org(owner_id)
    off_id = await _team_org(owner_id)
    deleted_id = await _team_org(owner_id)
    elsewhere_id = await _team_org(other_owner_id)
    await _member(elsewhere_id, owner_id)
    await organization_access.set_organization_access(off_id, admin_id, False, None)
    await Organization.prisma().update(
        where={"id": deleted_id}, data={"deletedAt": datetime.now(timezone.utc)}
    )

    status = await org_access.get_org_access_status(owner_id)

    assert sorted((o.org_id, o.enabled) for o in status.owned_organizations) == (
        sorted([(on_id, True), (off_id, False)])
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_the_organization_switch_refuses_personal_and_unknown_organizations(
    server: SpinTestServer,
):
    owner_id, _ = await _user("owner")
    admin_id, _ = await _user("admin")
    personal_id = await _personal_org(owner_id)

    with pytest.raises(ValueError, match="personal organization"):
        await organization_access.set_organization_access(
            personal_id, admin_id, True, None
        )
    with pytest.raises(NotFoundError):
        await organization_access.set_organization_access(
            str(uuid.uuid4()), admin_id, True, None
        )
    status = await organization_access.get_organization_access_status(personal_id)
    assert not status.enabled


@pytest.mark.asyncio(loop_scope="session")
async def test_a_revoke_while_the_owner_creates_an_organization_reaches_it(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    owner_id, _ = await _user("owner")
    admin_id, _ = await _user("admin")
    await org_access.grant_org_access(owner_id, admin_id, None)
    marked = asyncio.Event()
    finish = asyncio.Event()

    async def mark_then_wait(tx: Prisma, org_id: str, user_id: str) -> bool:
        switched = await organization_access.enable_for_owner_grant(tx, org_id, user_id)
        marked.set()
        async with asyncio.timeout(30):
            await finish.wait()
        return switched

    monkeypatch.setattr(orgs_db, "enable_for_owner_grant", mark_then_wait)
    create = asyncio.create_task(_team_org(owner_id))
    revoke: asyncio.Task | None = None
    try:
        async with asyncio.timeout(30):
            await marked.wait()
        # The new organization is marked on but not committed when the revoke
        # starts. The revoke waits on the create's account lock; without that
        # lock it would finish first and miss the organization, which then
        # stays on.
        revoke = asyncio.create_task(org_access.revoke_org_access(owner_id, admin_id))
        assert await _waits_on_a_lock(revoke)
        finish.set()
        async with asyncio.timeout(30):
            org_id = await create
            await revoke
    finally:
        await _settle(finish, create, revoke)

    status = await organization_access.get_organization_access_status(org_id)
    assert not status.enabled


@pytest.mark.asyncio(loop_scope="session")
async def test_turning_the_new_owner_off_during_the_transfer_reaches_the_organization(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    buyer_id, _ = await _user("buyer")
    new_owner_id, _ = await _user("new-owner")
    admin_id, _ = await _user("admin")
    await org_access.grant_org_access(buyer_id, admin_id, None)
    org_id = await _team_org(buyer_id)
    await _member(org_id, new_owner_id)
    locked = asyncio.Event()
    finish = asyncio.Event()
    lock = orgs_db.lock_account_orgs

    async def lock_then_wait(tx: Prisma, *user_ids: str) -> None:
        await lock(tx, *user_ids)
        locked.set()
        async with asyncio.timeout(30):
            await finish.wait()

    monkeypatch.setattr(orgs_db, "lock_account_orgs", lock_then_wait)
    transfer = asyncio.create_task(transfer_ownership(org_id, buyer_id, new_owner_id))
    revoke: asyncio.Task | None = None
    try:
        async with asyncio.timeout(10):
            await locked.wait()
        # The transfer holds its account locks and hasn't written yet when the
        # admin turns the new owner's account off. The revoke waits for it;
        # without the new owner's lock it would find no organization the new
        # owner owns, and leave the company on.
        revoke = asyncio.create_task(
            org_access.revoke_org_access(new_owner_id, admin_id)
        )
        assert await _waits_on_a_lock(revoke)
        finish.set()
        async with asyncio.timeout(30):
            await transfer
            await revoke
    finally:
        await _settle(finish, transfer, revoke)

    status = await organization_access.get_organization_access_status(org_id)
    assert not status.enabled


@pytest.mark.asyncio(loop_scope="session")
async def test_the_old_owner_stays_in_the_organization_as_an_admin(
    server: SpinTestServer,
):
    owner_id, _ = await _user("owner")
    new_owner_id, _ = await _user("new-owner")
    org_id = await _team_org(owner_id)
    await _member(org_id, new_owner_id)
    # Even an owner whose admin flag was cleared stays an admin after handing over.
    await OrgMember.prisma().update_many(
        where={"orgId": org_id, "userId": owner_id}, data={"isAdmin": False}
    )

    await transfer_ownership(org_id, owner_id, new_owner_id)

    old = await OrgMember.prisma().find_unique(
        where={"orgId_userId": {"orgId": org_id, "userId": owner_id}}
    )
    assert old is not None
    assert (old.isOwner, old.isAdmin, old.status) == (False, True, "ACTIVE")


@pytest.mark.asyncio(loop_scope="session")
async def test_a_switch_stands_when_its_members_can_t_be_read(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    owner_id, _ = await _user("owner")
    admin_id, _ = await _user("admin")
    org_id = await _team_org(owner_id)
    unreadable = MagicMock()
    unreadable.prisma.return_value.find_many = AsyncMock(
        side_effect=RuntimeError("database went away")
    )
    monkeypatch.setattr(organization_access, "OrgMember", unreadable)

    status = await organization_access.set_organization_access(
        org_id, admin_id, True, None
    )

    # The switch was saved and says so; the members' answers catch up later.
    assert status.enabled
    assert not await organization_access.forget_members_best_effort([org_id])
