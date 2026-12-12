"""Team organizations switched on for the people in them, against the real
database.

A granted account's new or converted team organization is on at once. The
account switch reaches the organizations the account owns at that moment, the
organization switch one organization whoever owns it, and every change reaches
the organization's members at once. A transfer changes nobody's access.
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone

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
from backend.api.features.orgs.db import (
    convert_personal_org,
    create_org,
    transfer_ownership,
)
from backend.data import org_access, organization_access
from backend.data.org_migration import ensure_personal_org
from backend.data.user import get_or_create_user
from backend.util.exceptions import NotFoundError
from backend.util.test import SpinTestServer

# These read the real grants (see `no_org_access_grants` in the conftest).
pytestmark = pytest.mark.real_org_access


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


async def _converted_org(owner_id: str) -> str:
    org_id = await _personal_org(owner_id)
    await convert_personal_org(org_id, owner_id)
    return org_id


async def _member(org_id: str, user_id: str) -> None:
    await OrgMember.prisma().create(
        data={"orgId": org_id, "userId": user_id, "status": "ACTIVE"}
    )


async def _access(user_id: str) -> bool:
    """A fresh answer, for accounts whose access changed through someone else."""
    org_access.has_org_access.cache_delete(user_id)
    return await org_access.has_org_access(user_id)


async def _org_audit(org_id: str) -> list[tuple[str, str, str | None]]:
    rows = await AuditLog.prisma().find_many(
        where={"entityType": organization_access.AUDIT_ENTITY, "entityId": org_id}
    )
    return sorted((row.action, row.actorUserId, row.organizationId) for row in rows)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "make_org", [_team_org, _converted_org], ids=["created", "converted"]
)
async def test_a_granted_account_s_new_organization_is_on_at_once(
    server: SpinTestServer, make_org: Callable[[str], Awaitable[str]]
):
    owner_id, _ = await _user("owner")
    member_id, _ = await _user("member")
    admin_id, _ = await _user("admin")
    await org_access.grant_org_access(owner_id, admin_id, "Invoice 2002")

    org_id = await make_org(owner_id)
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
    await org_access.grant_org_access(owner_id, admin_id, "First")
    org_id = await _team_org(owner_id)
    await _member(org_id, member_id)
    await organization_access.set_organization_access(org_id, admin_id, False, None)
    assert not await _access(member_id)

    status = await org_access.grant_org_access(owner_id, admin_id, "Renewed")

    assert await _access(member_id)
    assert status.grant is not None and status.grant.note == "First"
    assert [(o.org_id, o.enabled) for o in status.owned_organizations] == [
        (org_id, True)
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
        await asyncio.wait_for(finish.wait(), timeout=30)
        return switched

    monkeypatch.setattr(orgs_db, "enable_for_owner_grant", mark_then_wait)
    create = asyncio.create_task(_team_org(owner_id))
    await asyncio.wait_for(marked.wait(), timeout=30)
    # The new organization is marked on but not committed. A revoke now must
    # wait for it, then find it and switch it off.
    revoke = asyncio.create_task(org_access.revoke_org_access(owner_id, admin_id))
    await asyncio.sleep(1)
    finish.set()
    org_id = await create
    await asyncio.wait_for(revoke, timeout=30)

    status = await organization_access.get_organization_access_status(org_id)
    assert not status.enabled
