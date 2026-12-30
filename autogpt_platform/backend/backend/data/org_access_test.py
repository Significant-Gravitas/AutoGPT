"""Who may use organizations, against the real database.

An admin's grant turns them on for one account. Its team organizations pass
them on to their active members and to the people they have invited; an
archived organization, a suspended member and a spent invitation pass nothing.
"""

import logging
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from prisma.models import AuditLog, Organization, OrgInvitation, OrgMember, User

from backend.api.features.orgs.db import create_org, transfer_ownership
from backend.data import org_access, organization_access
from backend.data.user import get_or_create_user
from backend.util.exceptions import NotFoundError
from backend.util.test import SpinTestServer


async def _user(label: str) -> tuple[str, str]:
    suffix = uuid.uuid4().hex[:8]
    email = f"org-access-{label}-{suffix}@example.com"
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": email, "name": label}
    )
    return user.id, email


async def _team_org(owner_id: str) -> str:
    suffix = uuid.uuid4().hex[:8]
    return (await create_org(f"Team {suffix}", f"team-{suffix}", owner_id)).id


async def _access(user_id: str) -> bool:
    """A fresh answer, for accounts whose access changed through someone else."""
    org_access.has_org_access.cache_delete(user_id)
    return await org_access.has_org_access(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_grant_turns_organizations_on_and_a_revoke_off(
    server: SpinTestServer,
):
    user_id, _ = await _user("owner")
    admin_id, _ = await _user("admin")
    assert not await _access(user_id)

    # The cached "no" is dropped by the grant, and the cached "yes" by the
    # revoke, so the account's own answer changes at once on every process.
    status = await org_access.grant_org_access(user_id, admin_id, " Team trial ")
    assert status.has_access
    assert status.grant is not None and status.grant.note == "Team trial"
    assert await org_access.has_org_access(user_id)

    status = await org_access.revoke_org_access(user_id, admin_id)
    assert not status.has_access
    assert not await org_access.has_org_access(user_id)

    audit = await AuditLog.prisma().find_many(
        where={"entityType": org_access.AUDIT_ENTITY, "entityId": user_id},
        order={"createdAt": "asc"},
    )
    assert [(row.action, row.actorUserId) for row in audit] == [
        ("org_access.grant", admin_id),
        ("org_access.revoke", admin_id),
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_granting_again_keeps_the_first_grant(server: SpinTestServer):
    user_id, _ = await _user("owner")
    first_admin, _ = await _user("admin-a")
    second_admin, _ = await _user("admin-b")

    await org_access.grant_org_access(user_id, first_admin, "First")
    status = await org_access.grant_org_access(user_id, second_admin, "Second")

    assert status.grant is not None
    assert (status.grant.note, status.grant.granted_by_user_id) == (
        "First",
        first_admin,
    )
    assert (
        await AuditLog.prisma().count(
            where={"entityType": org_access.AUDIT_ENTITY, "entityId": user_id}
        )
        == 1
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_team_organization_passes_access_to_its_active_members(
    server: SpinTestServer,
):
    owner_id, _ = await _user("owner")
    member_id, _ = await _user("member")
    admin_id, _ = await _user("admin")
    org_id = await _team_org(owner_id)
    member = await OrgMember.prisma().create(
        data={"orgId": org_id, "userId": member_id, "status": "ACTIVE"}
    )
    assert not await _access(member_id)

    await org_access.grant_org_access(owner_id, admin_id, None)
    assert await _access(member_id)
    status = await org_access.get_org_access_status(member_id)
    assert status.grant is None
    assert [(i.org_id, i.via) for i in status.inherited_from] == [
        (org_id, "membership")
    ]

    await OrgMember.prisma().update(
        where={"id": member.id}, data={"status": "SUSPENDED"}
    )
    assert not await _access(member_id)

    await OrgMember.prisma().update(where={"id": member.id}, data={"status": "ACTIVE"})
    await Organization.prisma().update(
        where={"id": org_id}, data={"archivedAt": datetime.now(timezone.utc)}
    )
    assert not await _access(member_id)

    await Organization.prisma().update(where={"id": org_id}, data={"archivedAt": None})
    await org_access.revoke_org_access(owner_id, admin_id)
    assert not await _access(member_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_pending_invitation_passes_access_and_a_spent_one_does_not(
    server: SpinTestServer,
):
    owner_id, _ = await _user("owner")
    invitee_id, invitee_email = await _user("invitee")
    admin_id, _ = await _user("admin")
    org_id = await _team_org(owner_id)
    await org_access.grant_org_access(owner_id, admin_id, None)
    now = datetime.now(timezone.utc)
    pending = {
        "expiresAt": now + timedelta(days=7),
        "revokedAt": None,
        "acceptedAt": None,
    }
    invitation = await OrgInvitation.prisma().create(
        data={
            "orgId": org_id,
            # Addresses are matched without regard to case.
            "email": invitee_email.upper(),
            "invitedByUserId": owner_id,
            "teamIds": [],
            **pending,
        }
    )
    assert await _access(invitee_id)
    status = await org_access.get_org_access_status(invitee_id)
    assert [(i.org_id, i.via) for i in status.inherited_from] == [
        (org_id, "invitation")
    ]

    for spent in (
        {"expiresAt": now - timedelta(minutes=1)},
        {"revokedAt": now},
        {"acceptedAt": now},
    ):
        await OrgInvitation.prisma().update(
            where={"id": invitation.id}, data={**pending, **spent}
        )
        assert not await _access(invitee_id), spent


@pytest.mark.asyncio(loop_scope="session")
async def test_asking_again_replaces_a_cached_no_an_invitation_made_stale(
    server: SpinTestServer,
):
    owner_id, _ = await _user("owner")
    invitee_id, invitee_email = await _user("invitee")
    org_id = await _team_org(owner_id)
    await org_access.grant_org_access(owner_id, owner_id, None)
    assert not await _access(invitee_id)
    await OrgInvitation.prisma().create(
        data={
            "orgId": org_id,
            "email": invitee_email,
            "invitedByUserId": owner_id,
            "teamIds": [],
            "expiresAt": datetime.now(timezone.utc) + timedelta(days=7),
        }
    )
    # Written without dropping the invitee's answer, the invitation leaves
    # the cached "no" standing...
    assert not await org_access.has_org_access(invitee_id)

    # ...until it is asked again, and the "yes" then replaces it for the
    # requests that follow.
    assert await org_access.has_org_access_now(invitee_id)
    assert await org_access.has_org_access(invitee_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_asking_again_keeps_a_true_no(server: SpinTestServer):
    user_id, _ = await _user("nobody")

    assert not await org_access.has_org_access_now(user_id)
    assert not await org_access.has_org_access(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_owner_without_a_grant_passes_nothing_on(server: SpinTestServer):
    owner_id, _ = await _user("owner")
    member_id, _ = await _user("member")
    org_id = await _team_org(owner_id)
    await OrgMember.prisma().create(
        data={"orgId": org_id, "userId": member_id, "status": "ACTIVE"}
    )

    assert not await _access(owner_id)
    assert not await _access(member_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_transfer_keeps_the_organization_on_for_everyone_in_it(
    server: SpinTestServer,
):
    buyer_id, _ = await _user("buyer")
    new_owner_id, _ = await _user("new-owner")
    member_id, _ = await _user("member")
    invitee_id, invitee_email = await _user("invitee")
    admin_id, _ = await _user("admin")
    await org_access.grant_org_access(buyer_id, admin_id, "Invoice 1001")
    org_id = await _team_org(buyer_id)
    for user_id in (new_owner_id, member_id):
        await OrgMember.prisma().create(
            data={"orgId": org_id, "userId": user_id, "status": "ACTIVE"}
        )
    await OrgInvitation.prisma().create(
        data={
            "orgId": org_id,
            "email": invitee_email,
            "invitedByUserId": buyer_id,
            "teamIds": [],
            "expiresAt": datetime.now(timezone.utc) + timedelta(days=7),
        }
    )

    await transfer_ownership(org_id, buyer_id, new_owner_id)

    # Everyone the organization gave access to still has it...
    for user_id in (buyer_id, new_owner_id, member_id, invitee_id):
        assert await _access(user_id), user_id
    # ...and the right to create organizations stayed where sales put it.
    assert await org_access.query_own_org_access(buyer_id)
    assert not await org_access.query_own_org_access(new_owner_id)

    # The ex-buyer's switch no longer reaches the company...
    await org_access.revoke_org_access(buyer_id, admin_id)
    assert await _access(new_owner_id) and await _access(member_id)
    # ...the organization's own switch does.
    await organization_access.set_organization_access(org_id, admin_id, False, None)
    for user_id in (new_owner_id, member_id, invitee_id):
        assert not await _access(user_id), user_id


@pytest.mark.asyncio(loop_scope="session")
async def test_finding_an_account_by_email_matches_the_address_literally(
    server: SpinTestServer,
):
    """An ``_`` in the address asked for matches only an ``_``: support looking
    up ``team_owner@…`` must not reach ``teamXowner@…``."""
    suffix = uuid.uuid4().hex[:8]
    near = await User.prisma().create(
        data={"id": str(uuid.uuid4()), "email": f"teamXowner-{suffix}@example.com"}
    )

    assert (
        await org_access.find_user_id_by_email(f"team_owner-{suffix}@example.com")
        is None
    )
    assert (
        await org_access.find_user_id_by_email(f"TEAMXOWNER-{suffix}@example.com")
        == near.id
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_finding_an_account_by_an_email_two_accounts_use_is_refused(
    server: SpinTestServer,
):
    """Two accounts whose addresses differ only in case: only an id can tell
    which one support means."""
    suffix = uuid.uuid4().hex[:8]
    for email in (f"Twins-{suffix}@example.com", f"twins-{suffix}@example.com"):
        await User.prisma().create(data={"id": str(uuid.uuid4()), "email": email})

    with pytest.raises(ValueError, match="More than one account"):
        await org_access.find_user_id_by_email(f"twins-{suffix}@example.com")


@pytest.mark.asyncio(loop_scope="session")
async def test_the_grant_list_matches_its_search_literally(server: SpinTestServer):
    """An ``_`` in the search matches only an ``_``, as finding by email does."""
    suffix = uuid.uuid4().hex[:8]
    admin_id, _ = await _user("admin")
    wanted, near = [
        await User.prisma().create(
            data={
                "id": str(uuid.uuid4()),
                "email": f"grant{gap}list-{suffix}@example.com",
            }
        )
        for gap in ("_", "X")
    ]
    for user in (wanted, near):
        await org_access.grant_org_access(user.id, admin_id, None)

    page = await org_access.list_org_access_grants(f"GRANT_LIST-{suffix}", 1, 50)

    assert [grant.user_id for grant in page.grants] == [wanted.id]
    assert page.total == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_revoking_an_unknown_account_changes_and_logs_nothing(
    server: SpinTestServer, caplog: pytest.LogCaptureFixture
):
    admin_id, _ = await _user("admin")

    with caplog.at_level(logging.INFO, logger=org_access.logger.name):
        with pytest.raises(NotFoundError):
            await org_access.revoke_org_access(str(uuid.uuid4()), admin_id)

    assert "disabled organizations" not in caplog.text
