"""The roles only an organization's owner hands out, end to end against
Postgres: an admin removes plain members but not another admin or a billing
manager, revokes and resends plain invitations but not those that make someone
one, and such an invitation is accepted only by an account that has proved
its address, by its link as by its id.

Lives outside ``orgs/``, whose conftest stubs out the ``server`` fixture these
tests need for Postgres."""

from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import fastapi
import prisma.models
import pytest
import pytest_asyncio
from autogpt_libs.auth.models import RequestContext

from backend.api.features.member_removal_busy_db_test import (
    _person,
    _shared_organization,
    people,
)
from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs import invitation_routes, invitee_routes
from backend.data.user import forget_user_email_verification
from backend.util.exceptions import NotAuthorizedError

__all__ = ["people"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("server"),
]


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setattr(orgs_db, "assert_no_owned_schedules", AsyncMock())


def _as_admin(user_id: str, org_id: str) -> RequestContext:
    return RequestContext(
        user_id=user_id,
        org_id=org_id,
        team_id=None,
        is_org_owner=False,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


async def _invitation(org: str, invited_by: str, email: str, **roles: bool) -> str:
    invitation = await prisma.models.OrgInvitation.prisma().create(
        data={
            "orgId": org,
            "email": email,
            "invitedByUserId": invited_by,
            "expiresAt": datetime.now(timezone.utc) + timedelta(days=7),
            "teamIds": [],
            **roles,
        }
    )
    return invitation.id


async def _status(org: str, user_id: str) -> str:
    member = await prisma.models.OrgMember.prisma().find_unique_or_raise(
        where={"orgId_userId": {"orgId": org, "userId": user_id}}
    )
    return member.status


async def test_only_the_owner_removes_an_admin_or_a_billing_manager(
    people: list[str],
):
    org, _team, owner, member = await _shared_organization(people)
    admin, other_admin, billing = [await _person(people) for _ in range(3)]
    await orgs_db.add_org_member(org, admin, is_admin=True)
    await orgs_db.add_org_member(org, other_admin, is_admin=True)
    await orgs_db.add_org_member(org, billing, is_billing_manager=True)

    refused = []
    for target in (other_admin, billing):
        try:
            await orgs_db.start_org_member_removal(org, target, admin)
        except NotAuthorizedError:
            refused.append(target)
    await orgs_db.start_org_member_removal(org, member, admin)
    await orgs_db.start_org_member_removal(org, other_admin, owner)

    assert refused == [other_admin, billing]
    assert {
        "the plain member": await _status(org, member),
        "the admin the owner removes": await _status(org, other_admin),
        "the billing manager": await _status(org, billing),
    } == {
        "the plain member": "SUSPENDED",
        "the admin the owner removes": "SUSPENDED",
        "the billing manager": "ACTIVE",
    }


@pytest.mark.parametrize(
    "roles", [{"isAdmin": True}, {"isBillingManager": True}], ids=["admin", "billing"]
)
async def test_only_the_owner_revokes_or_resends_an_invitation_with_a_role(
    people: list[str], monkeypatch: pytest.MonkeyPatch, roles: dict[str, bool]
):
    org, _team, owner, _member = await _shared_organization(people)
    admin = await _person(people)
    await orgs_db.add_org_member(org, admin, is_admin=True)
    privileged = await _invitation(org, owner, "to-be-admin@example.com", **roles)
    plain = await _invitation(org, owner, "plain@example.com")
    monkeypatch.setattr(invitation_routes, "check_invitation_rate", AsyncMock())
    sent = AsyncMock()
    monkeypatch.setattr(invitation_routes, "_email_invitation", sent)
    as_admin = _as_admin(admin, org)

    with pytest.raises(NotAuthorizedError):
        await invitation_routes.revoke_invitation(org, privileged, as_admin)
    with pytest.raises(NotAuthorizedError):
        await invitation_routes.resend_invitation(org, privileged, as_admin)
    await invitation_routes.revoke_invitation(org, plain, as_admin)

    revoked = {
        row.id: row.revokedAt is not None
        for row in await prisma.models.OrgInvitation.prisma().find_many(
            where={"id": {"in": [privileged, plain]}}
        )
    }
    assert revoked == {privileged: False, plain: True}
    sent.assert_not_awaited()


@pytest_asyncio.fixture(loop_scope="session")
async def sign_ins() -> AsyncIterator[list[str]]:
    """The accounts a test gave a sign-in identity, removed after it."""
    made: list[str] = []
    yield made
    await prisma.models.AuthUser.prisma().delete_many(where={"id": {"in": made}})


async def _signs_in_with(
    sign_ins: list[str], user_id: str, email: str, *, proven: bool
) -> None:
    await prisma.models.AuthUser.prisma().upsert(
        where={"id": user_id},
        data={
            "create": {
                "id": user_id,
                "name": "Invitee",
                "email": email,
                "emailVerified": proven,
            },
            "update": {"email": email, "emailVerified": proven},
        },
    )
    sign_ins.append(user_id)
    forget_user_email_verification(user_id)


@pytest.mark.parametrize("by", ["link", "id"])
@pytest.mark.parametrize(
    "roles", [{"isAdmin": True}, {"isBillingManager": True}], ids=["admin", "billing"]
)
async def test_a_role_invitation_takes_the_proven_address_it_was_sent_to(
    people: list[str], sign_ins: list[str], roles: dict[str, bool], by: str
):
    """By its link as by its id: neither an address nobody proved, nor another
    address the account proved, will do."""
    org, _team, owner, _member = await _shared_organization(people)
    invitee = await _person(people)
    email = (
        await prisma.models.User.prisma().find_unique_or_raise(where={"id": invitee})
    ).email
    invitation = await _invitation(org, owner, email, **roles)
    token = (
        await prisma.models.OrgInvitation.prisma().find_unique_or_raise(
            where={"id": invitation}
        )
    ).token

    async def accept() -> int:
        try:
            if by == "link":
                await invitation_routes.accept_invitation(token, invitee)
            else:
                await invitee_routes.accept_invitation_by_id(invitation, invitee)
        except fastapi.HTTPException as refused:
            return refused.status_code
        return 200

    answers = {}
    await _signs_in_with(sign_ins, invitee, email, proven=False)
    answers["nobody proved it"] = await accept()
    # Google vouched for the address of its own account, not for this one.
    await prisma.models.AuthAccount.prisma().create(
        data={
            "id": f"linked-{invitee}",
            "accountId": f"google-{invitee}",
            "providerId": "google",
            "userId": invitee,
        }
    )
    answers["only Google is linked"] = await accept()
    await _signs_in_with(sign_ins, invitee, f"own-{email}", proven=True)
    answers["another was proved"] = await accept()
    listed = await invitation_routes.list_pending_for_user(invitee)
    await _signs_in_with(sign_ins, invitee, email.upper(), proven=True)
    answers["this one was proved"] = await accept()

    assert answers == {
        "nobody proved it": 403,
        "only Google is linked": 403,
        "another was proved": 403,
        "this one was proved": 200,
    }
    assert listed == []
    assert await _status(org, invitee) == "ACTIVE"
