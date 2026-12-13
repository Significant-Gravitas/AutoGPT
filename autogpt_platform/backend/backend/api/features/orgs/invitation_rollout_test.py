"""Accepting an invitation joins a team organization, which needs
organizations on for the invitee. The check comes just before the join: every
answer the route gave before it, a bad token's 404 included, is unchanged.

An invitee's cached "no" may be older than the invitation, which can itself
turn organizations on, so the check asks the database again before refusing.
Listing one's own pending invitations does the same, so an invitation shows
as soon as it turns organizations on.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from backend.api.features.orgs import invitation_routes, rollout
from backend.util.exceptions import NotFoundError

pytestmark = [pytest.mark.asyncio, pytest.mark.real_org_access]
REFUSED = "Organization collaboration is not enabled for this account"
EMAIL = "invitee@example.com"


def _invitation(**changes) -> MagicMock:
    invitation = MagicMock(
        id="invitation",
        orgId="team-org",
        email=EMAIL,
        isAdmin=False,
        isBillingManager=False,
        invitedByUserId="owner",
        teamIds=[],
        acceptedAt=None,
        revokedAt=None,
        expiresAt=datetime.now(timezone.utc) + timedelta(days=1),
        Org=MagicMock(deletedAt=None, isPersonal=False),
    )
    for name, value in changes.items():
        setattr(invitation, name, value)
    return invitation


@pytest.fixture
def invitee(mocker, monkeypatch):
    """Organizations off for the invitee, by any cached answer; the fresh read
    of the database answers what a test sets on the returned mock."""
    for name in (
        "FORCE_FLAG_SHOW_ORG_SETTINGS",
        "NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS",
        "FORCE_ALL_FLAGS",
        "NEXT_PUBLIC_FORCE_ALL_FLAGS",
    ):
        monkeypatch.delenv(name, raising=False)
    mocker.patch(
        "backend.util.feature_flag._evaluate_flag_value",
        side_effect=lambda key, user_id, default=None, **_: (default, False),
    )
    mocker.patch.object(rollout, "has_org_access", AsyncMock(return_value=False))
    fresh = mocker.patch.object(
        rollout, "has_org_access_now", AsyncMock(return_value=False)
    )
    prisma = mocker.patch.object(invitation_routes, "prisma", AsyncMock())
    prisma.user.find_unique.return_value = MagicMock(email=EMAIL)
    org_db = mocker.patch.object(invitation_routes, "org_db", AsyncMock())
    return prisma, org_db, fresh


async def test_a_bad_token_still_answers_404(invitee):
    prisma, org_db, fresh = invitee
    prisma.orginvitation.find_unique.return_value = None

    with pytest.raises(NotFoundError):
        await invitation_routes.accept_invitation("bad-token", "invitee")
    fresh.assert_not_awaited()
    org_db.add_org_member.assert_not_awaited()


@pytest.mark.parametrize(
    "changes, status",
    [
        ({"acceptedAt": datetime.now(timezone.utc)}, 400),
        ({"revokedAt": datetime.now(timezone.utc)}, 400),
        ({"expiresAt": datetime.now(timezone.utc) - timedelta(days=1)}, 400),
        ({"email": "someone-else@example.com"}, 403),
        ({"Org": MagicMock(deletedAt=None, isPersonal=True)}, 409),
    ],
    ids=["accepted", "revoked", "expired", "someone-elses", "personal-org"],
)
async def test_a_request_refused_before_the_join_is_refused_as_before(
    invitee, changes, status
):
    prisma, org_db, fresh = invitee
    prisma.orginvitation.find_unique.return_value = _invitation(**changes)

    with pytest.raises(HTTPException) as refused:
        await invitation_routes.accept_invitation("token", "invitee")
    assert refused.value.status_code == status
    assert refused.value.detail != REFUSED
    fresh.assert_not_awaited()


async def test_an_invitee_with_organizations_off_cannot_join(invitee):
    prisma, org_db, fresh = invitee
    prisma.orginvitation.find_unique.return_value = _invitation()

    with pytest.raises(HTTPException) as refused:
        await invitation_routes.accept_invitation("token", "invitee")

    assert (refused.value.status_code, refused.value.detail) == (403, REFUSED)
    fresh.assert_awaited_once_with("invitee")
    org_db.add_org_member.assert_not_awaited()
    prisma.orginvitation.update.assert_not_awaited()


async def test_an_invitation_that_turns_organizations_on_lets_them_join(invitee):
    """A switched-on organization passes organizations on to the people it
    invites: the database says so even while the cache still says no."""
    prisma, org_db, fresh = invitee
    prisma.orginvitation.find_unique.return_value = _invitation()
    fresh.return_value = True

    joined = await invitation_routes.accept_invitation("token", "invitee")

    assert joined == {"orgId": "team-org", "message": "Invitation accepted"}
    org_db.add_org_member.assert_awaited_once()


async def test_pending_invitations_stay_refused_while_organizations_are_off(
    invitee,
):
    prisma, _, fresh = invitee

    with pytest.raises(HTTPException) as refused:
        await invitation_routes.list_pending_for_user("invitee")

    assert (refused.value.status_code, refused.value.detail) == (403, REFUSED)
    fresh.assert_awaited_once_with("invitee")
    prisma.orginvitation.find_many.assert_not_awaited()


async def test_an_invitation_that_turns_organizations_on_is_listed_at_once(invitee):
    prisma, _, fresh = invitee
    fresh.return_value = True
    prisma.orginvitation.find_many.return_value = []

    assert await invitation_routes.list_pending_for_user("invitee") == []
    prisma.orginvitation.find_many.assert_awaited_once()
