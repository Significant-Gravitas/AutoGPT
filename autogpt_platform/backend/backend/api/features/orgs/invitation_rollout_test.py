"""Accepting an invitation joins a team organization, which needs
organizations on for the invitee. As on every collaboration route, the check
comes first, before the invitation is read.

An invitee's cached "no" may be older than the invitation, which can itself
turn organizations on, so the check asks the database again before refusing.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from backend.api.features.orgs import invitation_routes, rollout
from backend.util.exceptions import NotFoundError

pytestmark = [pytest.mark.asyncio, pytest.mark.real_org_access]
REFUSED = "Organization collaboration is not enabled for this account"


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
    join = mocker.patch.object(invitation_routes, "join_from_invitation", AsyncMock())
    return prisma, join, fresh


async def test_an_invitee_with_organizations_off_cannot_join(invitee):
    prisma, join, fresh = invitee

    with pytest.raises(HTTPException) as refused:
        await invitation_routes.accept_invitation("token", "invitee")

    assert (refused.value.status_code, refused.value.detail) == (403, REFUSED)
    fresh.assert_awaited_once_with("invitee")
    prisma.orginvitation.find_unique.assert_not_awaited()
    join.assert_not_awaited()


async def test_an_invitation_that_turns_organizations_on_lets_them_join(invitee):
    """A switched-on organization passes organizations on to the people it
    invites: the database says so even while the cache still says no."""
    prisma, join, fresh = invitee
    fresh.return_value = True
    invitation = MagicMock()
    prisma.orginvitation.find_unique.return_value = invitation

    joined = await invitation_routes.accept_invitation("token", "invitee")

    assert joined is join.return_value
    join.assert_awaited_once_with(invitation, "invitee")


async def test_a_bad_token_answers_404_once_organizations_are_on(invitee):
    prisma, join, fresh = invitee
    fresh.return_value = True
    prisma.orginvitation.find_unique.return_value = None

    with pytest.raises(NotFoundError):
        await invitation_routes.accept_invitation("bad-token", "invitee")
    join.assert_not_awaited()
