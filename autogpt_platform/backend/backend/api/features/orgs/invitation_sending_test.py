"""Creating or resending an invitation emails its link, once each time, and
the response says whether the email went."""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from autogpt_libs.auth.models import RequestContext

from backend.api.features.orgs import invitation_routes
from backend.api.features.orgs.invitation_routes import INVITATION_TTL_DAYS
from backend.api.features.orgs.model import CreateInvitationRequest

ORG_ID = "org-aaa"
OWNER = "user-owner-1"
NOW = datetime.now(timezone.utc)


def _owner_ctx() -> RequestContext:
    return RequestContext(
        user_id=OWNER,
        org_id=ORG_ID,
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=True,
        is_team_admin=True,
        is_team_billing_manager=True,
        seat_status="ACTIVE",
    )


def _invitation(**overrides):
    invitation = MagicMock()
    invitation.id = "inv-1"
    invitation.token = "tok-old"
    invitation.email = "sam@example.com"
    invitation.orgId = ORG_ID
    invitation.targetUserId = None
    invitation.isAdmin = False
    invitation.isBillingManager = False
    invitation.acceptedAt = None
    invitation.revokedAt = None
    invitation.expiresAt = NOW + timedelta(days=3)
    invitation.createdAt = NOW
    invitation.invitedByUserId = OWNER
    invitation.teamIds = []
    for key, value in overrides.items():
        setattr(invitation, key, value)
    return invitation


@pytest.fixture
def db(mocker):
    prisma = MagicMock()
    prisma.user.find_first = AsyncMock(return_value=None)
    prisma.organization.find_unique = AsyncMock(
        return_value=MagicMock(isPersonal=False)
    )
    prisma.orgmember.find_unique = AsyncMock(return_value=None)
    prisma.orginvitation.find_first = AsyncMock(return_value=None)
    prisma.team.find_many = AsyncMock(return_value=[])

    @asynccontextmanager
    async def transaction():
        yield prisma

    mocker.patch.object(invitation_routes, "prisma", prisma)
    mocker.patch.object(invitation_routes, "transaction", transaction)
    return prisma


@pytest.fixture
def send(mocker):
    return mocker.patch.object(
        invitation_routes, "send_invitation_email", AsyncMock(return_value=True)
    )


async def _create(email: str = "sam@example.com"):
    return await invitation_routes.create_invitation(
        org_id=ORG_ID,
        request=CreateInvitationRequest(email=email),
        ctx=_owner_ctx(),
    )


async def _resend():
    return await invitation_routes.resend_invitation(
        org_id=ORG_ID, invitation_id="inv-1", ctx=_owner_ctx()
    )


@pytest.mark.asyncio
async def test_creating_an_invitation_emails_its_link_once(db, send):
    created = _invitation(token="tok-new")
    db.orginvitation.create = AsyncMock(return_value=created)

    response = await _create()

    send.assert_awaited_once_with(created, INVITATION_TTL_DAYS)
    assert (response.token, response.email_sent) == ("tok-new", True)


@pytest.mark.asyncio
async def test_an_invitation_whose_email_failed_is_kept_and_says_so(db, send):
    send.return_value = False
    db.orginvitation.create = AsyncMock(return_value=_invitation(token="tok-new"))

    response = await _create()

    db.orginvitation.create.assert_awaited_once()
    assert (response.token, response.email_sent) == ("tok-new", False)


@pytest.mark.asyncio
async def test_inviting_an_existing_account_refreshes_its_cached_access(db, send):
    account = MagicMock(id="user-sam")
    db.user.find_first = AsyncMock(return_value=account)
    db.orginvitation.create = AsyncMock(return_value=_invitation())

    await _create()

    invitation_routes._forget_cached_org_access.assert_awaited_once_with("user-sam")


@pytest.mark.asyncio
async def test_inviting_an_address_without_an_account_refreshes_nothing(db, send):
    db.orginvitation.create = AsyncMock(return_value=_invitation())

    await _create()

    invitation_routes._forget_cached_org_access.assert_not_awaited()


@pytest.mark.asyncio
async def test_resending_emails_the_new_link_once(db, send):
    pending = _invitation()
    refreshed = _invitation(token="tok-rotated")
    db.orginvitation.find_unique = AsyncMock(side_effect=[pending, pending, refreshed])
    db.orginvitation.update_many = AsyncMock(return_value=1)

    response = await _resend()

    send.assert_awaited_once_with(refreshed, INVITATION_TTL_DAYS)
    assert (response.token, response.email_sent) == ("tok-rotated", True)


@pytest.mark.asyncio
async def test_a_resend_that_is_refused_emails_nothing(db, send):
    accepted = _invitation(acceptedAt=NOW)
    db.orginvitation.find_unique = AsyncMock(return_value=accepted)
    db.orginvitation.update_many = AsyncMock()

    with pytest.raises(invitation_routes.HTTPException):
        await _resend()

    send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "expires_at, takes_a_seat",
    [(NOW - timedelta(days=1), True), (NOW + timedelta(days=1), False)],
    ids=["expired", "pending"],
)
async def test_reviving_an_expired_invitation_takes_a_seat(
    db, send, expires_at, takes_a_seat
):
    """An expired invitation gave its seat back; a pending one still holds it."""
    invitation = _invitation(expiresAt=expires_at)
    db.orginvitation.find_unique = AsyncMock(
        side_effect=[invitation, invitation, _invitation(token="tok-rotated")]
    )
    db.orginvitation.update_many = AsyncMock(return_value=1)

    await _resend()

    seat_check = invitation_routes.assert_free_seat
    assert seat_check.await_count == (1 if takes_a_seat else 0)
    if takes_a_seat:
        assert seat_check.await_args.kwargs == {"accepting": False}
