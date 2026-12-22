"""Creating or resending an invitation emails its link, once each time; the
response says whether the email went and carries the link it holds."""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException

from backend.api.features.orgs import invitation_email, invitation_routes
from backend.api.features.orgs.invitation_routes import INVITATION_TTL_DAYS
from backend.api.features.orgs.model import CreateInvitationRequest

ORG_ID = "org-aaa"
OWNER = "user-owner-1"
NOW = datetime.now(timezone.utc)
FRONTEND = "https://platform.example.com"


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


def _link(token: str) -> str:
    return f"{FRONTEND}/org/invite/{token}"


@pytest.fixture(autouse=True)
def frontend(monkeypatch):
    monkeypatch.setattr(invitation_email.settings.config, "frontend_base_url", FRONTEND)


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


@pytest.fixture
def forget():
    """Dropping cached organization access, stubbed by the conftest."""
    return invitation_routes.forget_org_access_best_effort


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

    send.assert_awaited_once_with(created, _link("tok-new"), INVITATION_TTL_DAYS)
    assert (response.token, response.email_sent) == ("tok-new", True)
    assert response.join_url == _link("tok-new")


@pytest.mark.asyncio
async def test_an_invitation_whose_email_failed_is_kept_and_says_so(db, send):
    send.return_value = False
    db.orginvitation.create = AsyncMock(return_value=_invitation(token="tok-new"))

    response = await _create()

    db.orginvitation.create.assert_awaited_once()
    assert (response.token, response.email_sent) == ("tok-new", False)
    assert response.join_url == _link("tok-new")


@pytest.mark.asyncio
async def test_without_a_frontend_address_there_is_no_link_to_send(
    db, send, monkeypatch
):
    monkeypatch.setattr(invitation_email.settings.config, "frontend_base_url", "")
    send.return_value = False
    created = _invitation(token="tok-new")
    db.orginvitation.create = AsyncMock(return_value=created)

    response = await _create()

    send.assert_awaited_once_with(created, None, INVITATION_TTL_DAYS)
    assert (response.join_url, response.email_sent) == (None, False)


@pytest.mark.asyncio
async def test_inviting_an_existing_account_refreshes_its_cached_access(
    db, send, forget
):
    db.user.find_first = AsyncMock(return_value=MagicMock(id="user-sam"))
    db.orginvitation.create = AsyncMock(return_value=_invitation())

    await _create()

    forget.assert_awaited_once_with("user-sam")


@pytest.mark.asyncio
async def test_inviting_an_address_without_an_account_refreshes_nothing(
    db, send, forget
):
    db.orginvitation.create = AsyncMock(return_value=_invitation())

    await _create()

    forget.assert_not_awaited()


@pytest.mark.asyncio
async def test_resending_emails_the_new_link_once(db, send):
    pending = _invitation()
    refreshed = _invitation(token="tok-rotated")
    db.orginvitation.find_unique = AsyncMock(side_effect=[pending, pending, refreshed])
    db.orginvitation.update_many = AsyncMock(return_value=1)

    response = await _resend()

    send.assert_awaited_once_with(refreshed, _link("tok-rotated"), INVITATION_TTL_DAYS)
    assert (response.token, response.email_sent) == ("tok-rotated", True)
    assert response.join_url == _link("tok-rotated")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "expires_in", [timedelta(days=-1), timedelta(days=3)], ids=["expired", "pending"]
)
@pytest.mark.parametrize(
    "target, holder, refreshed_ids",
    [
        ("user-sam", "user-sam", {"user-sam"}),
        (None, "user-signed-up-since", {"user-signed-up-since"}),
        ("user-sam", "user-now-holding-it", {"user-sam", "user-now-holding-it"}),
    ],
    ids=["invited account", "account made since", "address moved"],
)
async def test_resending_refreshes_the_cached_access_of_each_account_it_reaches(
    db, send, forget, expires_in, target, holder, refreshed_ids
):
    """A revived invitation passes organizations on again. Every account it
    reaches may hold a cached "no", which would refuse the new link."""
    invitation = _invitation(targetUserId=target, expiresAt=NOW + expires_in)
    db.orginvitation.find_unique = AsyncMock(
        side_effect=[invitation, invitation, _invitation(targetUserId=target)]
    )
    db.orginvitation.update_many = AsyncMock(return_value=1)
    db.user.find_first = AsyncMock(return_value=MagicMock(id=holder))

    await _resend()

    forget.assert_awaited_once()
    assert set(forget.await_args.args) == refreshed_ids
    send.assert_awaited_once()


@pytest.mark.asyncio
async def test_resending_to_an_address_without_an_account_refreshes_nothing(
    db, send, forget
):
    invitation = _invitation(expiresAt=NOW - timedelta(days=1))
    db.orginvitation.find_unique = AsyncMock(
        side_effect=[invitation, invitation, _invitation(token="tok-rotated")]
    )
    db.orginvitation.update_many = AsyncMock(return_value=1)

    await _resend()

    forget.assert_not_awaited()
    send.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_resend_that_is_refused_emails_nothing(db, send):
    accepted = _invitation(acceptedAt=NOW)
    db.orginvitation.find_unique = AsyncMock(return_value=accepted)
    db.orginvitation.update_many = AsyncMock()

    with pytest.raises(invitation_routes.HTTPException):
        await _resend()

    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_revival_refused_for_want_of_a_seat_changes_and_emails_nothing(
    db, send, forget, mocker
):
    expired = _invitation(expiresAt=NOW - timedelta(days=1))
    db.orginvitation.find_unique = AsyncMock(return_value=expired)
    db.orginvitation.update_many = AsyncMock(return_value=1)
    seats_taken = HTTPException(409, detail="All 3 seats are taken")
    mocker.patch.object(
        invitation_routes, "assert_free_seat", AsyncMock(side_effect=seats_taken)
    )

    with pytest.raises(HTTPException) as refused:
        await _resend()

    assert refused.value is seats_taken
    db.orginvitation.update_many.assert_not_awaited()
    send.assert_not_awaited()
    forget.assert_not_awaited()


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
