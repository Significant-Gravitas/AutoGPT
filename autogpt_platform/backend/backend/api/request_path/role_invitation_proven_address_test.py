"""An invitation that makes someone an admin is taken only by an account that
has proved its address, end to end through the real app and its real check:
the account's sign-in identity, which sign-up leaves unverified and the
emailed verification link marks verified. Refused before; taken once the link
has been opened and the person has signed in again, which has the app read
the address afresh, as it keeps what it read for minutes.

Someone who can't prove their address has the way round the refusal gives: the
owner invites them as a plain member, which replaces the refused invitation,
and gives them the role once they have joined."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import fastapi
import httpx
import pytest
import pytest_mock
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.features.orgs import invitation_routes, seats
from backend.api.features.orgs.invitation_routes import (
    ROLE_INVITATION_NEEDS_A_PROVEN_EMAIL,
)
from backend.api.features.orgs.invitee_routes import EMAIL_NOT_PROVEN
from backend.api.request_path.conftest import USER_HEADER, Account, Accounts
from backend.api.rest_api import app
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


def _signed_in_token(request: fastapi.Request) -> dict:
    """The token account setup reads, for whoever ``X-Test-User`` names."""
    user_id = request.headers[USER_HEADER]
    return {"sub": user_id, "role": "authenticated", "email": f"{user_id}@example.com"}


async def test_an_admin_invitation_waits_for_the_address_to_be_proved(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None
) -> None:
    owner = await accounts.personal()
    org_id, _ = await accounts.team_org(owner)
    newcomer = await accounts.personal()
    # As an email-and-password sign-up leaves the account: its identity
    # unverified.
    await prisma.authuser.create(
        data={
            "id": newcomer.user_id,
            "name": newcomer.user_id,
            "email": f"{newcomer.user_id}@example.com",
            "emailVerified": False,
        }
    )
    invitation = await prisma.orginvitation.create(
        data={
            "orgId": org_id,
            "email": f"{newcomer.user_id}@example.com",
            "invitedByUserId": owner.user_id,
            "expiresAt": datetime.now(timezone.utc) + timedelta(days=1),
            "isAdmin": True,
        }
    )
    accept = f"/api/invitations/{invitation.token}/accept"

    refused = await api.post(accept, headers=newcomer.signed_in())
    # The emailed link marks the identity verified (Better Auth, in the
    # frontend), and the sign-in it ends in sets the account up again.
    await prisma.authuser.update(
        where={"id": newcomer.user_id}, data={"emailVerified": True}
    )
    app.dependency_overrides[get_jwt_payload] = _signed_in_token
    signed_in = await api.post("/api/auth/user", headers=newcomer.signed_in())
    accepted = await api.post(accept, headers=newcomer.signed_in())
    member = await prisma.orgmember.find_first(
        where={"orgId": org_id, "userId": newcomer.user_id}
    )

    assert {
        "before the link": (refused.status_code, refused.json().get("detail")),
        "signing in again": signed_in.status_code,
        "after": accepted.status_code,
        "their place": member and (member.status, member.isAdmin),
    } == {
        "before the link": (403, ROLE_INVITATION_NEEDS_A_PROVEN_EMAIL),
        "signing in again": 200,
        "after": 200,
        "their place": ("ACTIVE", True),
    }
    # The refusal says the way round, for an account that can't verify its
    # address: an install that doesn't verify addresses has such accounts.
    assert "invite you as a member and then give you the role" in (
        refused.json()["detail"]
    )


@pytest.fixture
def no_emails(mocker: pytest_mock.MockFixture) -> None:
    """The notification service, which these tests don't start, sends them."""
    mocker.patch.object(
        invitation_routes, "send_invitation_email", AsyncMock(return_value=True)
    )


@pytest.fixture
def two_seats(mocker: pytest_mock.MockFixture) -> None:
    """Organizations on a plan with two seats: the owner's and one more."""
    mocker.patch.object(seats, "is_platform_payment_enabled", return_value=True)
    plan = MagicMock()
    plan.seat_limit.return_value = 2
    mocker.patch.object(seats, "read_org_plan_snapshot", AsyncMock(return_value=plan))


@pytest.mark.parametrize("role", ["is_admin", "is_billing_manager"])
async def test_the_way_round_a_refused_role_invitation_works(
    api: httpx.AsyncClient,
    accounts: Accounts,
    organizations_on: None,
    no_emails: None,
    two_seats: None,
    role: str,
) -> None:
    owner, newcomer = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    as_owner = owner.headers(org_id, team_id)
    me = newcomer.signed_in()
    invitations = f"/api/orgs/{org_id}/invitations"

    refused = await api.post(
        invitations, headers=as_owner, json={"email": _email(newcomer), role: True}
    )
    first = refused.json()
    by_link = await api.post(f"/api/invitations/{first['token']}/accept", headers=me)
    by_id = await api.post(f"/api/invitations/by-id/{first['id']}/accept", headers=me)
    # What both refusals say to ask for: a member's invitation, then the role.
    second = await api.post(
        invitations, headers=as_owner, json={"email": _email(newcomer)}
    )
    old_link = await api.post(f"/api/invitations/{first['token']}/accept", headers=me)
    joined = await api.post(
        f"/api/invitations/{second.json().get('token')}/accept", headers=me
    )
    promoted = await api.patch(
        f"/api/orgs/{org_id}/members/{newcomer.user_id}",
        headers=as_owner,
        json={role: True},
    )

    assert {
        "by link": (by_link.status_code, by_link.json()["detail"]),
        "by id": (by_id.status_code, by_id.json()["detail"]),
        "invited as a member": second.status_code,
        "the first link": old_link.status_code,
        "joined": joined.status_code,
        "given the role": (promoted.status_code, promoted.json().get(role)),
    } == {
        "by link": (403, ROLE_INVITATION_NEEDS_A_PROVEN_EMAIL),
        "by id": (403, EMAIL_NOT_PROVEN),
        "invited as a member": 200,
        "the first link": 400,
        "joined": 200,
        "given the role": (200, True),
    }, second.text


@pytest.mark.parametrize(
    "by, pending, wanted, status",
    [
        ("admin", {"isAdmin": True}, {}, 403),
        ("admin", {"isBillingManager": True}, {}, 403),
        ("admin", {}, {}, 409),
        ("owner", {}, {}, 409),
        ("owner", {}, {"is_admin": True}, 409),
        ("owner", {"isAdmin": True}, {"is_admin": True}, 409),
        ("owner", {"isAdmin": True}, {"is_billing_manager": True}, 409),
    ],
)
async def test_no_other_invitation_replaces_a_pending_one(
    api: httpx.AsyncClient,
    accounts: Accounts,
    organizations_on: None,
    no_emails: None,
    by: str,
    pending: dict[str, bool],
    wanted: dict[str, bool],
    status: int,
) -> None:
    people = {"owner": await accounts.personal(), "admin": await accounts.personal()}
    newcomer = await accounts.personal()
    org_id, team_id = await accounts.team_org(people["owner"])
    await accounts.join(people["admin"], org_id, team_id)
    await prisma.orgmember.update_many(
        where={"orgId": org_id, "userId": people["admin"].user_id},
        data={"isAdmin": True},
    )
    await _pending(org_id, people["owner"], _email(newcomer), **pending)

    response = await api.post(
        f"/api/orgs/{org_id}/invitations",
        headers=people[by].headers(org_id, team_id),
        json={"email": _email(newcomer), **wanted},
    )

    assert (response.status_code, await _still_pending(org_id)) == (
        status,
        [_email(newcomer)],
    ), response.text


async def test_a_lookalike_address_role_invitation_is_not_replaced(
    api: httpx.AsyncClient,
    accounts: Accounts,
    organizations_on: None,
    no_emails: None,
) -> None:
    """`_` matches any character in the pending lookup's pattern, so the
    lookalike alone still refuses the invitation, and is left as it was."""
    owner = await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await _pending(org_id, owner, "annXlee@example.com", isAdmin=True)

    response = await api.post(
        f"/api/orgs/{org_id}/invitations",
        headers=owner.headers(org_id, team_id),
        json={"email": "ann_lee@example.com"},
    )

    assert (response.status_code, await _still_pending(org_id)) == (
        409,
        ["annXlee@example.com"],
    ), response.text


@pytest.mark.parametrize(
    "created",
    [
        ["annXlee@example.com", "ann_lee@example.com"],
        ["ann_lee@example.com", "annXlee@example.com"],
    ],
    ids=["lookalike first", "lookalike last"],
)
async def test_a_role_invitation_is_replaced_beside_a_lookalike_address(
    api: httpx.AsyncClient,
    accounts: Accounts,
    organizations_on: None,
    no_emails: None,
    created: list[str],
) -> None:
    owner = await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    for email in created:
        await _pending(org_id, owner, email, isAdmin=True)

    response = await api.post(
        f"/api/orgs/{org_id}/invitations",
        headers=owner.headers(org_id, team_id),
        json={"email": "ann_lee@example.com"},
    )

    rows = await prisma.orginvitation.find_many(
        where={"orgId": org_id, "acceptedAt": None, "revokedAt": None}
    )
    assert response.status_code == 200, response.text
    assert {row.email: row.isAdmin for row in rows} == {
        "annXlee@example.com": True,
        "ann_lee@example.com": False,
    }


def _email(account: Account) -> str:
    return f"{account.user_id}@example.com"


async def _pending(org_id: str, inviter: Account, email: str, **roles: bool) -> None:
    await prisma.orginvitation.create(
        data={
            "orgId": org_id,
            "email": email,
            "invitedByUserId": inviter.user_id,
            "expiresAt": datetime.now(timezone.utc) + timedelta(days=1),
            "isAdmin": roles.get("isAdmin", False),
            "isBillingManager": roles.get("isBillingManager", False),
        }
    )


async def _still_pending(org_id: str) -> list[str]:
    rows = await prisma.orginvitation.find_many(
        where={"orgId": org_id, "acceptedAt": None, "revokedAt": None}
    )
    return [row.email for row in rows]
