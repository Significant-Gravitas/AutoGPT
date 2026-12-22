"""An invitation that makes someone an admin is taken only by an account that
has proved its address, end to end through the real app and its real check:
the account's sign-in identity, which sign-up leaves unverified and the
emailed verification link marks verified. Refused before; taken once the link
has been opened and the person has signed in again, which has the app read
the address afresh, as it keeps what it read for minutes."""

from datetime import datetime, timedelta, timezone

import fastapi
import httpx
import pytest
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.features.orgs.invitation_routes import (
    ROLE_INVITATION_NEEDS_A_PROVEN_EMAIL,
)
from backend.api.request_path.conftest import USER_HEADER, Accounts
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
