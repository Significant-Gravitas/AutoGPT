"""The billing-manager role is given or taken only by a holder of MANAGE_BILLING."""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth import get_request_context
from autogpt_libs.auth.models import RequestContext

from . import db as orgs_db
from . import invitation_routes, routes
from .model import InvitationCreateResponse, OrgMemberResponse

ORG_ID = "org-1"
CALLER_ID = "caller-1"
MEMBER_ID = "member-1"
NOW = datetime(2026, 11, 1, tzinfo=timezone.utc)


def _ctx(*, owner=False, admin=False, billing=False) -> RequestContext:
    return RequestContext(
        user_id=CALLER_ID,
        org_id=ORG_ID,
        team_id=None,
        is_org_owner=owner,
        is_org_admin=admin,
        is_org_billing_manager=billing,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


ADMIN = _ctx(admin=True)
OWNER = _ctx(owner=True, admin=True)
BILLING_ADMIN = _ctx(admin=True, billing=True)


@pytest.fixture
def app(mocker):
    app = fastapi.FastAPI()
    app.include_router(routes.router, prefix="/orgs")
    app.include_router(
        invitation_routes.org_router, prefix="/orgs/{org_id}/invitations"
    )
    mocker.patch.object(
        orgs_db,
        "update_org_member",
        AsyncMock(
            return_value=OrgMemberResponse(
                id="m-1",
                user_id=MEMBER_ID,
                email="member@example.com",
                name=None,
                is_owner=False,
                is_admin=False,
                is_billing_manager=True,
                is_you=False,
                joined_at=NOW,
            )
        ),
    )
    client = MagicMock()
    client.organization.find_unique = AsyncMock(
        return_value=MagicMock(isPersonal=False)
    )
    client.orginvitation.create = AsyncMock(side_effect=_stored_invitation)
    mocker.patch.object(invitation_routes, "prisma", client)

    async def create_locked(org_id, request, user_id):
        return InvitationCreateResponse.from_db(
            _stored_invitation(
                data={
                    "orgId": org_id,
                    "email": request.email,
                    "isAdmin": request.is_admin,
                    "isBillingManager": request.is_billing_manager,
                    "expiresAt": NOW + timedelta(days=3650),
                    "invitedByUserId": user_id,
                    "teamIds": request.team_ids,
                }
            )
        )

    mocker.patch.object(
        invitation_routes,
        "_create_invitation_locked",
        AsyncMock(side_effect=create_locked),
    )
    mocker.patch.object(invitation_routes, "check_invitation_rate", AsyncMock())
    return app


def _client(app: fastapi.FastAPI, ctx: RequestContext) -> fastapi.testclient.TestClient:
    app.dependency_overrides[get_request_context] = lambda: ctx
    return fastapi.testclient.TestClient(app)


@pytest.mark.parametrize(
    "uid, body",
    [
        (CALLER_ID, {"is_billing_manager": True}),
        (MEMBER_ID, {"is_billing_manager": True}),
        (MEMBER_ID, {"is_billing_manager": False}),
    ],
    ids=["own-row", "grant", "revoke"],
)
def test_an_admin_without_billing_cannot_change_the_role(app, uid, body):
    response = _client(app, ADMIN).patch(f"/orgs/{ORG_ID}/members/{uid}", json=body)

    assert response.status_code == 403
    assert response.json()["detail"] == "Missing org permission: MANAGE_BILLING"
    orgs_db.update_org_member.assert_not_awaited()


@pytest.mark.parametrize(
    "ctx, body",
    [
        (ADMIN, {"is_admin": True}),
        (OWNER, {"is_billing_manager": True}),
        (BILLING_ADMIN, {"is_billing_manager": True}),
    ],
    ids=["admin-sets-admin", "owner", "admin-holding-billing"],
)
def test_a_role_change_the_caller_may_make_goes_through(app, ctx, body):
    response = _client(app, ctx).patch(f"/orgs/{ORG_ID}/members/{MEMBER_ID}", json=body)

    assert response.status_code == 200
    orgs_db.update_org_member.assert_awaited_once()


@pytest.mark.parametrize(
    "ctx, billing, status",
    [
        (ADMIN, True, 403),
        (ADMIN, False, 200),
        (OWNER, True, 200),
        (BILLING_ADMIN, True, 200),
    ],
    ids=["admin-billing", "admin-plain", "owner-billing", "billing-admin-billing"],
)
def test_an_invitation_carries_the_role_only_from_a_billing_holder(
    app, ctx, billing, status
):
    response = _client(app, ctx).post(
        f"/orgs/{ORG_ID}/invitations",
        json={"email": "new@example.com", "is_billing_manager": billing},
    )

    assert response.status_code == status
    assert invitation_routes._create_invitation_locked.await_count == (
        1 if status == 200 else 0
    )


@pytest.mark.parametrize(
    "inviter",
    [
        MagicMock(isOwner=True, isBillingManager=False),
        MagicMock(isOwner=False, isBillingManager=True),
    ],
    ids=["owner", "billing-manager"],
)
@pytest.mark.asyncio
async def test_accepting_grants_the_role_while_the_inviter_holds_billing(
    mocker, inviter
):
    client, add = _accepting_a_billing_invitation(mocker, inviter)

    await invitation_routes.accept_invitation("tok-1", user_id=MEMBER_ID)

    assert add.await_args.kwargs["data"]["create"]["isBillingManager"] is True
    assert client.orgmember.find_first.await_args.kwargs["where"] == {
        "orgId": ORG_ID,
        "userId": CALLER_ID,
        "status": "ACTIVE",
    }


@pytest.mark.parametrize(
    "inviter",
    [MagicMock(isOwner=False, isBillingManager=False), None],
    ids=["plain-admin", "inviter-gone"],
)
@pytest.mark.asyncio
async def test_accepting_is_refused_once_the_inviter_cannot_grant_billing(
    mocker, inviter
):
    """The invitation stays pending rather than joining the member without the role."""
    client, add = _accepting_a_billing_invitation(mocker, inviter)

    with pytest.raises(fastapi.HTTPException) as refused:
        await invitation_routes.accept_invitation("tok-1", user_id=MEMBER_ID)

    assert refused.value.status_code == 409
    add.assert_not_awaited()
    client.orginvitation.update.assert_not_awaited()


def _accepting_a_billing_invitation(mocker, inviter) -> tuple[MagicMock, AsyncMock]:
    invitation = _stored_invitation(
        data={
            "orgId": ORG_ID,
            "email": "new@example.com",
            "isAdmin": False,
            "isBillingManager": True,
            "expiresAt": NOW + timedelta(days=3650),
            "invitedByUserId": CALLER_ID,
            "teamIds": [],
        }
    )
    invitation.acceptedAt = invitation.revokedAt = None
    invitation.Org = MagicMock(deletedAt=None, isPersonal=False)
    client = MagicMock()
    client.orginvitation.find_unique = AsyncMock(return_value=invitation)
    client.orginvitation.update = AsyncMock()
    client.user.find_unique = AsyncMock(
        return_value=SimpleNamespace(email="new@example.com", name=None)
    )
    client.orgmember.find_first = AsyncMock(return_value=inviter)
    mocker.patch.object(invitation_routes, "prisma", client)
    client.organization.find_first = AsyncMock(
        return_value=MagicMock(deletedAt=None, isPersonal=False)
    )
    client.orgmember.find_unique = AsyncMock(return_value=None)
    client.orgmember.upsert = AsyncMock()
    client.team.find_many = AsyncMock(return_value=[])
    client.orginvitation.update_many = AsyncMock(return_value=1)

    @asynccontextmanager
    async def transaction():
        yield client

    mocker.patch.object(invitation_routes, "transaction", transaction)
    mocker.patch.object(invitation_routes, "check_membership_count", AsyncMock())
    mocker.patch.object(invitation_routes, "lock_org_membership", AsyncMock())
    mocker.patch.object(invitation_routes, "assert_free_seat", AsyncMock())
    # A billing invitation takes an account that has proved its address
    # (`owner_only_roles_db_test.py` runs that check for real).
    mocker.patch.object(
        invitation_routes,
        "has_proven_email",
        AsyncMock(return_value=True),
    )
    return client, client.orgmember.upsert


def _stored_invitation(data: dict) -> MagicMock:
    inv = MagicMock(
        id="inv-1",
        token="tok-1",
        email=data["email"],
        isAdmin=data["isAdmin"],
        isBillingManager=data["isBillingManager"],
        expiresAt=data["expiresAt"],
        createdAt=NOW,
        teamIds=data["teamIds"],
        orgId=data["orgId"],
        invitedByUserId=data["invitedByUserId"],
    )
    return inv
