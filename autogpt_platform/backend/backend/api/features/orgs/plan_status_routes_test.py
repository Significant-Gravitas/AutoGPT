"""GET /api/orgs/{org_id}/plan-status: every member reads where the plan
stands; ``can_renew`` marks its owners, admins and billing managers."""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext

from backend.api.features.orgs import plan_status_routes
from backend.api.utils.exceptions import add_exception_handlers
from backend.copilot.rate_limit import SubscriptionTier
from backend.data import org_plan_status
from backend.data.org_plan import OrgPlan, OrgPlanSnapshot

app = fastapi.FastAPI()
app.include_router(plan_status_routes.router, prefix="/orgs")
# The API's own answers to errors, such as a 404 for an organization gone.
add_exception_handlers(app)
client = fastapi.testclient.TestClient(app)

ENDED = datetime.now(timezone.utc) - timedelta(days=2)


def _ctx(org_id: str = "org-1", **roles: bool) -> RequestContext:
    fields = {
        "is_org_owner": False,
        "is_org_admin": False,
        "is_org_billing_manager": False,
        "is_team_admin": False,
        "is_team_billing_manager": False,
    }
    return RequestContext(
        user_id="user-1",
        org_id=org_id,
        team_id=None,
        seat_status="ACTIVE",
        **(fields | roles),
    )


@asynccontextmanager
async def _live_access_held(*_args, **_kwargs):
    yield True


@pytest.fixture(autouse=True)
def org(mocker, mock_jwt_user):
    """A team org named Acme, owned by Dana, whose plan ended two days ago.
    The role check on the faked context still runs; only its live re-check
    against the database is held open."""
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    mocker.patch("backend.api.live_auth.live_org_permission_barrier", _live_access_held)
    mocker.patch.object(plan_status_routes, "require_org_collaboration", AsyncMock())
    mocker.patch.object(
        org_plan_status, "is_platform_payment_enabled", return_value=True
    )
    plan = OrgPlan(
        tier=SubscriptionTier.BUSINESS,
        seats=3,
        status="active",
        ends_at=ENDED,
        note=None,
        updated_at=ENDED,
    )
    mocker.patch.object(
        org_plan_status,
        "get_org_plan_snapshot",
        AsyncMock(
            return_value=OrgPlanSnapshot(
                org_id="org-1", exists=True, is_live=True, plan=plan
            )
        ),
    )
    organization = MagicMock()
    organization.prisma.return_value.find_unique = AsyncMock(
        return_value=SimpleNamespace(name="Acme", deletedAt=None)
    )
    mocker.patch.object(org_plan_status, "Organization", organization)
    owner = SimpleNamespace(User=SimpleNamespace(name="Dana", email="dana@acme.test"))
    member = MagicMock()
    member.prisma.return_value.find_first = AsyncMock(return_value=owner)
    mocker.patch.object(org_plan_status, "OrgMember", member)
    yield
    app.dependency_overrides.clear()


@pytest.mark.parametrize(
    "roles, can_renew",
    [
        ({}, False),
        ({"is_org_owner": True}, True),
        ({"is_org_admin": True}, True),
        ({"is_org_billing_manager": True}, True),
    ],
    ids=["member", "owner", "admin", "billing-manager"],
)
def test_every_member_reads_it_and_those_asked_to_renew_are_marked(roles, can_renew):
    app.dependency_overrides[get_request_context] = lambda: _ctx(**roles)

    response = client.get("/orgs/org-1/plan-status")

    assert response.status_code == 200
    body = response.json()
    assert body["state"] == "ended"
    assert body["org_name"] == "Acme"
    assert body["owner_name"] == "Dana"
    assert datetime.fromisoformat(body["ends_at"]) == ENDED
    assert body["can_renew"] is can_renew


def test_another_organizations_status_is_refused():
    app.dependency_overrides[get_request_context] = lambda: _ctx(org_id="org-2")

    assert client.get("/orgs/org-1/plan-status").status_code == 403


def test_a_deleted_organizations_status_is_not_found():
    """A deleted organization has no plan to tell of, even to its owner whose
    session still names it: not found, rather than a banner."""
    app.dependency_overrides[get_request_context] = lambda: _ctx(is_org_owner=True)
    org_plan_status.Organization.prisma.return_value.find_unique = AsyncMock(
        return_value=SimpleNamespace(name="Acme", deletedAt=ENDED)
    )

    response = client.get("/orgs/org-1/plan-status")

    assert response.status_code == 404
    assert "org-1" in response.json()["detail"]
