"""With organizations off, the organization API refuses an account even in its
own personal organization, and refuses it its own invitations: every route is
refused before its data functions run, or is one of the few listed here.

- Clean-up routes (leave, remove, delete, revoke, decline) stay open.
- Two reads stay open: the org list, which holds only the personal
  organization, and its workspaces, which hold only its default team.
- Creating one is refused by its own check.
- Accepting an invitation is refused after its token is looked up.

The routes are read from the routers, so a new one is checked too.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext
from fastapi import FastAPI
from fastapi.routing import APIRoute
from httpx import ASGITransport, AsyncClient

from backend.api import org_rollout
from backend.api.features.orgs import invitation_routes, rollout, routes, team_routes
from backend.api.features.orgs.team_model import TeamResponse
from backend.api.utils.exceptions import add_exception_handlers

pytestmark = pytest.mark.asyncio
REFUSED = "Organization collaboration is not enabled for this account"
ADDED_OFF = "Organizations are not enabled for the account you're adding"
PERSONAL, DEFAULT_TEAM, USER = "personal", "personal-default", "owner"
EMAIL = "owner@example.com"
FILLED = {
    "org_id": PERSONAL,
    "ws_id": DEFAULT_TEAM,
    "uid": "someone",
    "invitation_id": "invitation",
    "token": "token",
}
CLEANUP = {
    ("DELETE", "/api/orgs/{org_id}"),
    ("DELETE", "/api/orgs/{org_id}/members/{uid}"),
    ("DELETE", "/api/orgs/{org_id}/workspaces/{ws_id}"),
    ("POST", "/api/orgs/{org_id}/workspaces/{ws_id}/leave"),
    ("DELETE", "/api/orgs/{org_id}/workspaces/{ws_id}/members/{uid}"),
    ("DELETE", "/api/orgs/{org_id}/invitations/{invitation_id}"),
    ("POST", "/api/invitations/{token}/decline"),
}
LISTED_READS = {("GET", "/api/orgs"), ("GET", "/api/orgs/{org_id}/workspaces")}
CREATE = ("POST", "/api/orgs")
ACCEPT = ("POST", "/api/invitations/{token}/accept")
# A body each write accepts, so the request reaches its handler.
BODIES = {
    ("POST", "/api/orgs"): {"name": "Acme", "slug": "acme"},
    ("POST", "/api/orgs/{org_id}/aliases"): {"alias_slug": "an-alias"},
    ("POST", "/api/orgs/{org_id}/invitations"): {"email": "someone@example.com"},
    ("POST", "/api/orgs/{org_id}/transfer-ownership"): {"new_owner_id": "someone"},
    ("POST", "/api/orgs/{org_id}/workspaces"): {"name": "Projects"},
    ("POST", "/api/orgs/{org_id}/workspaces/{ws_id}/members"): {"user_id": "x"},
}


def _org_api() -> FastAPI:
    app = FastAPI()
    add_exception_handlers(app)
    app.include_router(routes.router, prefix="/api/orgs")
    app.include_router(team_routes.router, prefix="/api/orgs/{org_id}/workspaces")
    app.include_router(
        invitation_routes.org_router, prefix="/api/orgs/{org_id}/invitations"
    )
    app.include_router(invitation_routes.router, prefix="/api/invitations")
    org_rollout.install_org_rollout_boundary(app)
    return app


APP = _org_api()
ROUTES = sorted(
    (method, route.path)
    for route in APP.routes
    if isinstance(route, APIRoute)
    for method in route.methods
)


def _team(team_id: str) -> TeamResponse:
    return TeamResponse(
        id=team_id,
        name=team_id,
        slug=team_id,
        description=None,
        is_default=team_id == DEFAULT_TEAM,
        join_policy="OPEN",
        org_id=PERSONAL,
        member_count=1,
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
    )


@pytest.fixture
def data(mocker, monkeypatch):
    """Organizations off; the account in its own personal organization, which
    has a second team besides its default one; every data function the
    routes call replaced by a mock that records it."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    owner = RequestContext(
        user_id=USER,
        org_id=PERSONAL,
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=True,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    mocker.patch.object(
        org_rollout, "resolve_request_context", AsyncMock(return_value=owner)
    )
    APP.dependency_overrides[get_jwt_payload] = lambda: {"sub": USER}
    org_db = mocker.patch.object(routes, "org_db", AsyncMock())
    org_db.list_user_orgs.return_value = []
    team_db = mocker.patch.object(team_routes, "team_db", AsyncMock())
    team_db.list_teams.return_value = [_team(DEFAULT_TEAM), _team("second")]
    lookup = mocker.patch.object(team_routes, "org_db", AsyncMock())
    lookup.get_user_default_team.return_value = (PERSONAL, DEFAULT_TEAM)
    prisma = mocker.patch.object(invitation_routes, "prisma", AsyncMock())
    prisma.orginvitation.find_unique.return_value = _invitation()
    prisma.user.find_unique.return_value = MagicMock(email=EMAIL)
    joined = mocker.patch.object(invitation_routes, "org_db", AsyncMock())
    mocks = [
        org_db,
        mocker.patch.object(routes, "stop_member_runs", AsyncMock()),
        team_db,
        lookup,
        prisma,
        joined,
    ]
    yield mocks
    APP.dependency_overrides.pop(get_jwt_payload, None)


def _invitation() -> MagicMock:
    return MagicMock(
        id="invitation",
        orgId="team-org",
        email=EMAIL,
        isAdmin=False,
        isBillingManager=False,
        invitedByUserId="inviter",
        teamIds=[],
        acceptedAt=None,
        revokedAt=None,
        expiresAt=datetime.now(timezone.utc) + timedelta(days=1),
        Org=MagicMock(deletedAt=None, isPersonal=False),
    )


async def _send(method: str, path: str):
    async with AsyncClient(
        transport=ASGITransport(app=APP, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        return await client.request(
            method, path.format(**FILLED), json=BODIES.get((method, path), {})
        )


def test_every_listed_route_exists():
    listed = CLEANUP | LISTED_READS | {CREATE, ACCEPT} | set(BODIES)
    assert listed <= set(ROUTES)


@pytest.mark.parametrize("method, path", ROUTES, ids=[f"{m} {p}" for m, p in ROUTES])
async def test_every_org_route_is_gated_cleanup_or_listed(data, method, path):
    response = await _send(method, path)

    assert response.status_code != 422, f"give {method} {path} a body: {response.text}"
    refused = response.status_code == 403 and response.json() == {"detail": REFUSED}
    touched = [mock for mock in data if mock.mock_calls]
    if (method, path) in CLEANUP | LISTED_READS:
        assert not refused, response.text
        assert touched, "it should reach its data functions"
    elif (method, path) == CREATE:
        assert response.status_code == 403, response.text
        assert not touched
    elif (method, path) == ACCEPT:
        assert refused, response.text
        joined = data[-1]
        assert not joined.add_org_member.await_count, "an orgs-off account joined"
    else:
        assert refused, response.text
        assert not touched, "no data function may run before the refusal"


async def test_a_personal_org_lists_only_its_default_team_with_orgs_off(data):
    response = await _send("GET", "/api/orgs/{org_id}/workspaces")

    assert response.status_code == 200, response.text
    assert [team["id"] for team in response.json()] == [DEFAULT_TEAM]


async def test_with_organizations_on_it_lists_every_team(data, monkeypatch):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")

    response = await _send("GET", "/api/orgs/{org_id}/workspaces")

    assert [team["id"] for team in response.json()] == [DEFAULT_TEAM, "second"]


@pytest.mark.parametrize("target_on, status", [(True, 200), (False, 403)])
async def test_only_someone_with_organizations_on_is_added_to_a_team(
    data, mocker, target_on, status
):
    """The caller has organizations on; the member they add needs them too."""
    enabled = AsyncMock(side_effect=lambda user_id, **_: user_id == USER or target_on)
    mocker.patch.object(rollout, "org_collaboration_enabled", enabled)
    mocker.patch.object(team_routes, "org_collaboration_enabled", enabled)
    team_db = data[2]
    team_db.add_team_member.return_value = {
        "id": "membership",
        "user_id": "x",
        "email": "x@example.com",
        "name": None,
        "is_admin": False,
        "is_billing_manager": False,
        "joined_at": "2026-12-01T00:00:00Z",
    }

    response = await _send("POST", "/api/orgs/{org_id}/workspaces/{ws_id}/members")

    assert response.status_code == status, response.text
    assert team_db.add_team_member.await_count == (1 if target_on else 0)
    if not target_on:
        assert response.json()["detail"] == ADDED_OFF


async def test_a_caller_who_cant_manage_the_team_learns_nothing_of_the_person(
    data, mocker
):
    """Only someone who may manage the team is told whether the person they
    add has organizations on: anyone else gets the team's own refusal, and
    the person isn't looked up."""
    enabled = AsyncMock(side_effect=lambda user_id, **_: user_id == USER)
    mocker.patch.object(rollout, "org_collaboration_enabled", enabled)
    mocker.patch.object(team_routes, "org_collaboration_enabled", enabled)
    member = RequestContext(
        user_id=USER,
        org_id=PERSONAL,
        team_id=None,
        is_org_owner=False,
        is_org_admin=False,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    mocker.patch.object(
        org_rollout, "resolve_request_context", AsyncMock(return_value=member)
    )
    team_db = data[2]
    team_db.is_admin_of_team.return_value = False

    response = await _send("POST", "/api/orgs/{org_id}/workspaces/{ws_id}/members")

    assert response.status_code == 403, response.text
    assert response.json()["detail"] == (
        "Must be a workspace admin or org admin to manage this workspace"
    )
    added = BODIES[("POST", "/api/orgs/{org_id}/workspaces/{ws_id}/members")]
    assert added["user_id"] not in [call.args[0] for call in enabled.await_args_list]
    team_db.add_team_member.assert_not_awaited()
