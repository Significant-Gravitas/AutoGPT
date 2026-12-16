"""With organizations off, a member of a team organization is refused every
route of the organization API in that organization's scope, before any of the
route's data functions run. Only the clean-up routes (leave, remove, delete,
revoke, decline) stay open, so nobody is stuck in an organization they can't
use.

The routes are read from the three routers, so a new one is checked too.
"""

from unittest.mock import AsyncMock

import pytest
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext
from fastapi import FastAPI, Request
from fastapi.routing import APIRoute
from httpx import ASGITransport, AsyncClient

from backend.api import org_rollout
from backend.api.features.orgs import invitation_routes, routes, team_routes
from backend.api.utils.exceptions import add_exception_handlers

pytestmark = pytest.mark.asyncio
REFUSED = "Organization collaboration is not enabled for this account"
TEAM_ORG, TEAM, MEMBER = "team-org", "team-org-default", "member"
FILLED = {
    "org_id": TEAM_ORG,
    "ws_id": TEAM,
    "uid": "someone",
    "invitation_id": "invitation",
    "filename": "avatar.png",
}
# The routes that stay open with organizations off: leaving, removing,
# deleting and declining. Listed here, not read from the routes, so a route
# that loses or gains the clean-up marker fails.
CLEANUP = {
    ("DELETE", "/api/orgs/{org_id}"),
    ("DELETE", "/api/orgs/{org_id}/members/{uid}"),
    ("DELETE", "/api/orgs/{org_id}/workspaces/{ws_id}"),
    ("POST", "/api/orgs/{org_id}/workspaces/{ws_id}/leave"),
    ("DELETE", "/api/orgs/{org_id}/workspaces/{ws_id}/members/{uid}"),
    ("DELETE", "/api/orgs/{org_id}/invitations/{invitation_id}"),
    ("POST", "/api/invitations/{token}/decline"),
}


def _org_api() -> FastAPI:
    """The organization API, mounted where the REST app mounts it."""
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
ORG_SCOPED = sorted(
    (method, route.path)
    for route in APP.routes
    if isinstance(route, APIRoute) and "{org_id}" in route.path
    for method in route.methods
)


@pytest.fixture
def data(mocker, monkeypatch):
    """Organizations off; the member's context in the team organization; every
    data function the routes call replaced by a mock that records it."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    mocker.patch.object(
        org_rollout,
        "get_user_default_team",
        AsyncMock(return_value=("personal", "personal-default")),
    )

    async def resolve(request: Request, jwt_payload: dict) -> RequestContext:
        return RequestContext(
            user_id=MEMBER,
            org_id=request.headers["X-Org-Id"],
            team_id=request.headers["X-Team-Id"],
            is_org_owner=True,
            is_org_admin=True,
            is_org_billing_manager=True,
            is_team_admin=True,
            is_team_billing_manager=False,
            seat_status="ACTIVE",
        )

    mocker.patch.object(
        org_rollout, "resolve_request_context", AsyncMock(side_effect=resolve)
    )
    APP.dependency_overrides[get_jwt_payload] = lambda: {"sub": MEMBER}
    mocks = [
        mocker.patch.object(routes, "org_db", AsyncMock()),
        mocker.patch.object(routes, "member_removal", AsyncMock()),
        mocker.patch.object(team_routes, "org_db", AsyncMock()),
        mocker.patch.object(team_routes, "team_db", AsyncMock()),
        mocker.patch.object(team_routes, "member_removal", AsyncMock()),
        mocker.patch.object(invitation_routes, "prisma", AsyncMock()),
    ]
    yield mocks
    APP.dependency_overrides.pop(get_jwt_payload, None)


def test_the_org_api_has_routes_to_check():
    assert len(ORG_SCOPED) >= 20


def test_exactly_the_cleanup_routes_carry_the_cleanup_marker():
    marked = {
        (method, route.path)
        for route in APP.routes
        if isinstance(route, APIRoute)
        and route.endpoint in org_rollout._cleanup_endpoints
        for method in route.methods
    }

    assert marked == CLEANUP


@pytest.mark.parametrize(
    "method, path", ORG_SCOPED, ids=[f"{m} {p}" for m, p in ORG_SCOPED]
)
async def test_an_orgs_off_member_is_refused_every_org_route_but_clean_up(
    data, method, path
):
    url = path.format(**FILLED)
    async with AsyncClient(
        transport=ASGITransport(app=APP, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        response = await client.request(
            method, url, json={}, headers={"X-Org-Id": TEAM_ORG, "X-Team-Id": TEAM}
        )

    refused = response.status_code == 403 and response.json() == {"detail": REFUSED}
    touched = any(mock.mock_calls for mock in data)
    if (method, path) in CLEANUP:
        assert not refused, response.text
        assert touched, "a clean-up route should reach its data functions"
    else:
        assert refused, response.text
        assert not touched, "no data function may run before the refusal"
