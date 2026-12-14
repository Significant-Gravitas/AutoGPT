"""With organizations off, a request may name only the caller's own personal
organization and its default team (``backend.api.org_rollout``).

The boundary replaces the request-context resolver, so it covers every route
that reads the context, including through ``requires_org_permission``,
``requires_team_permission`` and ``requires_resource_permission``. A request
that names no organization reads nothing more. Routes marked
``org_rollout_cleanup`` stay open.
"""

from unittest.mock import AsyncMock

import pytest
from autogpt_libs.auth import (
    get_request_context,
    requires_org_permission,
    requires_resource_permission,
    requires_team_permission,
)
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction, TeamAction
from fastapi import FastAPI, Request, Security
from httpx import ASGITransport, AsyncClient

from backend.api import org_rollout

pytestmark = pytest.mark.asyncio
REFUSED = "Organization collaboration is not enabled for this account"


@pytest.fixture
def boundary(monkeypatch, mocker):
    """An app with the boundary installed, organizations off, and the
    caller's personal org ``personal`` with default team ``default-team``."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    lookup = mocker.patch.object(
        org_rollout,
        "get_user_default_team",
        AsyncMock(return_value=("personal", "default-team")),
    )
    app = FastAPI()
    org_rollout.install_org_rollout_boundary(app)
    app.dependency_overrides[get_jwt_payload] = lambda: {"sub": "owner"}

    async def resolve(request: Request, jwt_payload: dict) -> RequestContext:
        return RequestContext(
            user_id=jwt_payload["sub"],
            org_id=request.headers.get("X-Org-Id", "personal"),
            team_id=request.headers.get("X-Team-Id") or None,
            is_org_owner=True,
            is_org_admin=True,
            is_org_billing_manager=False,
            is_team_admin=True,
            is_team_billing_manager=False,
            seat_status="ACTIVE",
        )

    resolver = mocker.patch.object(
        org_rollout, "resolve_request_context", AsyncMock(side_effect=resolve)
    )

    @app.post("/resource")
    async def resource(ctx: RequestContext = Security(get_request_context)):
        return {"org": ctx.org_id, "team": ctx.team_id}

    @app.get("/org-permission")
    async def org_permission(
        ctx: RequestContext = Security(requires_org_permission(OrgAction.VIEW_ORG)),
    ):
        return {"org": ctx.org_id}

    @app.get("/team-permission")
    async def team_permission(
        ctx: RequestContext = Security(
            requires_team_permission(TeamAction.VIEW_EXECUTIONS)
        ),
    ):
        return {"org": ctx.org_id}

    @app.get("/resource-permission")
    async def resource_permission(
        ctx: RequestContext = Security(
            requires_resource_permission(
                OrgAction.VIEW_RESOURCES, TeamAction.VIEW_EXECUTIONS
            )
        ),
    ):
        return {"org": ctx.org_id}

    @app.delete("/cleanup")
    @org_rollout.org_rollout_cleanup
    async def cleanup(ctx: RequestContext = Security(get_request_context)):
        return {"org": ctx.org_id, "team": ctx.team_id}

    return app, resolver, lookup


async def _send(app: FastAPI, method: str, path: str, headers: dict[str, str]):
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        return await client.request(method, path, headers=headers)


@pytest.mark.parametrize(
    "org, team",
    [
        ("shared", "shared-team"),
        ("shared", ""),
        ("someone-elses-personal", "their-default"),
        ("personal", "another-team"),
    ],
)
async def test_an_org_header_is_refused_with_orgs_off(boundary, org, team):
    app, resolver, _ = boundary

    response = await _send(
        app, "POST", "/resource", {"X-Org-Id": org, "X-Team-Id": team}
    )

    assert response.status_code == 403
    assert response.json()["detail"] == REFUSED
    resolver.assert_awaited_once()


@pytest.mark.parametrize(
    "path", ["/org-permission", "/team-permission", "/resource-permission"]
)
async def test_the_permission_dependencies_go_through_the_boundary(boundary, path):
    app, _, _ = boundary

    response = await _send(
        app, "GET", path, {"X-Org-Id": "shared", "X-Team-Id": "shared-team"}
    )

    assert response.status_code == 403
    assert response.json()["detail"] == REFUSED


@pytest.mark.parametrize(
    "headers",
    [
        {"X-Org-Id": "personal"},
        {"X-Org-Id": "personal", "X-Team-Id": "default-team"},
    ],
)
async def test_the_callers_own_personal_scope_is_allowed(boundary, headers):
    app, _, lookup = boundary

    response = await _send(app, "POST", "/resource", headers)

    assert response.status_code == 200, response.text
    assert response.json()["org"] == "personal"
    lookup.assert_awaited_once_with("owner")


async def test_no_header_reads_nothing(boundary, mocker):
    app, resolver, lookup = boundary
    gate = mocker.patch.object(
        org_rollout, "org_collaboration_enabled", AsyncMock(return_value=False)
    )

    response = await _send(app, "POST", "/resource", {})

    assert response.status_code == 200, response.text
    assert response.json() == {"org": "personal", "team": None}
    resolver.assert_awaited_once()
    lookup.assert_not_awaited()
    gate.assert_not_awaited()


async def test_a_cleanup_route_stays_open(boundary):
    app, _, lookup = boundary

    response = await _send(
        app, "DELETE", "/cleanup", {"X-Org-Id": "shared", "X-Team-Id": "shared-team"}
    )

    assert response.status_code == 200, response.text
    assert response.json() == {"org": "shared", "team": "shared-team"}
    lookup.assert_not_awaited()


async def test_with_organizations_on_any_scope_goes_through(boundary, monkeypatch):
    app, _, lookup = boundary
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")

    response = await _send(
        app, "POST", "/resource", {"X-Org-Id": "shared", "X-Team-Id": "shared-team"}
    )

    assert response.status_code == 200, response.text
    lookup.assert_not_awaited()


async def test_the_boundary_keeps_refusing_a_banned_account(boundary, mocker):
    """It replaces the resolver, so it keeps that resolver's ban check."""
    app, resolver, _ = boundary
    mocker.patch(
        "autogpt_libs.auth.dependencies._is_banned", AsyncMock(return_value=True)
    )

    response = await _send(app, "POST", "/resource", {"X-Org-Id": "personal"})

    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "account_banned"
    resolver.assert_not_awaited()
