from datetime import UTC, datetime
from unittest.mock import ANY, AsyncMock

import pytest
from autogpt_libs.auth import (
    requires_org_permission,
    requires_resource_permission,
    requires_team_permission,
)
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction, TeamAction
from fastapi import FastAPI, HTTPException, Request, Security
from httpx import ASGITransport, AsyncClient
from prisma.enums import APIKeyPermission, APIKeyStatus

from backend.api import live_auth as v1
from backend.api import org_rollout, rest_api
from backend.api.external import middleware
from backend.data.auth.api_key import APIKeyInfo


@pytest.fixture
def rollout_boundary(monkeypatch, mocker):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    default = mocker.patch.object(
        org_rollout,
        "get_user_default_team",
        AsyncMock(return_value=("personal", "default-team")),
    )
    app = FastAPI()
    org_rollout.install_org_rollout_boundary(app)
    app.dependency_overrides[get_jwt_payload] = lambda: {"sub": "owner"}

    async def resolve(request: Request, jwt_payload: dict):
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

    auth = mocker.patch.object(
        org_rollout, "resolve_request_context", AsyncMock(side_effect=resolve)
    )

    @app.post("/resource")
    @app.delete("/resource")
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

    @app.get("/public")
    async def public():
        return {"public": True}

    return app, auth, default


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "DELETE"])
@pytest.mark.parametrize(
    "org,team",
    [
        ("shared", "shared-team"),
        ("someone-elses-personal", "their-default"),
        ("personal", "another-team"),
        ("shared", ""),
    ],
)
async def test_disabled_boundary_rejects_explicit_shared_headers(
    rollout_boundary, method, org, team
):
    app, auth, _ = rollout_boundary
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.request(
            method, "/resource", headers={"X-Org-Id": org, "X-Team-Id": team}
        )
    assert response.status_code == 403
    assert "not enabled" in response.json()["detail"]
    auth.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"X-Org-Id": "personal"},
        {"X-Org-Id": "personal", "X-Team-Id": "default-team"},
        {"X-Team-Id": "default-team"},
    ],
)
async def test_disabled_boundary_preserves_personal_context(rollout_boundary, headers):
    app, auth, _ = rollout_boundary
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/resource", headers=headers)
    assert response.status_code == 200
    assert response.json() == {"org": "personal", "team": headers.get("X-Team-Id")}
    auth.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path", ["/org-permission", "/team-permission", "/resource-permission"]
)
async def test_the_permission_dependencies_go_through_the_boundary(
    rollout_boundary, path
):
    app, _, _ = rollout_boundary
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get(
            path, headers={"X-Org-Id": "shared", "X-Team-Id": "shared-team"}
        )
    assert response.status_code == 403
    assert "not enabled" in response.json()["detail"]


@pytest.mark.asyncio
async def test_a_named_team_the_resolver_dropped_is_still_refused(rollout_boundary):
    """The check reads the team the request names, not the one the resolver
    settled on: one it dropped as unusable there is refused, never
    rewritten into the personal scope."""
    app, auth, default = rollout_boundary

    async def drop_the_team(request: Request, jwt_payload: dict):
        return RequestContext(
            user_id=jwt_payload["sub"],
            org_id="personal",
            team_id=None,
            is_org_owner=True,
            is_org_admin=True,
            is_org_billing_manager=False,
            is_team_admin=False,
            is_team_billing_manager=False,
            seat_status="ACTIVE",
        )

    auth.side_effect = drop_the_team
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/resource", headers={"X-Org-Id": "personal", "X-Team-Id": "shared-team"}
        )
    assert response.status_code == 403
    default.assert_awaited_once_with("owner")


@pytest.mark.asyncio
async def test_no_header_reads_nothing(rollout_boundary, mocker):
    app, auth, default = rollout_boundary
    gate = mocker.patch.object(
        org_rollout, "org_collaboration_enabled", AsyncMock(return_value=False)
    )
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/resource")
    assert response.status_code == 200, response.text
    assert response.json() == {"org": "personal", "team": None}
    auth.assert_awaited_once()
    default.assert_not_awaited()
    gate.assert_not_awaited()


@pytest.mark.asyncio
async def test_enabled_boundary_keeps_shared_scope(rollout_boundary, monkeypatch):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    app, auth, default = rollout_boundary
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/resource", headers={"X-Org-Id": "shared", "X-Team-Id": "shared-team"}
        )
    assert response.status_code == 200
    assert response.json() == {"org": "shared", "team": "shared-team"}
    auth.assert_awaited_once()
    default.assert_not_awaited()


@pytest.mark.asyncio
async def test_only_exact_cleanup_handler_is_exempt(rollout_boundary):
    app, auth, default = rollout_boundary
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.delete("/cleanup", headers={"X-Org-Id": "shared"})
    assert response.status_code == 200
    assert response.json()["org"] == "shared"
    auth.assert_awaited_once()
    default.assert_not_awaited()


@pytest.mark.asyncio
async def test_rollout_does_not_bypass_auth_even_for_cleanup(rollout_boundary):
    app, auth, default = rollout_boundary
    auth.side_effect = HTTPException(403, "Membership revoked")
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.delete("/cleanup", headers={"X-Org-Id": "shared"})
    assert response.status_code == 403
    assert response.json()["detail"] == "Membership revoked"
    default.assert_not_awaited()


@pytest.mark.asyncio
async def test_public_endpoints_do_not_gain_auth_or_rollout_dependency(
    rollout_boundary,
):
    app, auth, default = rollout_boundary
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/public", headers={"X-Org-Id": "shared"})
    assert response.status_code == 200
    auth.assert_not_awaited()
    default.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["X-API-Key", "Authorization"])
async def test_scoped_api_key_cannot_reenable_shared_resources(
    rollout_boundary, mocker, header
):
    app, _, _ = rollout_boundary
    auth = APIKeyInfo(
        id="key",
        name="test",
        head="agpt_x",
        tail="tail",
        status=APIKeyStatus.ACTIVE,
        scopes=[APIKeyPermission.READ_GRAPH],
        created_at=datetime.now(UTC),
        user_id="owner",
        organization_id="shared",
        team_id_restriction="shared-team",
    )
    validate = mocker.patch.object(
        middleware, "validate_api_key", AsyncMock(return_value=auth)
    )

    @app.get("/external")
    async def external(principal=Security(middleware.require_auth)):
        return {"org": principal.organization_id}

    # An API key also authenticates as a Bearer token (how MCP clients send it).
    value = "test-key" if header == "X-API-Key" else "Bearer test-key"
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/external", headers={header: value})
    assert response.status_code == 403
    validate.assert_awaited_once_with("test-key", before_verify=ANY)


@pytest.mark.asyncio
async def test_production_app_uses_boundary_before_resource_handler(
    rollout_boundary, mocker
):
    _, auth, _ = rollout_boundary
    # rest_api installs the boundary at import with this call. Tests that ran
    # before may have cleared the production app's overrides, so it is
    # installed here the same way; patch.dict puts the app back afterwards.
    assert (
        rest_api.install_org_rollout_boundary
        is org_rollout.install_org_rollout_boundary
    )
    mocker.patch.dict(
        rest_api.app.dependency_overrides, {get_jwt_payload: lambda: {"sub": "owner"}}
    )
    org_rollout.install_org_rollout_boundary(rest_api.app)
    async with AsyncClient(
        transport=ASGITransport(app=rest_api.app), base_url="http://test"
    ) as client:
        response = await client.get("/api/home", headers={"X-Org-Id": "shared"})
    assert response.status_code == 403
    assert "not enabled" in response.json()["detail"]
    auth.assert_awaited_once()


@pytest.mark.asyncio
async def test_boundary_keeps_refusing_a_banned_account(auth_row):
    """The boundary replaces get_request_context, so it must keep that
    resolver's ban check rather than read the bare token."""
    app = FastAPI()
    org_rollout.install_org_rollout_boundary(app)
    banned = auth_row("banned")
    app.dependency_overrides[get_jwt_payload] = lambda: {"sub": banned}

    @app.get("/resource")
    async def resource(ctx: RequestContext = Security(get_request_context)):
        return {"org": ctx.org_id}

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/resource")
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "account_banned"


@pytest.mark.asyncio
async def test_body_team_override_cannot_select_shared_team(rollout_boundary, mocker):
    membership = mocker.patch.object(
        v1, "get_user_team_ids", AsyncMock(return_value=["another-team"])
    )
    with pytest.raises(HTTPException) as error:
        await v1.resolve_write_team_id("owner", "personal", "another-team")
    assert error.value.status_code == 403
    membership.assert_awaited_once_with("owner", "personal")


def _context(
    *,
    user_id: str = "owner",
    org_id: str = "personal",
    team_id: str | None = "default-team",
    org_is_personal: bool | None = True,
    team_is_default: bool | None = True,
    is_org_owner: bool = True,
) -> RequestContext:
    return RequestContext(
        user_id=user_id,
        org_id=org_id,
        team_id=team_id,
        is_org_owner=is_org_owner,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
        org_is_personal=org_is_personal,
        team_is_default=team_is_default,
    )


@pytest.mark.asyncio
async def test_a_context_that_read_the_scope_answers_without_the_lookup(
    rollout_boundary,
):
    _, _, default = rollout_boundary

    await org_rollout.require_personal_scope_without_collaboration(
        "owner", "personal", "default-team", context=_context()
    )

    default.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "context",
    [
        _context(org_is_personal=False),
        _context(is_org_owner=False),
        _context(team_is_default=False),
    ],
    ids=["a team org", "not its owner", "not its default team"],
)
async def test_a_context_that_read_the_scope_refuses_without_the_lookup(
    rollout_boundary, context: RequestContext
):
    _, _, default = rollout_boundary

    with pytest.raises(HTTPException) as refused:
        await org_rollout.require_personal_scope_without_collaboration(
            "owner", "personal", "default-team", context=context
        )

    assert refused.value.status_code == 403
    default.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "context, team_id",
    [
        (_context(user_id="someone-else"), "default-team"),
        (_context(org_id="another-org"), "default-team"),
        (_context(team_id="another-team"), "default-team"),
        (_context(org_is_personal=None), "default-team"),
        (_context(team_is_default=None), "default-team"),
        # Without a team the team fact wouldn't change the answer, but a
        # context that didn't read it still isn't trusted.
        (_context(team_id=None, team_is_default=None), None),
    ],
    ids=[
        "another user",
        "another org",
        "another team",
        "no org fact",
        "no team fact",
        "no team fact, no team",
    ],
)
async def test_a_context_for_another_scope_or_without_the_facts_is_looked_up(
    rollout_boundary, context: RequestContext, team_id: str | None
):
    """The lookup decides, as it did before contexts carried the facts."""
    _, _, default = rollout_boundary

    await org_rollout.require_personal_scope_without_collaboration(
        "owner", "personal", team_id, context=context
    )

    default.assert_awaited_once_with("owner")


@pytest.mark.asyncio
async def test_disabled_boundary_fails_closed_without_canonical_org(rollout_boundary):
    _, _, default = rollout_boundary
    default.return_value = (None, None)
    with pytest.raises(HTTPException) as error:
        await org_rollout.require_personal_scope_without_collaboration(
            "owner", None, None
        )
    assert error.value.status_code == 403
