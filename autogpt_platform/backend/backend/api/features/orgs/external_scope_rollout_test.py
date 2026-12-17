"""Where an API key or OAuth token acts: where it was issued, as upstream's
organization-scoped credentials do, whatever the org rollout flag says. One
issued in no organization acts in its owner's personal default team."""

from datetime import UTC, datetime, timedelta
from unittest.mock import ANY, AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, HTTPException, Security
from httpx import ASGITransport, AsyncClient, Response
from prisma.enums import APIKeyPermission, APIKeyStatus

from backend.api import org_rollout
from backend.api.external import middleware
from backend.api.external.v2 import tenancy as v2_tenancy
from backend.api.features.orgs import db as org_db
from backend.data.auth.api_key import APIKeyInfo
from backend.data.auth.base import APIAuthorizationInfo
from backend.data.auth.oauth import OAuthAccessTokenInfo, OAuthApplicationInfo

PERSONAL = ("personal", "default-team")


@pytest.fixture
def default_team(mocker) -> AsyncMock:
    default = AsyncMock(return_value=PERSONAL)
    mocker.patch.object(org_rollout, "get_user_default_team", default)
    mocker.patch.object(org_db, "get_user_default_team", default)
    return default


@pytest.mark.asyncio
@pytest.mark.parametrize("credential_type", ["key", "oauth"])
@pytest.mark.parametrize(
    "enabled,org,team,acts_in",
    [
        (False, "shared", "shared-team", ("shared", "shared-team")),
        (False, "shared", None, ("shared", None)),
        (False, "personal", "default-team", PERSONAL),
        (False, "personal", None, PERSONAL),
        (False, None, None, PERSONAL),
        # The rollout gates the web app's explicit scopes, not credentials.
        (True, "shared", "shared-team", ("shared", "shared-team")),
        (True, None, None, PERSONAL),
    ],
)
async def test_external_auth_acts_where_the_credential_was_issued(
    credential_type, enabled, org, team, acts_in, monkeypatch, mocker, default_team
):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", str(enabled).lower())
    membership = mocker.patch.object(
        middleware, "holds_membership", AsyncMock(return_value=True)
    )
    principal, validation, headers = _credential(mocker, credential_type, org, team)
    before = principal.model_dump()

    response = await _get_resource(headers)

    assert response.status_code == 200, response.text
    assert response.json() == {"org": acts_in[0], "team": acts_in[1]}
    validation.assert_awaited_once()
    assert principal.model_dump() == before
    membership.assert_awaited_once_with("owner", *acts_in)
    default_team.assert_awaited_once_with("owner")


@pytest.mark.asyncio
@pytest.mark.parametrize("credential_type", ["key", "oauth"])
async def test_external_auth_refuses_a_credential_its_owner_left(
    credential_type, mocker, default_team
):
    mocker.patch.object(middleware, "holds_membership", AsyncMock(return_value=False))
    _, _, headers = _credential(mocker, credential_type, "shared", "shared-team")

    response = await _get_resource(headers)

    assert response.status_code == 403
    assert response.json()["detail"] == middleware.FORMER_MEMBER_DETAIL


@pytest.mark.asyncio
@pytest.mark.parametrize("credential_type", ["key", "oauth"])
async def test_external_auth_refuses_a_team_without_an_organization(
    credential_type, mocker, default_team
):
    mocker.patch.object(middleware, "holds_membership", AsyncMock(return_value=True))
    _, _, headers = _credential(mocker, credential_type, None, "default-team")

    response = await _get_resource(headers)

    assert response.status_code == 403
    assert "invalid workspace scope" in response.json()["detail"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "org,team,acts_in,owners_personal_scope",
    [
        (None, None, PERSONAL, True),
        ("personal", None, PERSONAL, True),
        (None, "default-team", PERSONAL, True),
        ("personal", "default-team", PERSONAL, True),
        # Pinned to another workspace of the personal org: it acts there and
        # keeps its row locks, as the web app's requests there keep theirs.
        ("personal", "other-team", ("personal", "other-team"), False),
        ("shared", None, ("shared", None), False),
        ("shared", "shared-team", ("shared", "shared-team"), False),
    ],
)
async def test_credential_scope_is_where_it_was_issued(
    org, team, acts_in, owners_personal_scope, default_team
):
    scope = await org_rollout.resolve_credential_scope("owner", org, team)

    assert (scope.organization_id, scope.team_id) == acts_in
    assert scope.in_owners_personal_scope is owners_personal_scope
    assert await org_rollout.credential_scope("owner", org, team) == acts_in


@pytest.mark.asyncio
async def test_credential_scope_refuses_a_team_without_an_organization(
    default_team,
):
    with pytest.raises(HTTPException) as refused:
        await org_rollout.credential_scope("owner", None, "another-team")

    assert refused.value.status_code == 403
    assert "invalid workspace scope" in refused.value.detail


@pytest.mark.asyncio
async def test_credential_scope_refuses_an_account_without_a_personal_org(
    default_team,
):
    default_team.return_value = (None, None)

    with pytest.raises(HTTPException) as refused:
        await org_rollout.credential_scope("owner", None, None)

    assert refused.value.status_code == 403
    assert "No organization context" in refused.value.detail


@pytest.mark.asyncio
async def test_invalid_api_key_stays_unauthorized_before_its_scope_is_read(mocker):
    validation = mocker.patch.object(
        middleware, "validate_api_key", AsyncMock(return_value=None)
    )
    scope = mocker.patch.object(middleware, "resolve_credential_scope", AsyncMock())

    response = await _get_resource({"X-API-Key": "invalid-key"})

    assert response.status_code == 401
    validation.assert_awaited_once_with("invalid-key", before_verify=ANY)
    assert callable(validation.await_args.kwargs["before_verify"])
    scope.assert_not_awaited()


@pytest.fixture
def v2_membership(mocker, default_team):
    """Every membership v2 checks is active, so only the scope decides."""
    membership = mocker.patch.object(v2_tenancy, "prisma")
    membership.orgmember.find_unique = AsyncMock(
        return_value=MagicMock(status="ACTIVE", Org=MagicMock(deletedAt=None))
    )
    return membership


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "enabled,org,team,header,acts_in",
    [
        (False, "shared", None, None, ("shared", None)),
        (False, "shared", "shared-team", None, ("shared", "shared-team")),
        (False, "shared", None, "shared-team", ("shared", "shared-team")),
        (False, "personal", None, "another-team", ("personal", "another-team")),
        (False, None, None, "default-team", PERSONAL),
        (False, "personal", None, None, PERSONAL),
        (False, None, None, None, PERSONAL),
        (True, "shared", "shared-team", None, ("shared", "shared-team")),
        (True, None, None, None, PERSONAL),
    ],
)
async def test_v2_tenant_is_where_the_credential_was_issued(
    enabled, org, team, header, acts_in, monkeypatch, v2_membership
):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", str(enabled).lower())
    v2_membership.teammember.find_unique = AsyncMock(
        return_value=MagicMock(
            status="ACTIVE", Team=MagicMock(orgId=acts_in[0], archivedAt=None)
        )
    )

    tenant = await v2_tenancy.resolve_tenant(
        _v2_credential(org, team), requested_team=header
    )

    assert (tenant.organization_id, tenant.team_id) == acts_in


@pytest.mark.asyncio
async def test_v2_mcp_credential_tenancy_acts_where_issued(v2_membership):
    """The MCP server resolves its tenant outside `resolve_tenant`."""
    shared, personal = [
        await v2_tenancy.resolve_credential_tenancy(_v2_credential(org, None))
        for org in ("shared", "personal")
    ]

    assert (shared.organization_id, shared.team_id) == ("shared", None)
    assert (personal.organization_id, personal.team_id) == PERSONAL


def _credential(
    mocker, credential_type: str, org: str | None, team: str | None
) -> tuple[APIAuthorizationInfo, AsyncMock, dict[str, str]]:
    """A verified key, or an OAuth token of an application, issued in this
    org and team, and the headers that present it."""
    now = datetime.now(UTC)
    if credential_type == "key":
        principal = APIKeyInfo(
            id="key",
            name="test",
            head="agpt_x",
            tail="tail",
            status=APIKeyStatus.ACTIVE,
            scopes=[APIKeyPermission.READ_GRAPH],
            created_at=now,
            user_id="owner",
            organization_id=org,
            team_id_restriction=team,
        )
        validation = mocker.patch.object(
            middleware, "validate_api_key", AsyncMock(return_value=principal)
        )
        return principal, validation, {"X-API-Key": "test-key"}
    principal = OAuthAccessTokenInfo(
        id="token",
        user_id="owner",
        scopes=[APIKeyPermission.READ_GRAPH],
        created_at=now,
        expires_at=now + timedelta(hours=1),
        application_id="app",
    )
    application = OAuthApplicationInfo(
        id="app",
        name="test",
        client_id="client",
        redirect_uris=[],
        grant_types=["authorization_code"],
        scopes=[APIKeyPermission.READ_GRAPH],
        owner_id="app-owner",
        is_active=True,
        created_at=now,
        updated_at=now,
        organization_id=org,
        team_id_restriction=team,
    )
    validation = mocker.patch.object(
        middleware,
        "validate_access_token",
        AsyncMock(return_value=(principal, application)),
    )
    return principal, validation, {"Authorization": "Bearer test-token"}


async def _get_resource(headers: dict[str, str]) -> Response:
    app = FastAPI()

    @app.get("/resource")
    async def resource(auth=Security(middleware.require_auth)):
        return {"org": auth.organization_id, "team": auth.team_id_restriction}

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        return await client.get("/resource", headers=headers)


def _v2_credential(org: str | None, team: str | None) -> APIAuthorizationInfo:
    return APIAuthorizationInfo(
        user_id="owner",
        scopes=[APIKeyPermission.READ_GRAPH],
        type="api_key",
        created_at=datetime.now(UTC),
        organization_id=org,
        team_id_restriction=team,
    )
