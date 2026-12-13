"""Which lookup a credential gets, what checking it costs, that a banned
owner's credential is refused, and, on v1, the tenant a credential is pinned to
and the live re-check of its principal before each action.

An API key is matched on its head and then hashed with Scrypt; an OAuth access
token is looked up by its digest. A bearer in the token format must never be
tried as a key: one old key headed like a token would otherwise make every
forged token cost a hash, ahead of every rate limit.

A closed account's key or token is refused with a 401: deletion revokes every
key and grant, but one minted while the account was closing, or by an admin
acting as the user afterwards, would otherwise keep working until the
account's data is erased.
"""

import contextlib
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import fastapi
import pytest
import pytest_asyncio
import pytest_mock
from autogpt_libs.api_key.keysmith import APIKeySmith
from autogpt_libs.auth import forget_account_state, remember_account_closed
from fastapi import HTTPException
from fastapi.params import Depends as DependsParameter
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient
from prisma.enums import APIKeyPermission, APIKeyStatus

from backend.api import org_rollout
from backend.api.external import middleware
from backend.api.external.auth_rate_limit import APIKeyValidationBudget
from backend.api.external.middleware import resolve_auth_info
from backend.data.auth.api_key import APIKeyInfo
from backend.data.auth.base import APIAuthorizationInfo
from backend.data.auth.oauth import (
    ACCESS_TOKEN_PREFIX,
    REFRESH_TOKEN_PREFIX,
    InvalidTokenError,
    OAuthAccessTokenInfo,
    OAuthApplicationInfo,
)
from backend.data.request_scopes import request_scope_record
from backend.util.settings import LiveLeaseMode

_NOW = datetime.now(UTC)


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def server():
    return None


@pytest.fixture
def allow_live_authorization_principal(mocker):
    @contextlib.asynccontextmanager
    async def allow(*_args, **_kwargs):
        yield

    mocker.patch.object(middleware, "_live_authorization_principal", new=allow)


async def resolve_permission_dependency(permission, auth):
    marker = cast(DependsParameter, middleware.require_permission(permission))
    assert marker.scope == "function"
    assert marker.dependency is not None
    dependency = marker.dependency(auth)
    result = await anext(dependency)
    await dependency.aclose()
    return result


def scoped_auth(permission: APIKeyPermission) -> APIAuthorizationInfo:
    return APIAuthorizationInfo(
        user_id="user-1",
        scopes=[permission],
        type="api_key",
        created_at=datetime.now(UTC),
        organization_id="org-1",
        team_id_restriction="team-1",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("permission", "access"),
    [
        (APIKeyPermission.READ_GRAPH, "view"),
        (APIKeyPermission.WRITE_GRAPH, "create"),
        (APIKeyPermission.EXECUTE_GRAPH, "execute"),
    ],
)
async def test_scoped_key_rechecks_live_resource_access(
    mocker,
    allow_live_authorization_principal,
    permission: APIKeyPermission,
    access: str,
) -> None:
    live_access = mocker.patch.object(
        middleware,
        "has_live_resource_access",
        new=AsyncMock(return_value=False),
    )

    with pytest.raises(HTTPException) as exc:
        await resolve_permission_dependency(permission, scoped_auth(permission))

    assert exc.value.status_code == 403
    live_access.assert_awaited_once_with(
        "user-1",
        "org-1",
        "team-1",
        access,
    )


@pytest.mark.asyncio
async def test_identity_key_does_not_require_resource_access(
    mocker, allow_live_authorization_principal
) -> None:
    live_access = mocker.patch.object(
        middleware,
        "has_live_resource_access",
        new=AsyncMock(),
    )
    auth = scoped_auth(APIKeyPermission.IDENTITY)

    assert await resolve_permission_dependency(APIKeyPermission.IDENTITY, auth) == auth
    live_access.assert_not_awaited()


def api_key_auth(*permissions: APIKeyPermission) -> APIKeyInfo:
    return APIKeyInfo(
        id="key-1",
        name="test",
        head="agpt_x",
        tail="tail",
        status=APIKeyStatus.ACTIVE,
        scopes=list(permissions),
        created_at=datetime.now(UTC),
        user_id="user-1",
        organization_id="org-1",
        team_id_restriction="team-1",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("revoked", [False, True])
async def test_a_personal_oauth_token_is_checked_with_one_read(
    mocker, set_live_leases, revoked: bool
) -> None:
    """Bound to its owner's own personal scope, under ``off``, a token and
    its application are read together, with no transaction and no row lock,
    and a revoked token is still refused."""
    set_live_leases(LiveLeaseMode.OFF)
    mocker.patch.object(
        middleware,
        "prisma",
        MagicMock(tx=MagicMock(side_effect=AssertionError("opened a transaction"))),
    )
    row = MagicMock(
        applicationId="app-1",
        userId="user-1",
        revokedAt=_NOW if revoked else None,
        expiresAt=_NOW + timedelta(hours=1),
        scopes=[APIKeyPermission.EXECUTE_GRAPH],
        Application=MagicMock(isActive=True, scopes=[APIKeyPermission.EXECUTE_GRAPH]),
    )
    delegate = MagicMock(find_unique=AsyncMock(return_value=row))
    mocker.patch.object(
        middleware.PrismaOAuthAccessToken, "prisma", return_value=delegate
    )
    token = _token("user-1").bound_to(
        "org-personal", "team-default", owners_personal_scope=True
    )

    with (
        pytest.raises(HTTPException, match="no longer active")
        if revoked
        else contextlib.nullcontext()
    ):
        async with middleware._live_authorization_principal(
            token, (APIKeyPermission.EXECUTE_GRAPH,)
        ):
            pass

    delegate.find_unique.assert_awaited_once_with(
        where={"id": "token-1"}, include={"Application": True}
    )


@pytest.mark.asyncio
async def test_api_key_principal_row_is_locked_through_action(mocker) -> None:
    tx = MagicMock()
    tx.query_raw = AsyncMock(return_value=[{"id": "key-1"}])
    transaction = MagicMock()
    transaction.__aenter__ = AsyncMock(return_value=tx)
    transaction.__aexit__ = AsyncMock(return_value=False)
    mocker.patch.object(
        middleware, "prisma", MagicMock(tx=MagicMock(return_value=transaction))
    )
    delegate = MagicMock(
        find_unique=AsyncMock(
            return_value=MagicMock(
                status=APIKeyStatus.ACTIVE,
                userId="user-1",
                permissions=[APIKeyPermission.READ_GRAPH],
            )
        )
    )
    mocker.patch.object(middleware.PrismaAPIKey, "prisma", return_value=delegate)

    # As in an External API request, which the app's `RequestScopesMiddleware`
    # runs inside its request record: a request's transaction sets no bound.
    with request_scope_record():
        async with middleware._live_authorization_principal(
            api_key_auth(APIKeyPermission.READ_GRAPH),
            (APIKeyPermission.READ_GRAPH,),
        ):
            transaction.__aexit__.assert_not_awaited()

    tx.query_raw.assert_awaited_once_with(
        'SELECT "id" FROM "APIKey" WHERE "id" = $1 FOR SHARE',
        "key-1",
    )
    transaction.__aexit__.assert_awaited_once()


@pytest.mark.asyncio
async def test_api_key_permission_downgrade_fails_after_lock(mocker) -> None:
    tx = MagicMock(query_raw=AsyncMock(return_value=[{"id": "key-1"}]))
    transaction = MagicMock()
    transaction.__aenter__ = AsyncMock(return_value=tx)
    transaction.__aexit__ = AsyncMock(return_value=False)
    mocker.patch.object(
        middleware, "prisma", MagicMock(tx=MagicMock(return_value=transaction))
    )
    delegate = MagicMock(
        find_unique=AsyncMock(
            return_value=MagicMock(
                status=APIKeyStatus.ACTIVE,
                userId="user-1",
                permissions=[],
            )
        )
    )
    mocker.patch.object(middleware.PrismaAPIKey, "prisma", return_value=delegate)

    with pytest.raises(HTTPException) as exc:
        async with middleware._live_authorization_principal(
            api_key_auth(APIKeyPermission.READ_GRAPH),
            (APIKeyPermission.READ_GRAPH,),
        ):
            pass

    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_long_action_releases_principal_lock_and_rechecks_before_return(mocker):
    tx = MagicMock(query_raw=AsyncMock(return_value=[{"id": "key-1"}]))
    transaction = MagicMock()
    transaction.__aenter__ = AsyncMock(return_value=tx)
    transaction.__aexit__ = AsyncMock(return_value=False)
    mocker.patch.object(
        middleware, "prisma", MagicMock(tx=MagicMock(return_value=transaction))
    )
    row = MagicMock(
        status=APIKeyStatus.ACTIVE,
        userId="user-1",
        permissions=[APIKeyPermission.EXECUTE_BLOCK],
    )
    delegate = MagicMock(find_unique=AsyncMock(return_value=row))
    mocker.patch.object(middleware.PrismaAPIKey, "prisma", return_value=delegate)
    with pytest.raises(HTTPException, match="no longer active"):
        async with middleware._live_authorization_principal(
            api_key_auth(APIKeyPermission.EXECUTE_BLOCK),
            (APIKeyPermission.EXECUTE_BLOCK,),
            hold_until_return=False,
        ):
            transaction.__aexit__.assert_awaited_once()
            row.status = APIKeyStatus.REVOKED
    assert delegate.find_unique.await_count == 2


@pytest.mark.asyncio
async def test_a_personal_keys_long_action_rechecks_it_before_return(
    mocker, set_live_leases
) -> None:
    """A route that lets the check go while it acts (`hold_until_return`
    False, as block execution does) reads a personal key again, with no lock
    and no transaction, once the action returns: one revoked during the
    action is refused."""
    set_live_leases(LiveLeaseMode.OFF)
    mocker.patch.object(
        middleware,
        "prisma",
        MagicMock(tx=MagicMock(side_effect=AssertionError("opened a transaction"))),
    )
    row = MagicMock(
        status=APIKeyStatus.ACTIVE,
        userId="user-1",
        permissions=[APIKeyPermission.EXECUTE_BLOCK],
    )
    delegate = MagicMock(find_unique=AsyncMock(return_value=row))
    mocker.patch.object(middleware.PrismaAPIKey, "prisma", return_value=delegate)
    key = api_key_auth(APIKeyPermission.EXECUTE_BLOCK).bound_to(
        "org-1", "team-1", owners_personal_scope=True
    )

    with pytest.raises(HTTPException, match="no longer active") as refused:
        async with middleware._live_authorization_principal(
            key, (APIKeyPermission.EXECUTE_BLOCK,), hold_until_return=False
        ):
            assert delegate.find_unique.await_count == 1
            row.status = APIKeyStatus.REVOKED

    assert refused.value.status_code == 401
    assert delegate.find_unique.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "moved_to",
    [{"organization_id": "org-team"}, {"team_id_restriction": "team-other"}],
    ids=["another organization", "another team"],
)
async def test_a_personal_credential_moved_to_another_scope_takes_its_row_lock(
    mocker, set_live_leases, moved_to: dict[str, str]
) -> None:
    """Binding marks a credential as in its owner's own personal scope only
    while it acts there: a copy moved to another organization or team is no
    longer marked, and its row is locked in the request's transaction."""
    set_live_leases(LiveLeaseMode.OFF)
    mocker.patch.object(
        middleware,
        "resolve_credential_scope",
        AsyncMock(
            return_value=org_rollout.CredentialScope(
                organization_id="org-1",
                team_id="team-1",
                in_owners_personal_scope=True,
            )
        ),
    )
    bound = await middleware._in_credential_scope(
        api_key_auth(APIKeyPermission.READ_GRAPH), "org-1", None
    )
    assert bound.in_owners_personal_scope

    moved = bound.model_copy(update=moved_to)

    assert not moved.in_owners_personal_scope
    tx = MagicMock(query_raw=AsyncMock(return_value=[{"id": "key-1"}]))
    transaction = MagicMock()
    transaction.__aenter__ = AsyncMock(return_value=tx)
    transaction.__aexit__ = AsyncMock(return_value=False)
    mocker.patch.object(
        middleware, "prisma", MagicMock(tx=MagicMock(return_value=transaction))
    )
    row = MagicMock(
        status=APIKeyStatus.ACTIVE,
        userId="user-1",
        permissions=[APIKeyPermission.READ_GRAPH],
    )
    mocker.patch.object(
        middleware.PrismaAPIKey,
        "prisma",
        return_value=MagicMock(find_unique=AsyncMock(return_value=row)),
    )

    with request_scope_record():
        async with middleware._live_authorization_principal(
            moved, (APIKeyPermission.READ_GRAPH,)
        ):
            pass

    tx.query_raw.assert_awaited_once_with(
        'SELECT "id" FROM "APIKey" WHERE "id" = $1 FOR SHARE', "key-1"
    )


@pytest.mark.asyncio
async def test_oauth_without_app_scope_uses_live_default_context(mocker) -> None:
    token = OAuthAccessTokenInfo(
        id="token-1",
        user_id="user-1",
        scopes=[APIKeyPermission.READ_GRAPH],
        created_at=datetime.now(UTC),
        expires_at=datetime.now(UTC),
        application_id="app-1",
    )
    application = OAuthApplicationInfo(
        id="app-1",
        name="App",
        client_id="client-1",
        redirect_uris=[],
        grant_types=[],
        scopes=[APIKeyPermission.READ_GRAPH],
        owner_id="owner-1",
        is_active=True,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    default_context = mocker.patch.object(
        org_rollout,
        "get_user_default_team",
        new=AsyncMock(return_value=("org-1", "team-1")),
    )

    scoped = await middleware._scope_oauth_token(token, application)

    assert scoped.organization_id == "org-1"
    assert scoped.team_id_restriction == "team-1"
    default_context.assert_awaited_once_with("user-1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "app_org, app_team, acts_in",
    [
        ("personal-org", None, ("personal-org", "default-team")),
        ("org-2", "team-2", ("org-2", "team-2")),
        ("org-2", None, ("org-2", None)),
    ],
    ids=["callers-personal-org", "team-of-an-org", "org-home"],
)
async def test_an_oauth_app_in_an_organization_acts_there(
    mocker, app_org: str, app_team: str | None, acts_in: tuple[str, str | None]
) -> None:
    """Whether the owner is still a member there is `require_auth`'s check."""
    token = OAuthAccessTokenInfo(
        id="token-1",
        user_id="user-1",
        scopes=[APIKeyPermission.READ_GRAPH],
        created_at=datetime.now(UTC),
        expires_at=datetime.now(UTC),
        application_id="app-1",
    )
    application = OAuthApplicationInfo(
        id="app-1",
        name="App",
        client_id="client-1",
        redirect_uris=[],
        grant_types=[],
        scopes=[APIKeyPermission.READ_GRAPH],
        owner_id="owner-1",
        is_active=True,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        organization_id=app_org,
        team_id_restriction=app_team,
    )
    mocker.patch.object(
        org_rollout,
        "get_user_default_team",
        new=AsyncMock(return_value=("personal-org", "default-team")),
    )

    scoped = await middleware._scope_oauth_token(token, application)

    assert (scoped.organization_id, scoped.team_id_restriction) == acts_in


EVERY_CREDENTIAL = pytest.mark.parametrize(
    "headers",
    [
        {"X-API-Key": "key"},
        # MCP clients can only send an API key this way.
        {"Authorization": "Bearer key"},
        {"Authorization": f"Bearer {ACCESS_TOKEN_PREFIX}token"},
    ],
    ids=["api-key", "api-key-as-bearer", "access-token"],
)


@pytest.fixture(autouse=True)
def fresh_membership_answers():
    """Membership answers are reused for a few seconds; no case sees another's."""
    middleware.holds_membership.cache_clear()
    yield
    middleware.holds_membership.cache_clear()


@pytest.mark.parametrize(
    "state, status",
    [("banned", 403), ("until_tomorrow", 403), ("lapsed", 200), ("unbanned", 200)],
)
@EVERY_CREDENTIAL
@pytest.mark.usefixtures("issued_credential_scope")
def test_a_credential_answers_by_its_owners_ban_state(
    mocker, auth_row, personal_default_team, state, status, headers
):
    user_id = auth_row(state)
    mocker.patch.object(middleware, "validate_api_key", return_value=_key(user_id))
    mocker.patch.object(
        middleware, "validate_access_token", return_value=(_token(user_id), None)
    )

    response = _client().get("/auth", headers=headers)

    assert response.status_code == status
    if status == 403:
        assert response.json()["detail"]["code"] == "account_banned"
    else:
        assert response.json() == {"user_id": user_id}


@pytest.mark.parametrize(
    "api_key, bearer",
    [
        ("agpt_header_key", "agpt_bearer_key"),
        ("agpt_header_key", "agpt_xt_token"),
        ("agpt_xt_header_key", "agpt_xt_token"),
    ],
)
@pytest.mark.parametrize("valid", [True, False])
@pytest.mark.usefixtures("issued_credential_scope")
def test_explicit_key_wins_for_admission_and_validation(mocker, api_key, bearer, valid):
    admit = mocker.patch.object(
        middleware, "enforce_api_key_validate_rate_limit", return_value=None
    )

    async def validate(value, *, before_verify):
        await before_verify()
        return _principal() if valid else None

    validate_key = mocker.patch.object(
        middleware, "validate_api_key", side_effect=validate
    )
    validate_token = mocker.patch.object(middleware, "validate_access_token")
    mocker.patch.object(middleware, "is_user_banned", return_value=False)
    refund = mocker.patch.object(middleware, "refund_api_key_validate_rate_limit")

    with _client() as client:
        response = client.get(
            "/auth", headers={"X-API-Key": api_key, "Authorization": f"Bearer {bearer}"}
        )

    assert response.status_code == (200 if valid else 401)
    assert admit.await_args.args[1] == api_key
    validate_key.assert_awaited_once()
    assert validate_key.await_args.args == (api_key,)
    validate_token.assert_not_awaited()
    if valid:
        refund.assert_awaited_once_with(None)
    else:
        refund.assert_not_awaited()


@pytest.fixture
def closed_owner(auth_row) -> Iterator[str]:
    """Closing an account bans its sign-in too; the closed answer wins."""
    user_id = auth_row("banned")
    remember_account_closed(user_id)
    yield user_id
    forget_account_state(user_id)


@EVERY_CREDENTIAL
def test_a_closed_accounts_credential_is_refused_as_closed(
    mocker, closed_owner, headers
):
    mocker.patch.object(middleware, "validate_api_key", return_value=_key(closed_owner))
    mocker.patch.object(
        middleware, "validate_access_token", return_value=(_token(closed_owner), None)
    )

    response = _client().get("/auth", headers=headers)

    assert response.status_code == 401
    assert response.json() == {"detail": "This account is closed."}


@pytest.mark.parametrize(
    "headers",
    [{"X-API-Key": "agpt_key"}, {"Authorization": "Bearer agpt_key"}],
    ids=["api-key", "api-key-as-bearer"],
)
def test_a_closed_accounts_key_keeps_its_validation_reservation(
    mocker, closed_owner, headers
):
    budget = APIKeyValidationBudget(head_key="budget")
    admit = mocker.patch.object(
        middleware, "enforce_api_key_validate_rate_limit", return_value=budget
    )

    async def validate(value, *, before_verify):
        await before_verify()
        return _key(closed_owner)

    mocker.patch.object(middleware, "validate_api_key", side_effect=validate)
    refund = mocker.patch.object(middleware, "refund_api_key_validate_rate_limit")

    response = _client().get("/auth", headers=headers)

    assert response.status_code == 401
    assert response.json() == {"detail": "This account is closed."}
    admit.assert_awaited_once()
    refund.assert_not_awaited()


@pytest.mark.parametrize(
    "organization_id, team_id, member, status",
    [
        ("org-1", None, True, 200),
        ("org-1", None, False, 403),
        ("org-1", "team-1", True, 200),
        ("org-1", "team-1", False, 403),
        (None, "team-1", True, 403),
    ],
    ids=[
        "org-member",
        "former-org-member",
        "team-member",
        "former-team-member",
        "team-without-org",
    ],
)
@EVERY_CREDENTIAL
@pytest.mark.usefixtures("issued_credential_scope")
def test_a_credential_issued_in_an_organization_needs_its_owner_still_in_it(
    mocker, headers, organization_id, team_id, member, status
):
    scope = {"organization_id": organization_id, "team_id_restriction": team_id}
    mocker.patch.object(
        middleware,
        "validate_api_key",
        return_value=_key("user-1").model_copy(update=scope),
    )
    mocker.patch.object(
        middleware,
        "validate_access_token",
        return_value=(_token("user-1").model_copy(update=scope), None),
    )
    is_member = mocker.patch.object(middleware, "is_active_member", return_value=member)

    response = _client().get("/auth", headers=headers)

    assert response.status_code == status
    if status == 403:
        assert response.json()["detail"] == middleware.FORMER_MEMBER_DETAIL
    if organization_id:
        is_member.assert_awaited_once_with("user-1", organization_id, team_id)
    else:
        is_member.assert_not_awaited()


@EVERY_CREDENTIAL
@pytest.mark.usefixtures("issued_credential_scope")
def test_a_credential_that_names_no_organization_reads_no_membership(mocker, headers):
    """Keys made before organizations act in the owner's personal one."""
    mocker.patch.object(middleware, "validate_api_key", return_value=_key("user-1"))
    mocker.patch.object(
        middleware, "validate_access_token", return_value=(_token("user-1"), None)
    )
    is_member = mocker.patch.object(middleware, "is_active_member", return_value=False)

    response = _client().get("/auth", headers=headers)

    assert response.status_code == 200
    is_member.assert_not_awaited()


@pytest.mark.usefixtures("issued_credential_scope")
def test_a_former_members_key_keeps_its_validation_reservation(mocker):
    budget = APIKeyValidationBudget(head_key="budget")
    mocker.patch.object(
        middleware, "enforce_api_key_validate_rate_limit", return_value=budget
    )

    async def validate(value, *, before_verify):
        await before_verify()
        return _key("user-1").model_copy(update={"organization_id": "org-1"})

    mocker.patch.object(middleware, "validate_api_key", side_effect=validate)
    mocker.patch.object(middleware, "is_active_member", return_value=False)
    refund = mocker.patch.object(middleware, "refund_api_key_validate_rate_limit")

    response = _client().get("/auth", headers={"X-API-Key": "agpt_key"})

    assert response.status_code == 403
    assert response.json()["detail"] == middleware.FORMER_MEMBER_DETAIL
    refund.assert_not_awaited()


def _bearer(token: str) -> HTTPAuthorizationCredentials:
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)


def _principal() -> APIAuthorizationInfo:
    return APIAuthorizationInfo(
        user_id="user-1", scopes=[], type="api_key", created_at=datetime.now(UTC)
    )


async def test_a_token_shaped_bearer_is_never_tried_as_an_api_key(
    mocker: pytest_mock.MockFixture,
) -> None:
    validate_key = mocker.patch(
        "backend.api.external.middleware.validate_api_key", new_callable=AsyncMock
    )
    mocker.patch(
        "backend.api.external.middleware.validate_access_token",
        new_callable=AsyncMock,
        side_effect=InvalidTokenError("not found"),
    )

    with pytest.raises(HTTPException) as rejected:
        await resolve_auth_info(api_key=None, bearer=_bearer("agpt_xt_forged"))

    assert rejected.value.status_code == 401
    validate_key.assert_not_awaited()


async def test_an_api_key_sent_as_a_bearer_still_authenticates(
    mocker: pytest_mock.MockFixture,
) -> None:
    """MCP clients can only send a key as a bearer."""
    principal = _principal()
    mocker.patch(
        "backend.api.external.middleware.validate_api_key",
        new_callable=AsyncMock,
        return_value=principal,
    )
    validate_token = mocker.patch(
        "backend.api.external.middleware.validate_access_token",
        new_callable=AsyncMock,
    )

    assert await resolve_auth_info(api_key=None, bearer=_bearer("agpt_key")) is (
        principal
    )
    validate_token.assert_not_awaited()


async def test_a_token_shaped_value_sent_as_an_api_key_is_tried_as_one(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The header says what it is; the v2 limiter counts it as a key too."""
    validate_key = mocker.patch(
        "backend.api.external.middleware.validate_api_key",
        new_callable=AsyncMock,
        return_value=None,
    )

    with pytest.raises(HTTPException):
        await resolve_auth_info(api_key="agpt_xt_value", bearer=None)

    validate_key.assert_awaited_once_with("agpt_xt_value")


def test_no_api_key_is_issued_with_an_oauth_token_prefix() -> None:
    assert ACCESS_TOKEN_PREFIX in APIKeySmith.RESERVED_PREFIXES
    assert REFRESH_TOKEN_PREFIX in APIKeySmith.RESERVED_PREFIXES


@pytest.fixture
def issued_credential_scope(mocker):
    async def same_scope(auth, *args):
        return auth

    mocker.patch.object(middleware, "_scope_api_key", side_effect=same_scope)
    mocker.patch.object(middleware, "_scope_oauth_token", side_effect=same_scope)


def _client() -> TestClient:
    app = fastapi.FastAPI()

    @app.get("/auth")
    async def by_auth(auth=fastapi.Security(middleware.require_auth)):
        return {"user_id": auth.user_id}

    return TestClient(app)


def _key(user_id: str) -> APIKeyInfo:
    return APIKeyInfo(
        id="key-1",
        name="Key",
        head="agpt_",
        tail="abcd",
        status=APIKeyStatus.ACTIVE,
        user_id=user_id,
        scopes=[APIKeyPermission.EXECUTE_GRAPH],
        created_at=_NOW,
    )


def _token(user_id: str) -> OAuthAccessTokenInfo:
    return OAuthAccessTokenInfo(
        id="token-1",
        user_id=user_id,
        scopes=[APIKeyPermission.EXECUTE_GRAPH],
        created_at=_NOW,
        expires_at=_NOW + timedelta(hours=1),
        application_id="app-1",
    )


@pytest.fixture
def personal_default_team(mocker):
    """v1 pins a credential minted before organizations to this tenant."""
    return mocker.patch.object(
        org_rollout,
        "get_user_default_team",
        AsyncMock(return_value=("personal-org", "default-team")),
    )
