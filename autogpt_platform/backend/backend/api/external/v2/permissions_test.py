"""
Tests for what a v2 credential is allowed to reach.

Least privilege is the point: a key granted one scope must not be a way to read
data, spend platform money, or destroy platform state that its scopes never
mentioned. Each test here pins one such hole shut.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional
from unittest import mock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock
from autogpt_libs.auth import forget_account_state, remember_account_closed
from prisma.enums import APIKeyPermission, ContentType
from pydantic import SecretStr

from backend.api.external.v2.errors import add_v2_exception_handlers
from backend.api.external.v2.models import SearchContentType
from backend.api.external.v2.pagination import PageRequest
from backend.api.external.v2.tenancy import TenantContext, require_auth
from backend.api.org_rollout import CredentialScope
from backend.data.auth.base import APIAuthorizationInfo
from backend.data.auth.oauth import ACCESS_TOKEN_PREFIX
from backend.data.model import APIKeyCredentials, is_sdk_default
from backend.integrations.credentials_store import SYSTEM_CREDENTIAL_IDS
from backend.integrations.providers import ProviderName
from backend.util.exceptions import NeedConfirmation

USER_ID = "user-1"
ORG_ID = "org-1"


# ============================================================================
# Search: a private content type costs the scope that guards it elsewhere
# ============================================================================


@pytest.mark.parametrize(
    "content_type,scope",
    [
        (SearchContentType.LIBRARY_AGENT, APIKeyPermission.READ_LIBRARY),
        (SearchContentType.WORKSPACE_FILE, APIKeyPermission.READ_FILES),
    ],
)
async def test_searching_private_content_without_its_scope_is_refused(
    mocker: pytest_mock.MockFixture,
    content_type: SearchContentType,
    scope: APIKeyPermission,
) -> None:
    """A zero-scope key asked for these and got the caller's own rows back."""
    hybrid = _mock_hybrid_search(mocker)

    with pytest.raises(fastapi.HTTPException) as raised:
        await search_with(mocker, [content_type], scopes=[])

    assert raised.value.status_code == 403
    assert scope.value in str(raised.value.detail)
    hybrid.assert_not_awaited()


@pytest.mark.parametrize(
    "content_type,scope",
    [
        (SearchContentType.LIBRARY_AGENT, APIKeyPermission.READ_LIBRARY),
        (SearchContentType.WORKSPACE_FILE, APIKeyPermission.READ_FILES),
    ],
)
async def test_searching_private_content_with_its_scope_is_allowed(
    mocker: pytest_mock.MockFixture,
    content_type: SearchContentType,
    scope: APIKeyPermission,
) -> None:
    hybrid = _mock_hybrid_search(mocker)

    await search_with(mocker, [content_type], scopes=[scope])

    assert hybrid.await_args.kwargs["content_types"] == [
        ContentType(content_type.value)
    ]


async def test_search_without_content_types_asks_only_for_public_ones(
    mocker: pytest_mock.MockFixture,
) -> None:
    """v2 names the default rather than inheriting whatever the engine picks."""
    hybrid = _mock_hybrid_search(mocker)

    await search_with(mocker, None, scopes=[])

    assert hybrid.await_args.kwargs["content_types"] == [
        ContentType.STORE_AGENT,
        ContentType.BLOCK,
        ContentType.INTEGRATION,
        ContentType.DOCUMENTATION,
    ]


def test_chat_sessions_are_not_a_searchable_content_type() -> None:
    """No v2 scope covers chat, so the parameter cannot name it at all."""
    assert "CHAT_SESSION" in {t.value for t in ContentType}
    assert "CHAT_SESSION" not in {t.value for t in SearchContentType}


@pytest.mark.parametrize("content_type", list(SearchContentType))
async def test_search_results_carry_their_content_type(
    mocker: pytest_mock.MockFixture, content_type: SearchContentType
) -> None:
    hybrid = _mock_hybrid_search(mocker)
    hybrid.return_value = ([_search_row(content_type.value)], 1)

    page = await search_with(mocker, [content_type], scopes=list(APIKeyPermission))

    assert [r.content_type for r in page.items] == [content_type]
    assert page.items[0].content_id == "id-1"


async def test_a_result_outside_the_v2_types_fails_rather_than_leaking(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The engine is only asked for v2 types; a chat session it returns anyway
    is a server fault, never a row handed to the caller."""
    hybrid = _mock_hybrid_search(mocker)
    hybrid.return_value = ([_search_row("CHAT_SESSION")], 1)

    with pytest.raises(ValueError):
        await search_with(mocker, None, scopes=list(APIKeyPermission))


# ============================================================================
# Sharing: both directions cost the same scopes
# ============================================================================


def test_share_and_unshare_require_the_same_permissions() -> None:
    """Unsharing needed only SHARE_RUN while sharing needed READ_RUN as well."""
    assert _published_scopes("/runs/{run_id}/share", "post") == _published_scopes(
        "/runs/{run_id}/share", "delete"
    )
    assert _published_scopes("/runs/{run_id}/share", "delete") == {
        "READ_RUN",
        "SHARE_RUN",
    }


# ============================================================================
# Credentials: the platform's own credentials are not the caller's to delete
# ============================================================================


async def test_deleting_a_system_credential_is_refused(
    mocker: pytest_mock.MockFixture,
) -> None:
    """`delete_creds_by_id` raises ValueError on these, which v2 reported as a
    400 blaming the caller. The internal route answers 403."""
    from .integrations.credentials import delete_credential

    system_id = sorted(SYSTEM_CREDENTIAL_IDS)[0]
    deleter = _mock_creds_store(mocker, _credential(system_id))

    with pytest.raises(fastapi.HTTPException) as raised:
        await delete_credential(credential_id=system_id, auth=_tenant())

    assert raised.value.status_code == 403
    deleter.assert_not_awaited()


async def test_deleting_a_managed_credential_is_refused(
    mocker: pytest_mock.MockFixture,
) -> None:
    from .integrations.credentials import delete_credential

    deleter = _mock_creds_store(mocker, _credential("managed-1", is_managed=True))

    with pytest.raises(fastapi.HTTPException) as raised:
        await delete_credential(credential_id="managed-1", auth=_tenant())

    assert raised.value.status_code == 403
    deleter.assert_not_awaited()


async def test_deleting_an_sdk_default_credential_is_not_found(
    mocker: pytest_mock.MockFixture,
) -> None:
    from .integrations.credentials import delete_credential

    cred_id = "openai-default"
    assert is_sdk_default(cred_id)
    deleter = _mock_creds_store(mocker, _credential(cred_id))

    with pytest.raises(fastapi.HTTPException) as raised:
        await delete_credential(credential_id=cred_id, auth=_tenant())

    assert raised.value.status_code == 404
    deleter.assert_not_awaited()


@pytest.mark.parametrize("team", [None, "team-1"])
async def test_deleting_an_ordinary_credential_still_works(
    mocker: pytest_mock.MockFixture, team: str | None
) -> None:
    """The guards above must not have closed the endpoint's actual job. A key
    limited to a team says so, and stops no trigger elsewhere."""
    from .integrations.credentials import delete_credential

    credential = _credential("mine-1")
    deleter = _mock_creds_store(mocker, credential)

    auth = _tenant().model_copy(update={"team_id_restriction": team})
    await delete_credential(credential_id="mine-1", auth=auth)

    # The internal route's deletion: webhooks torn down first, OAuth revoked.
    deleter.assert_awaited_once_with(
        USER_ID,
        credential,
        ProviderName(credential.provider),
        force=False,
        only_team=team,
    )


async def test_a_credential_a_trigger_still_uses_needs_force(
    mocker: pytest_mock.MockFixture,
) -> None:
    from .integrations.credentials import delete_credential

    deleter = _mock_creds_store(mocker, _credential("mine-1"))
    deleter.side_effect = NeedConfirmation("A webhook is still in use")

    with pytest.raises(fastapi.HTTPException) as raised:
        await delete_credential(credential_id="mine-1", auth=_tenant())

    assert raised.value.status_code == 409
    assert "force=true" in raised.value.detail


def test_credential_listing_says_which_credentials_are_the_platform_s() -> None:
    """Without this, managed and user credentials are indistinguishable."""
    from .models import CredentialInfo

    assert CredentialInfo.from_internal(_credential("a", is_managed=True)).is_managed
    assert not CredentialInfo.from_internal(_credential("b")).is_managed


# ============================================================================
# Auth: verified once per request, and the limiter never blocks on its own bugs
# ============================================================================


async def test_a_request_verifies_its_credential_once() -> None:
    """The limiter and the route both resolve the caller; an API key costs a
    Scrypt hash to verify, and it was paid twice per request."""
    calls = _resolve_calls()

    with mock.patch("backend.api.external.middleware.validate_api_key", new=calls):
        response = _client().get("/probe", headers={"X-API-Key": "k"})

    assert response.status_code == 200, response.text
    assert calls.count == 1


async def test_a_transient_auth_failure_in_the_limiter_does_not_fail_the_request() -> (
    None
):
    """The limiter caught only HTTPException around auth resolution, so any
    other error propagated out of it and the route never ran — a blip in the
    credential store 500'd a request the route itself could have served."""
    calls = _resolve_calls(fail_first=True)

    with mock.patch("backend.api.external.middleware.validate_api_key", new=calls):
        response = _client().get("/probe", headers={"X-API-Key": "k"})

    assert response.status_code == 200, response.text
    assert calls.count == 2


@pytest.mark.parametrize(
    "headers",
    [
        {"X-API-Key": "k"},
        {"Authorization": "Bearer k"},
        {"Authorization": f"Bearer {ACCESS_TOKEN_PREFIX}t"},
    ],
    ids=["api-key", "api-key-as-bearer", "access-token"],
)
@pytest.mark.parametrize("state, status", [("banned", 403), ("unbanned", 200)])
def test_a_banned_owners_credential_reaches_no_v2_route(
    auth_row, headers: dict[str, str], state: str, status: int
) -> None:
    owner = _owner(auth_row(state))

    with (
        mock.patch(
            "backend.api.external.middleware.validate_api_key",
            new=mock.AsyncMock(return_value=owner),
        ),
        mock.patch(
            "backend.api.external.middleware.validate_access_token",
            new=mock.AsyncMock(return_value=(owner, None)),
        ),
    ):
        response = _client().get("/probe", headers=headers)

    assert response.status_code == status, response.text
    if status == 403:
        assert response.json()["error"]["details"]["code"] == "account_banned"


@pytest.mark.parametrize(
    "headers",
    [
        {"X-API-Key": "k"},
        {"Authorization": "Bearer k"},
        {"Authorization": f"Bearer {ACCESS_TOKEN_PREFIX}t"},
    ],
    ids=["api-key", "api-key-as-bearer", "access-token"],
)
def test_a_closed_accounts_credential_reaches_no_v2_route(
    auth_row, headers: dict[str, str]
) -> None:
    owner = _owner(auth_row("banned"))
    remember_account_closed(owner.user_id)

    try:
        with (
            mock.patch(
                "backend.api.external.middleware.validate_api_key",
                new=mock.AsyncMock(return_value=owner),
            ),
            mock.patch(
                "backend.api.external.middleware.validate_access_token",
                new=mock.AsyncMock(return_value=(owner, None)),
            ),
        ):
            response = _client().get("/probe", headers=headers)
    finally:
        forget_account_state(owner.user_id)

    assert response.status_code == 401, response.text
    assert response.json()["error"]["message"] == "This account is closed."


# ---------------------------------------------------------------------------


def _owner(user_id: str) -> APIAuthorizationInfo:
    return APIAuthorizationInfo(
        user_id=user_id,
        scopes=list(APIKeyPermission),
        type="api_key",
        created_at=datetime.now(tz=timezone.utc),
        organization_id=ORG_ID,
    )


def _tenant(scopes: Optional[list[APIKeyPermission]] = None) -> TenantContext:
    return TenantContext(
        user_id=USER_ID,
        scopes=list(APIKeyPermission) if scopes is None else scopes,
        type="api_key",
        organization_id=ORG_ID,
    )


def _page() -> PageRequest:
    return PageRequest(limit=20, page=1, cursor=None)


def _mock_hybrid_search(mocker: pytest_mock.MockFixture):
    return mocker.patch(
        "backend.api.external.v2.search.unified_hybrid_search",
        new_callable=mock.AsyncMock,
        return_value=([], 0),
    )


def _search_row(content_type: str) -> dict:
    return {
        "content_type": content_type,
        "content_id": "id-1",
        "searchable_text": "text",
        "metadata": {},
        "updated_at": datetime.now(tz=timezone.utc),
        "combined_score": 0.5,
    }


async def search_with(
    mocker: pytest_mock.MockFixture,
    content_types: Optional[list[SearchContentType]],
    scopes: list[APIKeyPermission],
):
    from .search import search

    mocker.patch(
        "backend.api.external.v2.search.search_limiter.check",
        new_callable=mock.AsyncMock,
        return_value=None,
    )
    # Every library agent and file a row names is the caller's, in this
    # organization.
    mocker.patch(
        "backend.api.external.v2.search.library_db.get_library_agent_scopes",
        new_callable=mock.AsyncMock,
        side_effect=lambda _user, ids: {i: (ORG_ID, None) for i in ids},
    )
    mocker.patch(
        "backend.api.external.v2.search.get_workspace_file_scopes",
        new_callable=mock.AsyncMock,
        side_effect=lambda _user, ids: {i: (ORG_ID, None) for i in ids},
    )
    return await search(
        response=fastapi.Response(),
        query="q",
        content_types=content_types,
        category=None,
        page=_page(),
        auth=_tenant(scopes=scopes),
    )


def _published_scopes(path: str, method: str) -> set[str]:
    """The scopes the OpenAPI document tells a caller the endpoint needs."""
    from .app import v2_app

    operation = v2_app.openapi()["paths"][path][method]
    return {
        scope
        for requirement in operation["security"]
        for scopes in requirement.values()
        for scope in scopes
    }


def _credential(cred_id: str, is_managed: bool = False) -> APIKeyCredentials:
    return APIKeyCredentials(
        id=cred_id,
        provider="openai",
        title="t",
        api_key=SecretStr("secret"),
        is_managed=is_managed,
    )


def _mock_creds_store(mocker: pytest_mock.MockFixture, credential: APIKeyCredentials):
    """Returns the shared deletion the route hands an allowed delete to. The
    route's live check of the caller's role lets it through
    (`api/request_path/v2_credential_scope_test.py` runs it for real)."""

    @asynccontextmanager
    async def allowed(*_args, **_kwargs) -> AsyncIterator[bool]:
        yield True

    mocker.patch(
        "backend.api.external.v2.integrations.credentials"
        ".live_resource_permission_barrier",
        allowed,
    )
    mocker.patch(
        "backend.api.external.v2.integrations.credentials.creds_manager.store"
        ".get_creds_by_id",
        new_callable=mock.AsyncMock,
        return_value=credential,
    )
    return mocker.patch(
        "backend.api.external.v2.integrations.credentials"
        ".delete_and_revoke_credentials",
        new_callable=mock.AsyncMock,
    )


def _resolve_calls(fail_first: bool = False):
    """An API-key validator that counts how often the request verified the key."""

    async def validate(key: str) -> APIAuthorizationInfo:
        validate.count += 1
        if fail_first and validate.count == 1:
            raise RuntimeError("credential store is briefly unreachable")
        return APIAuthorizationInfo(
            user_id=USER_ID,
            scopes=list(APIKeyPermission),
            type="api_key",
            created_at=datetime.now(tz=timezone.utc),
            organization_id=ORG_ID,
        )

    validate.count = 0
    return validate


def _client() -> fastapi.testclient.TestClient:
    """A one-route v2-shaped app: the real middleware over the real dependency."""
    from .global_rate_limit import GlobalRateLimitMiddleware

    app = fastapi.FastAPI()

    @app.get("/probe")
    async def probe(auth: TenantContext = fastapi.Security(require_auth)) -> str:
        return auth.user_id

    app.add_middleware(GlobalRateLimitMiddleware)
    add_v2_exception_handlers(app)
    return fastapi.testclient.TestClient(app, raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def _offline(mocker: pytest_mock.MockFixture) -> None:
    """No test here is about Redis or the org tables."""
    mocker.patch(
        "backend.api.utils.rate_limit.RateLimiter.check",
        new_callable=mock.AsyncMock,
        return_value=None,
    )
    mocker.patch(
        "backend.api.utils.rate_limit.RateLimiter.exhausted",
        new_callable=mock.AsyncMock,
        return_value=False,
    )
    mocker.patch(
        "backend.api.external.v2.tenancy.resolve_credential_scope_of",
        new_callable=mock.AsyncMock,
        return_value=CredentialScope(
            organization_id=ORG_ID, team_id=None, in_owners_personal_scope=False
        ),
    )
