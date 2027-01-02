"""External v1 credential creation rejects blank secrets (#15727) and past
API key expiries (#16234)."""

import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, Mock

import fastapi
import fastapi.testclient
import pytest
from prisma.enums import APIKeyPermission
from pydantic import SecretStr

import backend.api.external.v1.integrations as integrations_mod
from backend.api.external import middleware
from backend.api.external.middleware import require_auth
from backend.api.external.v1.integrations import integrations_router
from backend.data.auth.base import APIAuthorizationInfo
from backend.data.model import HostScopedCredentials, OAuth2Credentials, OAuthState
from backend.integrations.oauth.server_scoped import (
    SERVER_METADATA_KEY,
    ServerScopedOAuthHandler,
)
from backend.util.posthog_test_helpers import sent_properties

app = fastapi.FastAPI()
app.include_router(integrations_router)
client = fastapi.testclient.TestClient(app)


@pytest.fixture(autouse=True)
def setup_auth():
    # require_auth binds every key to an organization and team: its owner's
    # personal organization and default team when the key names none.
    async def fake_require_auth() -> APIAuthorizationInfo:
        return APIAuthorizationInfo(
            user_id="test-user",
            scopes=list(APIKeyPermission),
            type="api_key",
            created_at=datetime.now(timezone.utc),
            organization_id="test-org",
            team_id_restriction="test-team",
        )

    app.dependency_overrides[require_auth] = fake_require_auth
    yield
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def live_access_holds(monkeypatch: pytest.MonkeyPatch):
    """The key's permissions and its owner's right to manage credentials are
    re-read live from the database, which these tests have none of. The
    TestClient's own event loop must never reach the session's Prisma client."""

    @asynccontextmanager
    async def allow(*_args, **_kwargs):
        yield True

    monkeypatch.setattr(middleware, "_live_authorization_principal", allow)
    monkeypatch.setattr(
        middleware, "has_live_resource_permission", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(integrations_mod, "live_resource_permission_barrier", allow)


@pytest.fixture
def create(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(integrations_mod.creds_manager, "create", mock)
    return mock


@pytest.mark.parametrize(
    "secret, detail",
    [
        ({"type": "api_key", "api_key": "   "}, "API key must not be empty"),
        (
            {"type": "user_password", "username": " ", "password": "hunter2-pw"},
            "Username must not be empty",
        ),
    ],
)
def test_blank_secret_rejected(create: AsyncMock, secret: dict, detail: str):
    # credential_input_test.py covers each rule; this checks the route
    # applies them before storing, and quotes no secret back.
    resp = client.post(
        "/integrations/openai/credentials", json={"title": "K", **secret}
    )

    assert resp.status_code == 422
    assert resp.json()["detail"] == detail
    assert "hunter2-pw" not in resp.text
    create.assert_not_called()


def test_host_scoped_stripped(create: AsyncMock):
    resp = client.post(
        "/integrations/http/credentials",
        json={
            "type": "host_scoped",
            "title": "H",
            "host": " api.example.com ",
            "headers": {"Authorization": " Bearer x "},
        },
    )

    assert resp.status_code == 201
    stored = create.await_args.args[1]
    assert isinstance(stored, HostScopedCredentials)
    assert stored.host == "api.example.com"
    assert stored.get_headers_dict() == {"Authorization": "Bearer x"}


def test_past_api_key_expiry_rejected(create: AsyncMock):
    resp = client.post(
        "/integrations/openai/credentials",
        json={
            "type": "api_key",
            "title": "K",
            "api_key": "sk-x",
            "expires_at": int(time.time()) - 60,
        },
    )

    assert resp.status_code == 422
    assert resp.json()["detail"] == "Expiry must be in the future"
    create.assert_not_called()


@pytest.mark.parametrize("offset", [86400, None], ids=["future", "none"])
def test_future_or_no_api_key_expiry_stored(create: AsyncMock, offset: int | None):
    expires_at = None if offset is None else int(time.time()) + offset
    resp = client.post(
        "/integrations/openai/credentials",
        json={
            "type": "api_key",
            "title": "K",
            "api_key": "sk-x",
            "expires_at": expires_at,
        },
    )

    assert resp.status_code == 201
    assert create.await_args.args[1].expires_at == expires_at


def test_created_credential_is_reported(create: AsyncMock, posthog_capture: Mock):
    resp = client.post(
        "/integrations/openai/credentials",
        json={"type": "api_key", "title": "K", "api_key": "sk-x"},
    )

    assert resp.status_code == 201
    (connected,) = sent_properties(posthog_capture, "integration_connected")
    assert connected["provider"] == "openai"
    assert connected["credential_type"] == "api_key"
    assert connected["method"] == "manual"
    assert connected["surface"] == "api"


def test_completed_oauth_is_reported(
    create: AsyncMock, posthog_capture: Mock, monkeypatch: pytest.MonkeyPatch
):
    state = OAuthState(
        token="state-1",
        provider="github",
        expires_at=9999999999,
        scopes=["repo"],
        callback_url="https://app.example/callback",
        organization_id="test-org",
    )
    monkeypatch.setattr(
        integrations_mod.creds_manager.store,
        "verify_state_token",
        AsyncMock(return_value=state),
    )
    handler = MagicMock()
    handler.handle_default_scopes = lambda scopes: scopes
    handler.exchange_code_for_tokens = AsyncMock(
        return_value=OAuth2Credentials(
            provider="github",
            title=None,
            access_token=SecretStr("gho-token"),
            scopes=["repo"],
        )
    )
    monkeypatch.setattr(
        integrations_mod, "_get_oauth_handler_for_external", lambda *_: handler
    )

    resp = client.post(
        "/integrations/github/oauth/complete",
        json={"code": "code-1", "state_token": "state-1"},
    )

    assert resp.status_code == 200, resp.text
    (connected,) = sent_properties(posthog_capture, "integration_connected")
    assert connected["provider"] == "github"
    assert connected["credential_type"] == "oauth2"
    assert connected["method"] == "oauth"
    assert connected["surface"] == "api"


class _AccountHandler(ServerScopedOAuthHandler):
    """A provider with one server per account, at <name>.example.test."""

    PROVIDER_NAME = "zendesk"

    def __init__(self):
        self.client_id, self.client_secret, self.redirect_uri = "id", "s", "cb"

    @classmethod
    def parse_server(cls, server: str) -> str:
        name = server.strip().lower().removesuffix(".example.test")
        if not name.isalnum():
            raise ValueError("Enter your account's name, like yourcompany")
        return f"{name}.example.test"

    def get_login_url(self, scopes, state, code_challenge):
        return f"https://{self.bound_server()}/authorize?state={state}"

    async def exchange_code_for_tokens(self, code, scopes, code_verifier):
        return OAuth2Credentials(
            provider="zendesk",
            title=None,
            access_token=SecretStr("token"),
            scopes=scopes,
            username=f"agent ({self.bound_server()})",
        )

    async def _refresh_tokens(self, credentials):
        return credentials

    async def revoke_tokens(self, credentials):
        return False


def _initiate(monkeypatch: pytest.MonkeyPatch, body: dict):
    store = AsyncMock(return_value=("state-1", "pkce"))
    monkeypatch.setattr(integrations_mod, "validate_callback_url", lambda _: True)
    monkeypatch.setattr(
        integrations_mod,
        "_get_oauth_handler_for_external",
        lambda *_: _AccountHandler(),
    )
    monkeypatch.setattr(
        integrations_mod.creds_manager.store, "store_state_token", store
    )
    response = client.post(
        "/integrations/zendesk/oauth/initiate",
        json={"callback_url": "https://app.example/cb", **body},
    )
    return response, store


def test_an_external_sign_in_starts_on_the_named_server(monkeypatch):
    response, store = _initiate(monkeypatch, {"server": "Acme"})

    assert response.status_code == 200, response.text
    assert response.json()["login_url"].startswith("https://acme.example.test/")
    assert store.await_args.kwargs["server"] == "acme.example.test"


@pytest.mark.parametrize("body", [{}, {"server": "evil.com/x"}], ids=["none", "bad"])
def test_an_external_sign_in_needs_a_valid_server(monkeypatch, body):
    response, store = _initiate(monkeypatch, body)

    assert response.status_code == 400
    assert "Enter your account's name" in response.json()["detail"]
    store.assert_not_awaited()


def test_an_external_sign_in_completes_on_the_states_server(
    create: AsyncMock, monkeypatch: pytest.MonkeyPatch
):
    state = OAuthState(
        token="state-1",
        provider="zendesk",
        expires_at=9999999999,
        scopes=["read"],
        callback_url="https://app.example/cb",
        server="acme.example.test",
        # Started with the key's organization, where it completes.
        organization_id="test-org",
    )
    monkeypatch.setattr(
        integrations_mod.creds_manager.store,
        "verify_state_token",
        AsyncMock(return_value=state),
    )
    monkeypatch.setattr(
        integrations_mod,
        "_get_oauth_handler_for_external",
        lambda *_: _AccountHandler(),
    )

    resp = client.post(
        "/integrations/zendesk/oauth/complete",
        json={"code": "code-1", "state_token": "state-1"},
    )

    assert resp.status_code == 200, resp.text
    stored = create.await_args.args[1]
    assert stored.metadata[SERVER_METADATA_KEY] == "acme.example.test"
    assert resp.json()["username"] == "agent (acme.example.test)"


def test_disallowed_callback_detail_is_a_string():
    resp = client.post(
        "/integrations/github/oauth/initiate",
        json={"callback_url": "https://evil.example/cb"},
    )

    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert isinstance(detail, str)
    assert "Callback URL origin is not allowed" in detail
