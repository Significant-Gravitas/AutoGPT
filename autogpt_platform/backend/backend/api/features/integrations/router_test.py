"""Tests for credentials API security: no secret leakage, SDK defaults filtered."""

import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import fastapi
import fastapi.testclient
import httpx
import pytest
from pydantic import SecretStr

from backend.api.external.v1 import integrations as external_integrations
from backend.api.features.integrations.router import (
    _get_provider_oauth_handler,
    _upgrade_existing_credential,
    router,
)
from backend.api.features.integrations.router import settings as router_settings
from backend.data.integrations import Webhook
from backend.data.model import (
    APIKeyCredentials,
    HostScopedCredentials,
    OAuth2Credentials,
    UserPasswordCredentials,
)
from backend.integrations.managed_providers.ayrshare import (
    AyrshareNotConfiguredError,
    AyrshareProvisioningError,
)
from backend.integrations.oauth import stripe_link_hosted
from backend.integrations.oauth.stripe_link import DEVICE_GRANT_METADATA
from backend.integrations.oauth.stripe_link_hosted import StripeLinkHostedOAuthHandler
from backend.integrations.providers import ProviderName
from backend.util.exceptions import NotFoundError

app = fastapi.FastAPI()
app.include_router(router)


@app.exception_handler(NotFoundError)
async def _not_found_handler(
    request: fastapi.Request, exc: NotFoundError
) -> fastapi.responses.JSONResponse:
    """Mirror the production NotFoundError → 404 mapping from the REST app."""
    return fastapi.responses.JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(ValueError)
async def _value_error_handler(
    request: fastapi.Request, exc: ValueError
) -> fastapi.responses.JSONResponse:
    """Mirror the production ValueError → 400 mapping from the REST app."""
    return fastapi.responses.JSONResponse(status_code=400, content={"detail": str(exc)})


client = fastapi.testclient.TestClient(app)

TEST_USER_ID = "test-user-id"
# The id the mock_jwt_user fixture authenticates as, i.e. what the endpoints
# must scope every store operation to.
JWT_USER_ID = "3e53486c-cf57-477e-ba2a-cb02dc828e1a"


def _make_webhook(
    webhook_id: str = "wh-123",
    user_id: str = TEST_USER_ID,
    provider: str = "github",
    credentials_id: str = "cred-456",
) -> Webhook:
    return Webhook(
        id=webhook_id,
        user_id=user_id,
        provider=ProviderName(provider),
        credentials_id=credentials_id,
        webhook_type="repo",
        resource="owner/repo",
        events=["push"],
        config={},
        secret="whsecret",
        provider_webhook_id="provider-wh-1",
    )


def _make_api_key_cred(cred_id: str = "cred-123", provider: str = "openai"):
    return APIKeyCredentials(
        id=cred_id,
        provider=provider,
        title="My API Key",
        api_key=SecretStr("sk-secret-key-value"),
    )


def _make_oauth2_cred(cred_id: str = "cred-456", provider: str = "github"):
    return OAuth2Credentials(
        id=cred_id,
        provider=provider,
        title="My OAuth",
        access_token=SecretStr("ghp_secret_token"),
        refresh_token=SecretStr("ghp_refresh_secret"),
        scopes=["repo", "user"],
        username="testuser",
    )


def _make_user_password_cred(cred_id: str = "cred-789", provider: str = "openai"):
    return UserPasswordCredentials(
        id=cred_id,
        provider=provider,
        title="My Login",
        username=SecretStr("admin"),
        password=SecretStr("s3cret-pass"),
    )


def _make_host_scoped_cred(cred_id: str = "cred-host", provider: str = "openai"):
    return HostScopedCredentials(
        id=cred_id,
        provider=provider,
        title="Host Cred",
        host="https://api.example.com",
        headers={"Authorization": SecretStr("Bearer top-secret")},
    )


def _make_sdk_default_cred(provider: str = "openai"):
    return APIKeyCredentials(
        id=f"{provider}-default",
        provider=provider,
        title=f"{provider} (default)",
        api_key=SecretStr("sk-platform-secret-key"),
    )


@pytest.fixture(autouse=True)
def setup_auth(mock_jwt_user):
    from autogpt_libs.auth.jwt_utils import get_jwt_payload

    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    yield
    app.dependency_overrides.clear()


class TestGetCredentialReturnsMetaOnly:
    """GET /{provider}/credentials/{cred_id} must not return secrets."""

    def test_api_key_credential_no_secret(self):
        cred = _make_api_key_cred()
        with (
            patch.object(router, "dependencies", []),
            patch("backend.api.features.integrations.router.creds_manager") as mock_mgr,
        ):
            mock_mgr.get = AsyncMock(return_value=cred)
            resp = client.get("/openai/credentials/cred-123")

        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == "cred-123"
        assert data["provider"] == "openai"
        assert data["type"] == "api_key"
        assert "api_key" not in data
        assert "sk-secret-key-value" not in str(data)

    def test_oauth2_credential_no_secret(self):
        cred = _make_oauth2_cred()
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock(return_value=cred)
            resp = client.get("/github/credentials/cred-456")

        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == "cred-456"
        assert data["scopes"] == ["repo", "user"]
        assert data["username"] == "testuser"
        assert "access_token" not in data
        assert "refresh_token" not in data
        assert "ghp_" not in str(data)

    def test_user_password_credential_no_secret(self):
        cred = _make_user_password_cred()
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock(return_value=cred)
            resp = client.get("/openai/credentials/cred-789")

        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == "cred-789"
        assert "password" not in data
        assert "username" not in data or data["username"] is None
        assert "s3cret-pass" not in str(data)
        assert "admin" not in str(data)

    def test_host_scoped_credential_no_secret(self):
        cred = _make_host_scoped_cred()
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock(return_value=cred)
            resp = client.get("/openai/credentials/cred-host")

        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == "cred-host"
        assert data["host"] == "https://api.example.com"
        assert "headers" not in data
        assert "top-secret" not in str(data)

    def test_get_credential_wrong_provider_returns_404(self):
        """Provider mismatch should return generic 404, not leak credential existence."""
        cred = _make_api_key_cred(provider="openai")
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock(return_value=cred)
            resp = client.get("/github/credentials/cred-123")

        assert resp.status_code == 404
        assert resp.json()["detail"] == "Credentials not found"

    def test_list_credentials_no_secrets(self):
        """List endpoint must not leak secrets in any credential."""
        creds = [_make_api_key_cred(), _make_oauth2_cred()]
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.store.get_all_creds = AsyncMock(return_value=creds)
            resp = client.get("/credentials")

        assert resp.status_code == 200
        raw = str(resp.json())
        assert "sk-secret-key-value" not in raw
        assert "ghp_secret_token" not in raw
        assert "ghp_refresh_secret" not in raw


class TestSdkDefaultCredentialsNotAccessible:
    """A refused SDK default credential stays hidden.

    ``openai-default`` is the SDK key of a provider whose shared key may not
    run (not in ``RUNNABLE_SDK_DEFAULT_PROVIDERS``), so nothing may offer it.
    """

    def test_get_sdk_default_returns_404(self):
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock()
            resp = client.get("/openai/credentials/openai-default")

        assert resp.status_code == 404
        mock_mgr.get.assert_not_called()

    def test_list_credentials_excludes_sdk_defaults(self):
        user_cred = _make_api_key_cred()
        sdk_cred = _make_sdk_default_cred("openai")
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.store.get_all_creds = AsyncMock(return_value=[user_cred, sdk_cred])
            resp = client.get("/credentials")

        assert resp.status_code == 200
        data = resp.json()
        ids = [c["id"] for c in data]
        assert "cred-123" in ids
        assert "openai-default" not in ids

    def test_list_by_provider_excludes_sdk_defaults(self):
        user_cred = _make_api_key_cred()
        sdk_cred = _make_sdk_default_cred("openai")
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.store.get_creds_by_provider = AsyncMock(
                return_value=[user_cred, sdk_cred]
            )
            resp = client.get("/openai/credentials")

        assert resp.status_code == 200
        data = resp.json()
        ids = [c["id"] for c in data]
        assert "cred-123" in ids
        assert "openai-default" not in ids

    def test_delete_sdk_default_returns_404(self):
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.store.get_creds_by_id = AsyncMock()
            resp = client.request("DELETE", "/openai/credentials/openai-default")

        assert resp.status_code == 404
        mock_mgr.store.get_creds_by_id.assert_not_called()


class TestRunnableSdkDefaultIsAPlatformKey:
    """A runnable SDK default (``firecrawl-default``) is one of the platform's
    keys, listed and protected exactly like a built-in system credential, so
    every view can offer it the way it offers "Use Credits for OpenAI"
    (SECRT-3207)."""

    def test_list_includes_it_marked_as_system(self):
        user_cred = _make_api_key_cred()
        platform_key = _make_sdk_default_cred("firecrawl")
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.store.get_all_creds = AsyncMock(
                return_value=[user_cred, platform_key]
            )
            resp = client.get("/credentials")

        assert resp.status_code == 200
        by_id = {c["id"]: c for c in resp.json()}
        assert by_id["firecrawl-default"]["is_system"] is True
        assert by_id["cred-123"]["is_system"] is False
        assert "sk-platform-secret-key" not in resp.text

    def test_get_returns_its_metadata(self):
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock(return_value=_make_sdk_default_cred("firecrawl"))
            resp = client.get("/firecrawl/credentials/firecrawl-default")

        assert resp.status_code == 200
        assert resp.json()["is_system"] is True
        assert "sk-platform-secret-key" not in resp.text

    def test_delete_is_refused_like_a_system_credential(self):
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.store.get_creds_by_id = AsyncMock()
            resp = client.request("DELETE", "/firecrawl/credentials/firecrawl-default")

        assert resp.status_code == 403
        mock_mgr.store.get_creds_by_id.assert_not_called()

    def test_system_providers_include_it(self):
        with patch(
            "backend.sdk.registry.AutoRegistry.get_all_credentials",
            return_value=[_make_sdk_default_cred("firecrawl")],
        ):
            resp = client.get("/providers/system")

        assert resp.status_code == 200
        assert "firecrawl" in resp.json()


class TestCreateCredentialNoSecretInResponse:
    """POST /{provider}/credentials must not return secrets."""

    def test_create_api_key_no_secret_in_response(self):
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.create = AsyncMock()
            resp = client.post(
                "/openai/credentials",
                json={
                    "id": "new-cred",
                    "provider": "openai",
                    "type": "api_key",
                    "title": "New Key",
                    "api_key": "sk-newsecret",
                },
            )

        assert resp.status_code == 201
        data = resp.json()
        assert data["id"] == "new-cred"
        assert "api_key" not in data
        assert "sk-newsecret" not in str(data)

    def test_create_with_sdk_default_id_rejected(self):
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.create = AsyncMock()
            resp = client.post(
                "/openai/credentials",
                json={
                    "id": "openai-default",
                    "provider": "openai",
                    "type": "api_key",
                    "title": "Sneaky",
                    "api_key": "sk-evil",
                },
            )

        assert resp.status_code == 403
        mock_mgr.create.assert_not_called()


class TestCreateScopedUserPasswordCredential:
    """smtp and database logins are created with a valid scope for their
    provider; other logins take none."""

    @staticmethod
    def _create(provider: str, **extra: str):
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.create = AsyncMock()
            resp = client.post(
                f"/{provider}/credentials",
                json={
                    "provider": provider,
                    "type": "user_password",
                    "title": "My login",
                    "username": "user",
                    "password": "pass",
                    **extra,
                },
            )
        return resp, mock_mgr.create

    @pytest.mark.parametrize(
        "provider,extra",
        [
            ("smtp", {}),
            ("database", {}),
            ("smtp", {"scope": ""}),
            ("smtp", {"scope": "smtp.example.com:587"}),
            ("database", {"scope": "smtp://db.example.com"}),
            ("smtp", {"scope": "smtp://*.example.com"}),
            ("webshare_proxy", {"scope": "smtp://smtp.example.com"}),
        ],
    )
    def test_missing_empty_or_malformed_scope_rejected(
        self, provider: str, extra: dict[str, str]
    ):
        resp, create = self._create(provider, **extra)
        assert resp.status_code == 400
        create.assert_not_called()

    def test_out_of_range_port_refused_in_terms_of_the_server(self):
        resp, create = self._create("smtp", scope="smtp://smtp.example.com:99999")

        assert resp.status_code == 400
        assert resp.json()["detail"] == (
            "Enter a valid server, like smtp.example.com or smtp.example.com:587 "
            "(port 1-65535)"
        )
        create.assert_not_called()

    def test_login_with_scope_stored_and_returned(self):
        resp, create = self._create("database", scope="mysql://db.example.com:3306")

        assert resp.status_code == 201
        assert resp.json()["scope"] == "mysql://db.example.com:3306"
        assert resp.json()["host"] is None
        assert create.call_args.args[1].scope == "mysql://db.example.com:3306"

    def test_fixed_host_provider_login_needs_no_scope(self):
        resp, _ = self._create("webshare_proxy")

        assert resp.status_code == 201
        assert resp.json()["scope"] is None


class TestCreateCredentialRejectsBlankSecrets:
    """POST /{provider}/credentials must reject blank secrets and strip padding
    before anything is stored (#15727)."""

    @staticmethod
    def _post(body: dict) -> tuple[httpx.Response, AsyncMock]:
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.create = AsyncMock()
            resp = client.post("/openai/credentials", json=body)
        return resp, mock_mgr.create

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
    def test_blank_secret_rejected(self, secret: dict, detail: str):
        # credential_input_test.py covers each rule; this checks the route
        # applies them before storing, and quotes no secret back.
        resp, create = self._post({"provider": "openai", "title": "K", **secret})

        assert resp.status_code == 400
        assert resp.json()["detail"] == detail
        assert "hunter2-pw" not in resp.text
        create.assert_not_called()

    def test_padded_api_key_stored_stripped(self):
        resp, create = self._post(
            {
                "provider": "openai",
                "type": "api_key",
                "title": "  My key  ",
                "api_key": "  sk-padded \n",
            }
        )

        assert resp.status_code == 201
        create.assert_awaited_once()
        stored = create.await_args.args[1]
        assert isinstance(stored, APIKeyCredentials)
        assert stored.api_key.get_secret_value() == "sk-padded"
        assert stored.title == "My key"
        assert "sk-padded" not in resp.text


class TestCreateCredentialChecksExpiry:
    """POST /{provider}/credentials rejects an API key whose expiry has passed
    (#16234)."""

    @staticmethod
    def _post(expires_at: int | None) -> tuple[httpx.Response, AsyncMock]:
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.create = AsyncMock()
            resp = client.post(
                "/openai/credentials",
                json={
                    "provider": "openai",
                    "type": "api_key",
                    "title": "K",
                    "api_key": "sk-x",
                    "expires_at": expires_at,
                },
            )
        return resp, mock_mgr.create

    def test_past_expiry_rejected(self):
        resp, create = self._post(int(time.time()) - 60)

        assert resp.status_code == 400
        assert resp.json()["detail"] == "Expiry must be in the future"
        create.assert_not_called()

    @pytest.mark.parametrize("offset", [86400, None], ids=["future", "none"])
    def test_future_or_no_expiry_stored(self, offset: int | None):
        expires_at = None if offset is None else int(time.time()) + offset
        resp, create = self._post(expires_at)

        assert resp.status_code == 201
        assert create.await_args.args[1].expires_at == expires_at


class TestManagedCredentials:
    """AutoGPT-managed credentials cannot be deleted by users."""

    def test_delete_is_managed_returns_403(self):
        cred = APIKeyCredentials(
            id="managed-cred-1",
            provider="agent_mail",
            title="AgentMail (managed by AutoGPT)",
            api_key=SecretStr("sk-managed-key"),
            is_managed=True,
        )
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.store.get_creds_by_id = AsyncMock(return_value=cred)
            resp = client.request("DELETE", "/agent_mail/credentials/managed-cred-1")

        assert resp.status_code == 403
        assert "AutoGPT-managed" in resp.json()["detail"]

    def test_list_credentials_includes_is_managed_field(self):
        managed = APIKeyCredentials(
            id="managed-1",
            provider="agent_mail",
            title="AgentMail (managed)",
            api_key=SecretStr("sk-key"),
            is_managed=True,
        )
        regular = APIKeyCredentials(
            id="regular-1",
            provider="openai",
            title="My Key",
            api_key=SecretStr("sk-key"),
        )
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.store.get_all_creds = AsyncMock(return_value=[managed, regular])
            resp = client.get("/credentials")

        assert resp.status_code == 200
        data = resp.json()
        managed_cred = next(c for c in data if c["id"] == "managed-1")
        regular_cred = next(c for c in data if c["id"] == "regular-1")
        assert managed_cred["is_managed"] is True
        assert regular_cred["is_managed"] is False

    def test_list_credentials_carries_the_service_identity(self):
        from backend.integrations.mcp_catalog import get_mcp_catalog

        linear = next(e for e in get_mcp_catalog() if e.name == "mcp_linear")
        api_key = APIKeyCredentials(
            id="key-1", provider="openai", title="My Key", api_key=SecretStr("sk")
        )
        mcp = OAuth2Credentials(
            id="mcp-1",
            provider="mcp",
            title="MCP: mcp.linear.app",
            access_token=SecretStr("t"),
            scopes=[],
            metadata={"mcp_server_url": linear.mcp_server.server_url},
        )
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.store.get_all_creds = AsyncMock(return_value=[api_key, mcp])
            resp = client.get("/credentials")

        assert resp.status_code == 200
        by_id = {c["id"]: c for c in resp.json()}
        assert by_id["key-1"]["service"] == "openai"
        assert by_id["key-1"]["service_icon"] == "openai"
        assert by_id["mcp-1"]["service"] == "linear"
        assert by_id["mcp-1"]["service_name"] == "Linear"
        assert by_id["mcp-1"]["service_icon"] == linear.mcp_server.icon_id


# ---------------------------------------------------------------------------
# Managed credential provisioning infrastructure
# ---------------------------------------------------------------------------


def _make_managed_cred(
    provider: str = "agent_mail", pod_id: str = "pod-abc"
) -> APIKeyCredentials:
    return APIKeyCredentials(
        id="managed-auto",
        provider=provider,
        title="AgentMail (managed by AutoGPT)",
        api_key=SecretStr("sk-pod-key"),
        is_managed=True,
        metadata={"pod_id": pod_id},
    )


def _make_store_mock(**kwargs) -> MagicMock:
    """Create a store mock with a working async ``locks()`` context manager."""

    @asynccontextmanager
    async def _noop_locked(key):
        yield

    locks_obj = MagicMock()
    locks_obj.locked = _noop_locked

    store = MagicMock(**kwargs)
    store.locks = AsyncMock(return_value=locks_obj)
    return store


class TestEnsureManagedCredentials:
    """Unit tests for the ensure/cleanup helpers in managed_credentials.py."""

    @pytest.mark.asyncio
    async def test_provisions_when_missing(self):
        """Provider.provision() is called when no managed credential exists."""
        from backend.integrations.managed_credentials import (
            _PROVIDERS,
            _provisioned_users,
            ensure_managed_credentials,
        )

        cred = _make_managed_cred()
        provider = MagicMock()
        provider.provider_name = "test_provider"
        provider.is_available = AsyncMock(return_value=True)
        provider.provision = AsyncMock(return_value=cred)

        store = _make_store_mock()
        store.has_managed_credential = AsyncMock(return_value=False)
        store.add_managed_credential = AsyncMock()

        saved = dict(_PROVIDERS)
        _PROVIDERS.clear()
        _PROVIDERS["test_provider"] = provider
        _provisioned_users.pop("user-1", None)
        try:
            await ensure_managed_credentials("user-1", store)
        finally:
            _PROVIDERS.clear()
            _PROVIDERS.update(saved)
            _provisioned_users.pop("user-1", None)

        provider.provision.assert_awaited_once_with("user-1", store)
        store.add_managed_credential.assert_awaited_once_with("user-1", cred)

    @pytest.mark.asyncio
    async def test_skips_when_already_exists(self):
        """Provider.provision() is NOT called when managed credential exists."""
        from backend.integrations.managed_credentials import (
            _PROVIDERS,
            _provisioned_users,
            ensure_managed_credentials,
        )

        provider = MagicMock()
        provider.provider_name = "test_provider"
        provider.is_available = AsyncMock(return_value=True)
        provider.provision = AsyncMock()

        store = _make_store_mock()
        store.has_managed_credential = AsyncMock(return_value=True)

        saved = dict(_PROVIDERS)
        _PROVIDERS.clear()
        _PROVIDERS["test_provider"] = provider
        _provisioned_users.pop("user-1", None)
        try:
            await ensure_managed_credentials("user-1", store)
        finally:
            _PROVIDERS.clear()
            _PROVIDERS.update(saved)
            _provisioned_users.pop("user-1", None)

        provider.provision.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_skips_when_unavailable(self):
        """Provider.provision() is NOT called when provider is not available."""
        from backend.integrations.managed_credentials import (
            _PROVIDERS,
            _provisioned_users,
            ensure_managed_credentials,
        )

        provider = MagicMock()
        provider.provider_name = "test_provider"
        provider.is_available = AsyncMock(return_value=False)
        provider.provision = AsyncMock()

        store = _make_store_mock()
        store.has_managed_credential = AsyncMock()

        saved = dict(_PROVIDERS)
        _PROVIDERS.clear()
        _PROVIDERS["test_provider"] = provider
        _provisioned_users.pop("user-1", None)
        try:
            await ensure_managed_credentials("user-1", store)
        finally:
            _PROVIDERS.clear()
            _PROVIDERS.update(saved)
            _provisioned_users.pop("user-1", None)

        provider.provision.assert_not_awaited()
        store.has_managed_credential.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_provision_failure_does_not_propagate(self):
        """A failed provision is logged but does not raise."""
        from backend.integrations.managed_credentials import (
            _PROVIDERS,
            _provisioned_users,
            ensure_managed_credentials,
        )

        provider = MagicMock()
        provider.provider_name = "test_provider"
        provider.is_available = AsyncMock(return_value=True)
        provider.provision = AsyncMock(side_effect=RuntimeError("boom"))

        store = _make_store_mock()
        store.has_managed_credential = AsyncMock(return_value=False)

        saved = dict(_PROVIDERS)
        _PROVIDERS.clear()
        _PROVIDERS["test_provider"] = provider
        _provisioned_users.pop("user-1", None)
        try:
            await ensure_managed_credentials("user-1", store)
        finally:
            _PROVIDERS.clear()
            _PROVIDERS.update(saved)
            _provisioned_users.pop("user-1", None)

        # No exception raised — provisioning failure is swallowed.


class TestCleanupManagedCredentials:
    """Unit tests for cleanup_managed_credentials."""

    @pytest.mark.asyncio
    async def test_calls_deprovision_for_managed_creds(self):
        from backend.integrations.managed_credentials import (
            _PROVIDERS,
            cleanup_managed_credentials,
        )

        cred = _make_managed_cred()
        provider = MagicMock()
        provider.provider_name = "agent_mail"
        provider.deprovision = AsyncMock()

        store = MagicMock()
        store.get_all_creds = AsyncMock(return_value=[cred])

        saved = dict(_PROVIDERS)
        _PROVIDERS.clear()
        _PROVIDERS["agent_mail"] = provider
        try:
            await cleanup_managed_credentials("user-1", store)
        finally:
            _PROVIDERS.clear()
            _PROVIDERS.update(saved)

        provider.deprovision.assert_awaited_once_with("user-1", cred)

    @pytest.mark.asyncio
    async def test_skips_non_managed_creds(self):
        from backend.integrations.managed_credentials import (
            _PROVIDERS,
            cleanup_managed_credentials,
        )

        regular = _make_api_key_cred()
        provider = MagicMock()
        provider.provider_name = "openai"
        provider.deprovision = AsyncMock()

        store = MagicMock()
        store.get_all_creds = AsyncMock(return_value=[regular])

        saved = dict(_PROVIDERS)
        _PROVIDERS.clear()
        _PROVIDERS["openai"] = provider
        try:
            await cleanup_managed_credentials("user-1", store)
        finally:
            _PROVIDERS.clear()
            _PROVIDERS.update(saved)

        provider.deprovision.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_deprovision_failure_does_not_propagate(self):
        from backend.integrations.managed_credentials import (
            _PROVIDERS,
            cleanup_managed_credentials,
        )

        cred = _make_managed_cred()
        provider = MagicMock()
        provider.provider_name = "agent_mail"
        provider.deprovision = AsyncMock(side_effect=RuntimeError("boom"))

        store = MagicMock()
        store.get_all_creds = AsyncMock(return_value=[cred])

        saved = dict(_PROVIDERS)
        _PROVIDERS.clear()
        _PROVIDERS["agent_mail"] = provider
        try:
            await cleanup_managed_credentials("user-1", store)
        finally:
            _PROVIDERS.clear()
            _PROVIDERS.update(saved)

        # No exception raised — cleanup failure is swallowed.


class TestGetPickerToken:
    """POST /{provider}/credentials/{cred_id}/picker-token must:
    1. Return the access token for OAuth2 creds the caller owns.
    2. 404 for non-owned, non-existent, or wrong-provider creds.
    3. 400 for non-OAuth2 creds (API key, host-scoped, user/password).
    4. 404 for SDK default creds (same hardening as get_credential).
    5. Preserve the `TestGetCredentialReturnsMetaOnly` contract — the
       existing meta-only endpoint must still strip secrets even after
       this picker-token endpoint exists."""

    def test_oauth2_owner_gets_access_token(self):
        # Use a Google cred with a drive.file scope — only picker-eligible
        # (provider, scope) pairs can mint a token. GitHub-style creds are
        # explicitly rejected; see `test_non_picker_provider_rejected_as_400`.
        cred = _make_oauth2_cred(
            cred_id="cred-gdrive",
            provider="google",
        )
        cred.scopes = ["https://www.googleapis.com/auth/drive.file"]
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock(return_value=cred)
            resp = client.post("/google/credentials/cred-gdrive/picker-token")

        assert resp.status_code == 200
        data = resp.json()
        # The whole point of this endpoint: the access token IS returned here.
        assert data["access_token"] == "ghp_secret_token"
        # Only the two declared fields come back — nothing else leaks.
        assert set(data.keys()) <= {"access_token", "access_token_expires_at"}

    def test_non_picker_provider_rejected_as_400(self):
        """Provider allowlist: even with a valid OAuth2 credential, a
        non-picker provider (GitHub, etc.) cannot mint a picker token.
        Stops this endpoint from being used as a generic bearer-token
        extraction path for any stored OAuth cred under the same user."""
        cred = _make_oauth2_cred(provider="github")
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock(return_value=cred)
            resp = client.post("/github/credentials/cred-456/picker-token")

        assert resp.status_code == 400
        assert "not available for provider" in resp.json()["detail"]
        assert "ghp_secret_token" not in str(resp.json())

    def test_google_oauth_without_drive_scope_rejected(self):
        """Scope allowlist: a Google OAuth2 cred that only carries non-picker
        scopes (e.g. gmail.readonly, calendar) cannot mint a picker token.
        Forces the frontend to reconnect with a Drive scope before the
        picker is available."""
        cred = _make_oauth2_cred(provider="google")
        cred.scopes = [
            "https://www.googleapis.com/auth/gmail.readonly",
            "https://www.googleapis.com/auth/calendar",
        ]
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock(return_value=cred)
            resp = client.post("/google/credentials/cred-456/picker-token")

        assert resp.status_code == 400
        assert "picker" in resp.json()["detail"].lower()

    def test_api_key_credential_rejected_as_400(self):
        cred = _make_api_key_cred()
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock(return_value=cred)
            resp = client.post("/openai/credentials/cred-123/picker-token")

        assert resp.status_code == 400
        # API keys must not silently fall through to a 200 response of some
        # other shape — the client should see a clear shape rejection.
        body = str(resp.json())
        assert "sk-secret-key-value" not in body

    def test_user_password_credential_rejected_as_400(self):
        cred = _make_user_password_cred()
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock(return_value=cred)
            resp = client.post("/openai/credentials/cred-789/picker-token")

        assert resp.status_code == 400
        body = str(resp.json())
        assert "s3cret-pass" not in body
        assert "admin" not in body

    def test_host_scoped_credential_rejected_as_400(self):
        cred = _make_host_scoped_cred()
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock(return_value=cred)
            resp = client.post("/openai/credentials/cred-host/picker-token")

        assert resp.status_code == 400
        assert "top-secret" not in str(resp.json())

    def test_missing_credential_returns_404(self):
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock(return_value=None)
            resp = client.post("/github/credentials/nonexistent/picker-token")

        assert resp.status_code == 404
        assert resp.json()["detail"] == "Credentials not found"

    def test_wrong_provider_returns_404(self):
        """Symmetric with get_credential: provider mismatch is a generic
        404, not a 400, so we don't leak existence of a credential the
        caller doesn't own on that provider."""
        cred = _make_oauth2_cred(provider="github")
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock(return_value=cred)
            resp = client.post("/google/credentials/cred-456/picker-token")

        assert resp.status_code == 404
        assert resp.json()["detail"] == "Credentials not found"

    def test_sdk_default_returns_404(self):
        """SDK defaults are invisible to the user-facing API — picker-token
        must not mint a token for them either."""
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock()
            resp = client.post("/openai/credentials/openai-default/picker-token")

        assert resp.status_code == 404
        mock_mgr.get.assert_not_called()

    def test_oauth2_without_access_token_returns_400(self):
        """A stored OAuth2 cred whose access_token is missing can't satisfy
        a picker init. Surface a clear reconnect instruction rather than
        returning an empty string."""
        cred = _make_oauth2_cred()
        # Simulate a cred that lost its access token
        object.__setattr__(cred, "access_token", None)

        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock(return_value=cred)
            resp = client.post("/github/credentials/cred-456/picker-token")

        assert resp.status_code == 400
        assert "reconnect" in resp.json()["detail"].lower()

    def test_meta_only_endpoint_still_strips_access_token(self):
        """Regression guard for the coexistence contract: the new
        picker-token endpoint must NOT accidentally leak the token through
        the meta-only GET endpoint. TestGetCredentialReturnsMetaOnly
        covers this more broadly; this is a fast sanity check co-located
        with the new endpoint's tests."""
        cred = _make_oauth2_cred()
        with patch(
            "backend.api.features.integrations.router.creds_manager"
        ) as mock_mgr:
            mock_mgr.get = AsyncMock(return_value=cred)
            resp = client.get("/github/credentials/cred-456")

        assert resp.status_code == 200
        body = resp.json()
        assert "access_token" not in body
        assert "refresh_token" not in body
        assert "ghp_secret_token" not in str(body)


class TestWebhookPingOwnership:
    """POST /webhooks/{webhook_id}/ping must verify the caller owns the webhook.

    Regression guard for SECRT-2434: the endpoint fetched the webhook by
    primary key alone (`get_webhook` is documented unsafe for user-facing
    use) and never compared `webhook.user_id` to the caller. That let any
    authenticated user enumerate webhook IDs and trigger pings on other
    users' webhooks (IDOR / broken object-level authorization).

    A foreign webhook must be indistinguishable from a non-existent one
    (both 404), so the endpoint can't be used as an existence oracle.
    """

    def test_foreign_webhook_returns_404_without_pinging(self):
        webhook = _make_webhook(user_id="someone-else")
        with (
            patch(
                "backend.api.features.integrations.router.get_webhook",
                AsyncMock(return_value=webhook),
            ),
            patch(
                "backend.api.features.integrations.router.get_webhook_manager"
            ) as mock_get_mgr,
            patch(
                "backend.api.features.integrations.router.creds_manager"
            ) as mock_creds,
        ):
            resp = client.post("/webhooks/wh-123/ping")

        assert resp.status_code == 404
        # Ownership check must short-circuit before any side effects.
        mock_get_mgr.assert_not_called()
        mock_creds.get.assert_not_called()

    def test_nonexistent_webhook_returns_404(self):
        with patch(
            "backend.api.features.integrations.router.get_webhook",
            AsyncMock(side_effect=NotFoundError("Webhook #wh-x not found")),
        ):
            resp = client.post("/webhooks/wh-x/ping")

        assert resp.status_code == 404

    def test_owned_webhook_pings(self, test_user_id):
        webhook = _make_webhook(user_id=test_user_id)
        webhook_manager = MagicMock()
        webhook_manager.trigger_ping = AsyncMock()
        with (
            patch(
                "backend.api.features.integrations.router.get_webhook",
                AsyncMock(return_value=webhook),
            ),
            patch(
                "backend.api.features.integrations.router.get_webhook_manager",
                return_value=webhook_manager,
            ),
            patch(
                "backend.api.features.integrations.router.creds_manager"
            ) as mock_creds,
            patch(
                "backend.api.features.integrations.router.wait_for_webhook_event",
                AsyncMock(return_value=True),
            ),
        ):
            mock_creds.get = AsyncMock(return_value=None)
            resp = client.post("/webhooks/wh-123/ping")

        assert resp.status_code == 200
        assert resp.json() is True
        webhook_manager.trigger_ping.assert_awaited_once()


class TestOAuthHandlerResolutionForDeviceProviders:
    """A device-code provider has no OAuth handler, but it is not unknown.

    `_get_provider_oauth_handler` must point the caller at the device-auth
    endpoint (400) rather than reporting "does not support OAuth" (404).
    """

    # Synthetic keys so both patches are load-bearing. `HANDLERS_BY_NAME` is an
    # `SDKAwareHandlersDict` whose `__contains__` reads the module-level
    # `_handlers_dict` and the SDK registry, never its own storage, so
    # `patch.dict` on the facade is inert: patch the backing dict instead.
    DEVICE_ONLY_PROVIDER = "test_device_only_provider"
    UNREGISTERED_PROVIDER = "test_unregistered_provider"

    def test_a_device_code_provider_is_pointed_at_the_device_endpoint(self):
        with (
            patch.dict(
                "backend.integrations.oauth._handlers_dict",
                {},
                clear=True,
            ),
            patch.dict(
                "backend.api.features.integrations.router.DEVICE_HANDLERS_BY_NAME",
                {self.DEVICE_ONLY_PROVIDER: MagicMock()},
                clear=True,
            ),
            pytest.raises(fastapi.HTTPException) as exc,
        ):
            _get_provider_oauth_handler(self.DEVICE_ONLY_PROVIDER)

        assert exc.value.status_code == 400
        assert "device code" in exc.value.detail
        # The detail reaches the user verbatim, so the path must be the mounted
        # one: the router lives under /api/integrations.
        assert (
            f"/api/integrations/{self.DEVICE_ONLY_PROVIDER}/device-auth/initiate"
            in exc.value.detail
        )

    def test_an_unknown_provider_still_reports_no_oauth_support(self):
        with (
            patch.dict(
                "backend.integrations.oauth._handlers_dict",
                {},
                clear=True,
            ),
            patch.dict(
                "backend.api.features.integrations.router.DEVICE_HANDLERS_BY_NAME",
                {},
                clear=True,
            ),
            pytest.raises(fastapi.HTTPException) as exc,
        ):
            _get_provider_oauth_handler(self.UNREGISTERED_PROVIDER)

        assert exc.value.status_code == 404
        assert "does not support OAuth" in exc.value.detail


class TestStripeLinkClientSelection:
    """Stripe Link connects by device code unless a confidential client is
    configured, and each grant is revoked by the client that issued it."""

    def test_without_a_confidential_client_login_points_at_device_auth(self):
        # Unconfigured, the confidential client is left out of the registry.
        with (
            patch("backend.api.features.integrations.router.HANDLERS_BY_NAME", {}),
            pytest.raises(fastapi.HTTPException) as exc,
        ):
            _get_provider_oauth_handler(ProviderName.STRIPE_LINK)

        assert exc.value.status_code == 400
        assert "/api/integrations/stripe_link/device-auth/initiate" in (
            exc.value.detail
        )

    def test_with_a_confidential_client_login_uses_the_redirect_flow(self, monkeypatch):
        monkeypatch.setattr(
            stripe_link_hosted._secrets, "stripe_link_publishable_key", "pk_test"
        )
        with (
            patch(
                "backend.api.features.integrations.router.HANDLERS_BY_NAME",
                {"stripe_link": StripeLinkHostedOAuthHandler},
            ),
            patch.object(router_settings.secrets, "stripe_link_client_id", "cid"),
            patch.object(router_settings.secrets, "stripe_link_client_secret", "cs"),
            patch.object(
                router_settings.config, "frontend_base_url", "https://app.example"
            ),
        ):
            handler = _get_provider_oauth_handler(ProviderName.STRIPE_LINK)

        assert isinstance(handler, StripeLinkHostedOAuthHandler)
        assert handler.redirect_uri == (
            "https://app.example/auth/integrations/oauth_callback"
        )

    @pytest.mark.parametrize("hosted", [True, False])
    def test_delete_revokes_through_the_issuing_client(self, hosted):
        cred = _make_oauth2_cred("link-cred", "stripe_link")
        if hosted:
            cred.metadata = {"link_oauth_flow": "authorization_code"}
        oauth_handler = MagicMock(revoke_tokens=AsyncMock(return_value=True))
        device_handler = MagicMock(revoke_tokens=AsyncMock(return_value=True))

        with (
            patch("backend.api.features.integrations.router.creds_manager") as mgr,
            patch(
                "backend.api.features.integrations.router."
                "remove_all_webhooks_for_credentials",
                new=AsyncMock(),
            ),
            patch(
                "backend.api.features.integrations.router.revocation_handler",
                return_value=oauth_handler,
            ),
            patch.dict(
                "backend.api.features.integrations.router.DEVICE_HANDLERS_BY_NAME",
                {"stripe_link": MagicMock(return_value=device_handler)},
            ),
            patch(
                "backend.api.features.integrations.router.STRIPE_LINK_HOSTED_OAUTH_IS_CONFIGURED",
                True,
            ),
        ):
            mgr.store.get_creds_by_id = AsyncMock(return_value=cred)
            mgr.delete = AsyncMock()
            resp = client.request("DELETE", "/stripe_link/credentials/link-cred")

        assert resp.status_code == 200
        assert resp.json()["revoked"] is True
        used, unused = (
            (oauth_handler, device_handler)
            if hosted
            else (device_handler, oauth_handler)
        )
        used.revoke_tokens.assert_awaited_once_with(cred)
        unused.revoke_tokens.assert_not_awaited()

    def test_delete_revokes_a_hosted_grant_without_a_frontend_url(self, monkeypatch):
        """Revoking sends no redirect URI, so a deployment without a frontend
        URL must still end the grant rather than leave it live."""
        cred = _make_oauth2_cred("link-cred", "stripe_link")
        cred.metadata = {
            "link_oauth_flow": "authorization_code",
            "link_client_id": "cid",
        }
        monkeypatch.setattr(stripe_link_hosted._secrets, "stripe_link_client_id", "cid")
        monkeypatch.setattr(
            stripe_link_hosted._secrets, "stripe_link_client_secret", "cs"
        )
        revoke = AsyncMock(return_value=True)
        monkeypatch.setattr(StripeLinkHostedOAuthHandler, "revoke_tokens", revoke)

        with (
            patch("backend.api.features.integrations.router.creds_manager") as mgr,
            patch(
                "backend.api.features.integrations.router."
                "remove_all_webhooks_for_credentials",
                new=AsyncMock(),
            ),
            patch(
                "backend.api.features.integrations.router."
                "STRIPE_LINK_HOSTED_OAUTH_IS_CONFIGURED",
                True,
            ),
            patch.object(router_settings.config, "frontend_base_url", ""),
        ):
            mgr.store.get_creds_by_id = AsyncMock(return_value=cred)
            mgr.delete = AsyncMock()
            resp = client.request("DELETE", "/stripe_link/credentials/link-cred")

        assert resp.status_code == 200
        assert resp.json()["revoked"] is True
        revoke.assert_awaited_once_with(cred)

    def test_delete_succeeds_after_the_confidential_client_is_unconfigured(self):
        """The grant can no longer be revoked from here, but the disconnect the
        user asked for has happened and must not come back as an error."""
        cred = _make_oauth2_cred("link-cred", "stripe_link")
        cred.metadata = {
            "link_oauth_flow": "authorization_code",
            "link_client_id": "cid",
        }
        # The handler a hosted grant is revoked with: an unconfigured client
        # must never reach it (it would revoke with an empty client).
        hosted_handler = MagicMock(return_value=MagicMock(revoke_tokens=AsyncMock()))

        with (
            patch("backend.api.features.integrations.router.creds_manager") as mgr,
            patch(
                "backend.api.features.integrations.router."
                "remove_all_webhooks_for_credentials",
                new=AsyncMock(),
            ),
            patch(
                "backend.api.features.integrations.router.revocation_handler",
                hosted_handler,
            ),
            patch(
                "backend.api.features.integrations.router.STRIPE_LINK_HOSTED_OAUTH_IS_CONFIGURED",
                False,
            ),
        ):
            mgr.store.get_creds_by_id = AsyncMock(return_value=cred)
            mgr.delete = AsyncMock()
            resp = client.request("DELETE", "/stripe_link/credentials/link-cred")

        assert resp.status_code == 200
        assert resp.json()["revoked"] is False
        mgr.delete.assert_awaited_once()
        hosted_handler.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_device_reconnect_of_a_hosted_wallet_stops_reading_as_hosted(self):
        """Reconnecting a wallet merges into its credential and keeps keys the
        new grant lacks, so the device grant's own flow must replace the hosted
        marker, or refresh and revocation keep going to the hosted client."""
        hosted = _make_oauth2_cred("link-cred", "stripe_link")
        hosted.username = "wallet@example.com"
        hosted.metadata = {
            "link_oauth_flow": "authorization_code",
            "link_client_id": "cid",
        }
        device = OAuth2Credentials(
            provider="stripe_link",
            access_token=SecretStr("device-access"),
            refresh_token=SecretStr("device-refresh"),
            scopes=["payment_methods.agentic"],
            username="wallet@example.com",
            metadata=dict(DEVICE_GRANT_METADATA),
        )

        with (
            patch("backend.api.features.integrations.router.creds_manager") as mgr,
            # Nothing here may reach Link; the reconnect's revocation has
            # tests of its own below.
            patch(
                "backend.api.features.integrations.router."
                "STRIPE_LINK_HOSTED_OAUTH_IS_CONFIGURED",
                False,
            ),
            patch("backend.api.features.integrations.router._revocation_handler"),
        ):
            mgr.store.get_creds_by_id = AsyncMock(return_value=hosted)
            mgr.update = AsyncMock()
            merged = await _upgrade_existing_credential("user-1", "link-cred", device)

        assert merged.id == "link-cred"
        assert not stripe_link_hosted.is_hosted_link_credential(merged)
        assert (
            merged.metadata["link_client_id"] == DEVICE_GRANT_METADATA["link_client_id"]
        )

    def test_the_external_api_points_link_to_settings(self):
        """Link redirects only to AutoGPT's registered callbacks, and only
        AutoGPT's own connect flow merges a reconnect and ends the grant it
        replaces."""
        with (
            # As with the confidential client configured; the registry reads
            # its own handlers from here.
            patch.dict(
                "backend.integrations.oauth._handlers_dict",
                {"stripe_link": StripeLinkHostedOAuthHandler},
            ),
            pytest.raises(fastapi.HTTPException) as refused,
        ):
            external_integrations._get_oauth_handler_for_external(
                "stripe_link", "https://client.example/callback"
            )

        assert refused.value.status_code == 400
        assert "Settings" in refused.value.detail

    def test_link_credentials_cannot_be_created_by_hand(self):
        """Refresh, revocation and the checkout's hosted check all trust the
        metadata saying which client issued a grant, so only the connect flows
        may store one."""
        with patch("backend.api.features.integrations.router.creds_manager") as mgr:
            mgr.create = AsyncMock()
            resp = client.post(
                "/stripe_link/credentials",
                json={
                    "provider": "stripe_link",
                    "type": "oauth2",
                    "title": "Imported",
                    "access_token": "liwltoken_device",
                    "refresh_token": "liwlrefresh_device",
                    "scopes": ["payment_methods.agentic", "userinfo:read"],
                    "metadata": {
                        "link_oauth_flow": "authorization_code",
                        "link_client_id": "lwlpk_registered",
                    },
                },
            )

        assert resp.status_code == 400
        mgr.create.assert_not_called()

    def test_device_auth_is_refused_with_the_registered_client_configured(self):
        handler = MagicMock(initiate_device_auth=AsyncMock())
        with (
            patch(
                "backend.api.features.integrations.router._get_device_auth_handler",
                return_value=handler,
            ),
            patch(
                "backend.api.features.integrations.router."
                "STRIPE_LINK_HOSTED_OAUTH_IS_CONFIGURED",
                True,
            ),
            patch(
                "backend.api.features.integrations.router._throttle_upstream",
                new=AsyncMock(return_value=False),
            ),
        ):
            resp = client.post("/stripe_link/device-auth/initiate")

        assert resp.status_code == 400
        handler.initiate_device_auth.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("old_hosted", "new_hosted", "configured", "revoked"),
        [
            # A hosted reconnect of a device-code wallet ends the device grant.
            (False, True, True, True),
            # The same client reconnecting replaces its own grant.
            (True, True, True, False),
            (False, False, True, False),
            # A device reconnect of a hosted wallet ends the hosted grant...
            (True, False, True, True),
            # ...but nothing here can end it once its client is gone.
            (True, False, False, False),
        ],
    )
    async def test_a_reconnect_through_the_other_client_ends_the_old_grant(
        self, old_hosted, new_hosted, configured, revoked
    ):
        hosted_metadata = {
            "link_oauth_flow": "authorization_code",
            "link_client_id": "cid",
        }
        old = _make_oauth2_cred("link-cred", "stripe_link")
        old.username = "wallet@example.com"
        old.metadata = dict(hosted_metadata if old_hosted else DEVICE_GRANT_METADATA)
        new = _make_oauth2_cred("new-grant", "stripe_link")
        new.username = "wallet@example.com"
        new.metadata = dict(hosted_metadata if new_hosted else DEVICE_GRANT_METADATA)
        revoke = AsyncMock(return_value=True)

        with (
            patch("backend.api.features.integrations.router.creds_manager") as mgr,
            patch(
                "backend.api.features.integrations.router._revocation_handler",
                return_value=MagicMock(revoke_tokens=revoke),
            ),
            patch(
                "backend.api.features.integrations.router."
                "STRIPE_LINK_HOSTED_OAUTH_IS_CONFIGURED",
                configured,
            ),
        ):
            mgr.store.get_creds_by_id = AsyncMock(return_value=old)
            mgr.update = AsyncMock()
            merged = await _upgrade_existing_credential("user-1", "link-cred", new)

        assert merged.access_token == new.access_token
        if revoked:
            revoke.assert_awaited_once_with(old)
        else:
            revoke.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_failed_revocation_does_not_undo_the_reconnect(self):
        old = _make_oauth2_cred("link-cred", "stripe_link")
        old.metadata = dict(DEVICE_GRANT_METADATA)
        new = _make_oauth2_cred("new-grant", "stripe_link")
        new.metadata = {"link_oauth_flow": "authorization_code", "link_client_id": "c"}

        with (
            patch("backend.api.features.integrations.router.creds_manager") as mgr,
            patch(
                "backend.api.features.integrations.router._revocation_handler",
                return_value=MagicMock(
                    revoke_tokens=AsyncMock(side_effect=httpx.ConnectError("down"))
                ),
            ),
            patch(
                "backend.api.features.integrations.router."
                "STRIPE_LINK_HOSTED_OAUTH_IS_CONFIGURED",
                True,
            ),
        ):
            mgr.store.get_creds_by_id = AsyncMock(return_value=old)
            mgr.update = AsyncMock()
            merged = await _upgrade_existing_credential("user-1", "link-cred", new)

        mgr.update.assert_awaited_once()
        assert stripe_link_hosted.is_hosted_link_credential(merged)


class TestDeviceAuthEndpoints:
    """POST /{provider}/device-auth/{initiate,poll}.

    The concurrency contract here is load-bearing: `peek` must survive many
    polls while `consume` must admit exactly one terminal handler, or an
    approval produces duplicate credentials.
    """

    PROVIDER = "stripe_link"

    @staticmethod
    def _initiation():
        from backend.integrations.oauth.device_base import DeviceAuthInitiation

        return DeviceAuthInitiation(
            device_code="dev-code-secret",
            user_code="GLOW-RELISH",
            verification_url="https://login.link.com/device",
            verification_url_complete="https://login.link.com/device?code=GLOW-RELISH",
            expires_in=600,
            interval=5,
        )

    @staticmethod
    def _state(metadata: dict | None = None):
        from backend.data.model import OAuthState

        return OAuthState(
            token="state-token",
            provider="stripe_link",
            expires_at=9999999999,
            scopes=["userinfo:read"],
            state_metadata=(
                metadata
                if metadata is not None
                else {"flow_type": "device_code", "device_code": "dev-code-secret"}
            ),
        )

    def _patched(self, handler, mock_mgr):
        return (
            patch.object(router, "dependencies", []),
            patch(
                "backend.api.features.integrations.router._get_device_auth_handler",
                return_value=handler,
            ),
            patch("backend.api.features.integrations.router.creds_manager", mock_mgr),
            # Off by default. Every test in this class drives the same user and
            # provider within the same second, so with a live Redis the
            # throttle would answer for whichever endpoint ran second. It has
            # its own tests below.
            patch(
                "backend.api.features.integrations.router._throttle_upstream",
                new=AsyncMock(return_value=False),
            ),
        )

    def test_initiate_does_not_return_the_device_code(self):
        """The device code is the bearer secret of the flow.

        It is stored encrypted server-side and the browser never needs it, so
        it must not appear anywhere in the response.
        """
        handler = MagicMock()
        handler.handle_default_scopes.return_value = ["userinfo:read"]
        handler.initiate_device_auth = AsyncMock(return_value=self._initiation())

        mock_mgr = MagicMock()
        mock_mgr.store.store_state_token = AsyncMock(
            return_value=("state-token", "verifier")
        )

        p1, p2, p3, p4 = self._patched(handler, mock_mgr)
        with p1, p2, p3, p4:
            response = client.post(
                f"/{self.PROVIDER}/device-auth/initiate?scopes=userinfo:read"
            )

        assert response.status_code == 200
        body = response.json()
        assert body["user_code"] == "GLOW-RELISH"
        assert body["state_token"] == "state-token"
        assert "device_code" not in body
        assert "dev-code-secret" not in response.text

    def test_initiate_outlives_the_provider_code(self):
        """State must expire after the device code, not before.

        Otherwise the poll loop dies with "invalid state token" while the user
        can still legitimately approve on their phone.
        """
        handler = MagicMock()
        handler.handle_default_scopes.return_value = ["userinfo:read"]
        handler.initiate_device_auth = AsyncMock(return_value=self._initiation())

        mock_mgr = MagicMock()
        mock_mgr.store.store_state_token = AsyncMock(
            return_value=("state-token", "verifier")
        )

        p1, p2, p3, p4 = self._patched(handler, mock_mgr)
        with p1, p2, p3, p4:
            client.post(f"/{self.PROVIDER}/device-auth/initiate")

        kwargs = mock_mgr.store.store_state_token.await_args.kwargs
        assert kwargs["expires_in_seconds"] > 600
        assert kwargs["state_metadata"]["device_code"] == "dev-code-secret"

    def test_initiate_binds_the_code_to_the_connection_it_upgrades(self):
        """A code that adds permissions to a connection must come back to it.

        Without the binding, whoever signs in on the code's page becomes a
        separate connection, which the panel then switches to.
        """
        handler = MagicMock()
        handler.handle_default_scopes.side_effect = lambda scopes: scopes
        handler.initiate_device_auth = AsyncMock(return_value=self._initiation())
        mock_mgr = MagicMock()
        mock_mgr.store.store_state_token = AsyncMock(
            return_value=("state-token", "verifier")
        )
        upgrade = AsyncMock(return_value=["userinfo:read", "already:granted"])

        p1, p2, p3, p4 = self._patched(handler, mock_mgr)
        with (
            p1,
            p2,
            p3,
            p4,
            patch(
                "backend.api.features.integrations.router._prepare_scope_upgrade",
                upgrade,
            ),
        ):
            response = client.post(
                f"/{self.PROVIDER}/device-auth/initiate"
                "?scopes=userinfo:read&credential_id=cred-1"
            )

        assert response.status_code == 200
        assert upgrade.await_args.args[1:] == (
            ProviderName(self.PROVIDER),
            "cred-1",
            ["userinfo:read"],
        )
        handler.initiate_device_auth.assert_awaited_once_with(
            ["userinfo:read", "already:granted"]
        )
        kwargs = mock_mgr.store.store_state_token.await_args.kwargs
        assert kwargs["credential_id"] == "cred-1"

    def test_initiate_does_not_leak_upstream_error_text(self):
        handler = MagicMock()
        handler.handle_default_scopes.return_value = []
        handler.initiate_device_auth = AsyncMock(
            side_effect=RuntimeError("401 {'secret_hint': 'client_id lwlpk_xyz'}")
        )

        p1, p2, p3, p4 = self._patched(handler, MagicMock())
        with p1, p2, p3, p4:
            response = client.post(f"/{self.PROVIDER}/device-auth/initiate")

        assert response.status_code == 502
        assert "lwlpk_xyz" not in response.text

    def test_poll_rejects_an_unknown_state_token(self):
        handler = MagicMock()
        mock_mgr = MagicMock()
        mock_mgr.store.peek_state_token = AsyncMock(return_value=None)

        p1, p2, p3, p4 = self._patched(handler, mock_mgr)
        with p1, p2, p3, p4:
            response = client.post(
                f"/{self.PROVIDER}/device-auth/poll",
                json={"state_token": "not-a-real-token"},
            )

        assert response.status_code == 400

    def test_poll_rejects_a_non_device_flow_state_token(self):
        """A plain OAuth state token has no device code and must not be usable."""
        handler = MagicMock()
        mock_mgr = MagicMock()
        mock_mgr.store.peek_state_token = AsyncMock(return_value=self._state({}))

        p1, p2, p3, p4 = self._patched(handler, mock_mgr)
        with p1, p2, p3, p4:
            response = client.post(
                f"/{self.PROVIDER}/device-auth/poll",
                json={"state_token": "state-token"},
            )

        assert response.status_code == 400

    def test_pending_poll_does_not_consume_the_state_token(self):
        """`peek` is non-consuming so the loop can poll for the full 10 minutes."""
        from backend.integrations.oauth.device_base import DeviceAuthPollResult

        handler = MagicMock()
        handler.poll_for_tokens = AsyncMock(
            return_value=DeviceAuthPollResult(status="pending")
        )

        mock_mgr = MagicMock()
        mock_mgr.store.peek_state_token = AsyncMock(return_value=self._state())
        mock_mgr.store.consume_state_token = AsyncMock()

        p1, p2, p3, p4 = self._patched(handler, mock_mgr)
        with p1, p2, p3, p4:
            for _ in range(3):
                response = client.post(
                    f"/{self.PROVIDER}/device-auth/poll",
                    json={"state_token": "state-token"},
                )
                assert response.status_code == 200
                assert response.json()["status"] == "pending"

        mock_mgr.store.consume_state_token.assert_not_awaited()

    def test_poll_race_loser_does_not_create_a_second_credential(
        self, resume_after_reconnect: MagicMock
    ):
        """Two polls can both see an approval; only the one that consumes wins.

        `consume_state_token` returning None means another poll already handled
        this terminal state -- storing credentials anyway would duplicate them
        for a single authorization.
        """
        from backend.data.model import OAuth2Credentials
        from backend.integrations.oauth.device_base import DeviceAuthPollResult

        handler = MagicMock()
        handler.handle_default_scopes.side_effect = lambda scopes: scopes
        handler.poll_for_tokens = AsyncMock(
            return_value=DeviceAuthPollResult(
                status="approved",
                credentials=OAuth2Credentials(
                    provider="stripe_link",
                    access_token=SecretStr("at"),
                    refresh_token=SecretStr("rt"),
                    scopes=["userinfo:read"],
                    title="Stripe Link",
                ),
            )
        )

        mock_mgr = MagicMock()
        mock_mgr.store.peek_state_token = AsyncMock(return_value=self._state())
        mock_mgr.store.consume_state_token = AsyncMock(return_value=None)

        with (
            patch.object(router, "dependencies", []),
            patch(
                "backend.api.features.integrations.router._get_device_auth_handler",
                return_value=handler,
            ),
            patch("backend.api.features.integrations.router.creds_manager", mock_mgr),
            patch(
                "backend.api.features.integrations.router._throttle_upstream",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "backend.api.features.integrations.router._merge_or_create_credential",
                new=AsyncMock(),
            ) as mock_merge,
        ):
            response = client.post(
                f"/{self.PROVIDER}/device-auth/poll",
                json={"state_token": "state-token"},
            )

        assert response.status_code == 200
        # The winner handled this grant, so the loser must not store a second
        # credential. It reports the approval without one — a first-time grant
        # has no credential id to look the stored one up by, and answering
        # `pending` would send the client back to a state token the winner has
        # already consumed, where the next poll 400s.
        assert response.json()["status"] == "approved"
        assert response.json()["credentials"] is None
        mock_merge.assert_not_awaited()
        resume_after_reconnect.assert_not_called()

    def test_poll_does_not_leak_upstream_error_text(self):
        handler = MagicMock()
        handler.poll_for_tokens = AsyncMock(
            side_effect=RuntimeError("500 {'trace': 'internal-host-1.link.com'}")
        )

        mock_mgr = MagicMock()
        mock_mgr.store.peek_state_token = AsyncMock(return_value=self._state())

        p1, p2, p3, p4 = self._patched(handler, mock_mgr)
        with p1, p2, p3, p4:
            response = client.post(
                f"/{self.PROVIDER}/device-auth/poll",
                json={"state_token": "state-token"},
            )

        assert response.status_code == 502
        assert "internal-host-1" not in response.text

    def test_poll_stores_the_credential_on_the_winning_approval(
        self, resume_after_reconnect: MagicMock
    ):
        """The primary success path: consume wins, credential is stored.

        Every other approved-status test here makes `consume_state_token`
        return None to exercise the race loser, so the path that actually
        stores a credential -- and the scope un-flatten below it -- had no
        coverage at all.
        """
        from backend.data.model import OAuth2Credentials
        from backend.integrations.oauth.device_base import DeviceAuthPollResult

        stored = OAuth2Credentials(
            provider="stripe_link",
            access_token=SecretStr("tok-access-do-not-leak"),
            refresh_token=SecretStr("tok-refresh-do-not-leak"),
            # Link returns RFC 6749 space-delimited scopes; the router
            # un-flattens them so scope checks compare like with like.
            scopes=["userinfo:read payment_methods.agentic"],
            title="Stripe Link",
        )
        handler = MagicMock()
        handler.handle_default_scopes.side_effect = lambda scopes: scopes
        handler.poll_for_tokens = AsyncMock(
            return_value=DeviceAuthPollResult(status="approved", credentials=stored)
        )

        mock_mgr = MagicMock()
        mock_mgr.store.peek_state_token = AsyncMock(return_value=self._state())
        mock_mgr.store.consume_state_token = AsyncMock(return_value=self._state())

        with (
            patch.object(router, "dependencies", []),
            patch(
                "backend.api.features.integrations.router._get_device_auth_handler",
                return_value=handler,
            ),
            patch("backend.api.features.integrations.router.creds_manager", mock_mgr),
            patch(
                "backend.api.features.integrations.router._throttle_upstream",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "backend.api.features.integrations.router._merge_or_create_credential",
                new=AsyncMock(side_effect=lambda *a, **kw: a[2]),
            ) as mock_merge,
        ):
            response = client.post(
                f"/{self.PROVIDER}/device-auth/poll",
                json={"state_token": "state-token"},
            )

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "approved"
        assert body["credentials"] is not None
        mock_merge.assert_awaited()
        # The space-delimited scope string is split before storage.
        assert stored.scopes == ["userinfo:read", "payment_methods.agentic"]
        # And no secret rides along in the response.
        assert "do-not-leak" not in response.text
        # Only the winner resumes the scheduled chats this connect fixes.
        resume_after_reconnect.assert_called_once_with(JWT_USER_ID, "stripe_link")

    def test_poll_maps_a_missing_user_row_to_an_invalid_token(self):
        """A caller with no backend User row raises a Prisma RecordNotFound in
        `peek_state_token`. That used to surface as a 500 carrying raw DB text,
        inconsistent with `initiate`, which already returns a clean message."""
        handler = MagicMock()
        mock_mgr = MagicMock()
        mock_mgr.store.peek_state_token = AsyncMock(
            side_effect=RuntimeError(
                "An operation failed because it depends on one or more records "
                "that were required but not found. Expected a record, found none."
            )
        )

        p1, p2, p3, p4 = self._patched(handler, mock_mgr)
        with p1, p2, p3, p4:
            response = client.post(
                f"/{self.PROVIDER}/device-auth/poll",
                json={"state_token": "state-token"},
            )

        assert response.status_code == 400
        assert "Expected a record" not in response.text

    def test_every_state_operation_is_scoped_to_the_authenticated_user(self):
        """User scoping is the whole authorization control on these endpoints.

        Every other test here hands `creds_manager` a bare MagicMock and never
        checks which user id reached the store, so a regression that passed a
        constant — or dropped the argument — would leave the suite green.
        """
        from backend.integrations.oauth.device_base import DeviceAuthPollResult

        handler = MagicMock()
        handler.handle_default_scopes.return_value = ["userinfo:read"]
        handler.initiate_device_auth = AsyncMock(return_value=self._initiation())
        handler.poll_for_tokens = AsyncMock(
            return_value=DeviceAuthPollResult(status="pending")
        )

        mock_mgr = MagicMock()
        mock_mgr.store.store_state_token = AsyncMock(return_value=("tok", "v"))
        mock_mgr.store.peek_state_token = AsyncMock(return_value=self._state())

        p1, p2, p3, p4 = self._patched(handler, mock_mgr)
        with p1, p2, p3, p4:
            client.post(f"/{self.PROVIDER}/device-auth/initiate")
            client.post(
                f"/{self.PROVIDER}/device-auth/poll",
                json={"state_token": "state-token"},
            )

        authenticated = mock_mgr.store.store_state_token.await_args.kwargs["user_id"]
        assert authenticated == JWT_USER_ID
        # peek is positional: (user_id, token, provider)
        assert mock_mgr.store.peek_state_token.await_args.args[0] == JWT_USER_ID

    def test_one_user_cannot_poll_another_users_state_token(self):
        """The store scopes by user, so a token belonging to someone else reads
        as absent rather than as someone else's flow."""
        handler = MagicMock()
        mock_mgr = MagicMock()
        # What the store returns for a token that is not this user's.
        mock_mgr.store.peek_state_token = AsyncMock(return_value=None)

        p1, p2, p3, p4 = self._patched(handler, mock_mgr)
        with p1, p2, p3, p4:
            response = client.post(
                f"/{self.PROVIDER}/device-auth/poll",
                json={"state_token": "another-users-token"},
            )

        assert response.status_code == 400
        assert mock_mgr.store.peek_state_token.await_args.args[0] == JWT_USER_ID
        # And the provider is never contacted for a token we could not place.
        handler.poll_for_tokens.assert_not_called()

    def test_the_throttle_holds_callers_to_the_provider_interval(self):
        """Every call drives the provider under one public client id shared by
        the whole platform, so a single looping account can get Stripe Link
        connect throttled for everyone. Covered here rather than in the other
        tests, which switch it off so they can drive the same user twice."""
        from backend.integrations.oauth.device_base import DeviceAuthPollResult

        handler = MagicMock()
        handler.poll_for_tokens = AsyncMock(
            return_value=DeviceAuthPollResult(status="pending")
        )
        mock_mgr = MagicMock()
        mock_mgr.store.peek_state_token = AsyncMock(return_value=self._state())

        with (
            patch.object(router, "dependencies", []),
            patch(
                "backend.api.features.integrations.router._get_device_auth_handler",
                return_value=handler,
            ),
            patch("backend.api.features.integrations.router.creds_manager", mock_mgr),
            patch(
                "backend.api.features.integrations.router._throttle_upstream",
                new=AsyncMock(return_value=True),
            ),
        ):
            poll = client.post(
                f"/{self.PROVIDER}/device-auth/poll",
                json={"state_token": "state-token"},
            )
            initiate = client.post(f"/{self.PROVIDER}/device-auth/initiate")

        # RFC 8628's own vocabulary, and the provider is never contacted.
        assert poll.status_code == 200
        assert poll.json()["status"] == "slow_down"
        handler.poll_for_tokens.assert_not_called()

        assert initiate.status_code == 429

    async def test_the_throttle_fails_open_when_redis_is_unreachable(self):
        """It protects an upstream client id; it must never be the reason a
        request fails or hangs."""
        import backend.api.features.integrations.router as router_module

        with patch(
            "backend.data.redis_client.get_redis_async",
            new=AsyncMock(side_effect=ConnectionError("redis down")),
        ):
            throttled = await router_module._throttle_upstream(
                TEST_USER_ID, ProviderName.STRIPE_LINK, 5, scope="poll", flow="f"
            )

        assert throttled is False

    async def test_initiate_and_poll_do_not_share_a_throttle_key(self):
        """A live poll loop must not lock out starting a new flow.

        Both endpoints claimed one key, and poll re-claims its key every
        `interval` seconds with the same TTL — so the key never expired and
        initiate returned 429 for as long as any flow was open. Leaving a
        dialog open while approving on a phone is the intended behaviour, and
        it blocked every other surface, including cancel-and-retry.
        """
        import backend.api.features.integrations.router as router_module

        claimed: dict[str, int] = {}

        class _Redis:
            async def set(self, key, value, ex=None, nx=False):
                if nx and key in claimed:
                    return None
                claimed[key] = ex
                return True

        with patch(
            "backend.data.redis_client.get_redis_async",
            new=AsyncMock(return_value=_Redis()),
        ):
            first_poll = await router_module._throttle_upstream(
                TEST_USER_ID, ProviderName.STRIPE_LINK, 5, scope="poll", flow="flow-a"
            )
            # A poll loop is live; starting a flow must still be allowed.
            initiate = await router_module._throttle_upstream(
                TEST_USER_ID, ProviderName.STRIPE_LINK, 3, scope="initiate"
            )
            # And each scope still throttles itself.
            second_poll = await router_module._throttle_upstream(
                TEST_USER_ID, ProviderName.STRIPE_LINK, 5, scope="poll", flow="flow-a"
            )
            # A *different* flow must not be starved by the first one's window.
            other_flow = await router_module._throttle_upstream(
                TEST_USER_ID, ProviderName.STRIPE_LINK, 5, scope="poll", flow="flow-b"
            )

        assert first_poll is False
        assert initiate is False, "an active poll loop blocked initiate"
        assert second_poll is True
        assert other_flow is False, "a second concurrent flow was starved"
        assert len(claimed) == 3, claimed

    async def test_an_unstorable_grant_is_revoked_not_left_live(self):
        """The device code is spent by the time the store runs, so the state
        token cannot be replayed to retry. Handing the authorization back is
        the only way to avoid a live grant with no local record of it."""
        from backend.data.model import OAuth2Credentials
        from backend.integrations.oauth.device_base import DeviceAuthPollResult

        issued = OAuth2Credentials(
            provider="stripe_link",
            access_token=SecretStr("at"),
            refresh_token=SecretStr("rt"),
            scopes=["userinfo:read"],
            title="Stripe Link",
        )
        handler = MagicMock()
        handler.handle_default_scopes.side_effect = lambda scopes: scopes
        handler.poll_for_tokens = AsyncMock(
            return_value=DeviceAuthPollResult(status="approved", credentials=issued)
        )
        handler.revoke_tokens = AsyncMock(return_value=True)

        mock_mgr = MagicMock()
        mock_mgr.store.peek_state_token = AsyncMock(return_value=self._state())
        mock_mgr.store.consume_state_token = AsyncMock(return_value=self._state())

        with (
            patch.object(router, "dependencies", []),
            patch(
                "backend.api.features.integrations.router._get_device_auth_handler",
                return_value=handler,
            ),
            patch("backend.api.features.integrations.router.creds_manager", mock_mgr),
            patch(
                "backend.api.features.integrations.router._throttle_upstream",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "backend.api.features.integrations.router._merge_or_create_credential",
                new=AsyncMock(side_effect=RuntimeError("db down")),
            ),
        ):
            with pytest.raises(Exception):
                client.post(
                    f"/{self.PROVIDER}/device-auth/poll",
                    json={"state_token": "state-token"},
                )

        handler.revoke_tokens.assert_awaited_once_with(issued)

    def test_the_race_loser_reports_this_grants_credential_not_the_newest(self):
        """`get_creds_by_provider` has no ordering contract, and a merged
        re-auth keeps its position — so picking the last entry could hand the
        connect modal a different wallet than the user approved."""
        from backend.integrations.oauth.device_base import DeviceAuthPollResult

        handler = MagicMock()
        handler.poll_for_tokens = AsyncMock(
            return_value=DeviceAuthPollResult(status="approved")
        )

        state = self._state()
        state.credential_id = "the-right-wallet"

        mock_mgr = MagicMock()
        mock_mgr.store.peek_state_token = AsyncMock(return_value=state)
        mock_mgr.store.consume_state_token = AsyncMock(return_value=None)
        mock_mgr.store.get_creds_by_id = AsyncMock(
            return_value=_make_oauth2_cred("the-right-wallet", "stripe_link")
        )

        p1, p2, p3, p4 = self._patched(handler, mock_mgr)
        with p1, p2, p3, p4:
            response = client.post(
                f"/{self.PROVIDER}/device-auth/poll",
                json={"state_token": "state-token"},
            )

        assert response.status_code == 200
        mock_mgr.store.get_creds_by_id.assert_awaited_once_with(
            JWT_USER_ID, "the-right-wallet"
        )
        # And never the "newest for this provider" shortcut.
        mock_mgr.store.get_creds_by_provider.assert_not_called()


class TestAyrshareSSOURL:
    """The builder's connect button, now on the shared provisioning path."""

    def test_returns_the_link(self):
        link = MagicMock(url="https://sso", expires_at=datetime.now(timezone.utc))
        with patch(
            "backend.api.features.integrations.router.get_ayrshare_sso_link",
            AsyncMock(return_value=link),
        ) as get_link:
            response = client.get("/ayrshare/sso_url")

        assert response.status_code == 200
        assert response.json()["sso_url"] == "https://sso"
        assert get_link.await_args.args[0] == JWT_USER_ID

    def test_not_configured_is_500(self):
        with patch(
            "backend.api.features.integrations.router.get_ayrshare_sso_link",
            AsyncMock(side_effect=AyrshareNotConfiguredError("not configured")),
        ):
            response = client.get("/ayrshare/sso_url")

        assert response.status_code == 500

    def test_failed_provisioning_is_502(self):
        with patch(
            "backend.api.features.integrations.router.get_ayrshare_sso_link",
            AsyncMock(side_effect=AyrshareProvisioningError("Failed to generate JWT")),
        ):
            response = client.get("/ayrshare/sso_url")

        assert response.status_code == 502
        assert response.json()["detail"] == "Failed to generate JWT"


class TestNativeLogin:
    def _login(self, params: dict):
        handler = MagicMock()
        handler.get_login_url.return_value = "https://github.com/login/oauth/authorize"
        with (
            patch(
                "backend.api.features.integrations.router._get_provider_oauth_handler",
                return_value=handler,
            ),
            patch("backend.api.features.integrations.router.creds_manager") as mock_mgr,
        ):
            mock_mgr.store.store_state_token = AsyncMock(return_value=("tok", "v"))
            response = client.get("/github/login", params=params)
        return response, mock_mgr.store.store_state_token.await_args

    def test_native_client_asks_for_a_native_state(self):
        response, call = self._login({"client": "native"})

        assert response.status_code == 200
        assert call.kwargs["native"] is True

    def test_web_login_keeps_the_plain_state(self):
        response, call = self._login({})

        assert response.status_code == 200
        assert call.kwargs["native"] is False

    def test_unknown_client_is_rejected(self):
        response, _ = self._login({"client": "desktop"})

        assert response.status_code == 422
