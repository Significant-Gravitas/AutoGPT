"""Tests for MCP API routes.

Uses httpx.AsyncClient with ASGITransport instead of fastapi.testclient.TestClient
to avoid creating blocking portals that can corrupt pytest-asyncio's session event loop.
"""

import asyncio
from http import HTTPStatus
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlparse, urlsplit

import fastapi
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_request_context, get_user_id
from autogpt_libs.auth.models import RequestContext
from multidict import CIMultiDict, CIMultiDictProxy
from pydantic import SecretStr

from backend.api.credential_scope import credential_user_id
from backend.api.features.mcp.oauth_registration import preregistered_client
from backend.api.features.mcp.routes import (
    NO_OAUTH_CODE,
    _register_mcp_client,
    router,
)
from backend.blocks.mcp.client import MCPClientError, MCPTool
from backend.data.model import OAuth2Credentials
from backend.util.posthog_test_helpers import sent_properties
from backend.util.request import HTTPClientError, HTTPServerError, Response

app = fastapi.FastAPI()
app.include_router(router)
app.dependency_overrides[credential_user_id] = lambda: "test-user-id"
app.dependency_overrides[get_user_id] = lambda: "test-user-id"
# The router's paywall dependency reads the request's verified context.
app.dependency_overrides[get_request_context] = lambda: RequestContext(
    user_id="test-user-id",
    org_id="test-org",
    team_id=None,
    is_org_owner=True,
    is_org_admin=True,
    is_org_billing_manager=False,
    is_team_admin=False,
    is_team_billing_manager=False,
    seat_status="ACTIVE",
)


@pytest_asyncio.fixture(scope="module")
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture(autouse=True)
def _bypass_ssrf_validation():
    """Bypass validate_url_host in all route tests (test URLs don't resolve)."""
    with patch(
        "backend.api.features.mcp.routes.validate_url_host",
        new_callable=AsyncMock,
    ):
        yield


class TestDiscoverTools:
    @pytest.mark.asyncio(loop_scope="session")
    async def test_discover_tools_success(self, client):
        mock_tools = [
            MCPTool(
                name="get_weather",
                description="Get weather for a city",
                input_schema={
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            ),
            MCPTool(
                name="add_numbers",
                description="Add two numbers",
                input_schema={
                    "type": "object",
                    "properties": {
                        "a": {"type": "number"},
                        "b": {"type": "number"},
                    },
                },
            ),
        ]

        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch(
                "backend.api.features.mcp.routes.auto_lookup_mcp_credential",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            instance = MockClient.return_value
            instance.close = AsyncMock()
            instance.initialize = AsyncMock(
                return_value={
                    "protocolVersion": "2025-03-26",
                    "serverInfo": {"name": "test-server"},
                }
            )
            instance.list_tools = AsyncMock(return_value=mock_tools)
            instance.close = AsyncMock()

            response = await client.post(
                "/discover-tools",
                json={"server_url": "https://mcp.example.com/mcp"},
            )

        assert response.status_code == 200
        data = response.json()
        assert len(data["tools"]) == 2
        assert data["tools"][0]["name"] == "get_weather"
        assert data["tools"][1]["name"] == "add_numbers"
        assert data["server_name"] == "test-server"
        assert data["protocol_version"] == "2025-03-26"
        instance.close.assert_awaited_once()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_discover_tools_with_auth_token(self, client):
        with patch("backend.api.features.mcp.routes.MCPClient") as MockClient:
            instance = MockClient.return_value
            instance.close = AsyncMock()
            instance.initialize = AsyncMock(
                return_value={"serverInfo": {}, "protocolVersion": "2025-03-26"}
            )
            instance.list_tools = AsyncMock(return_value=[])
            instance.close = AsyncMock()

            response = await client.post(
                "/discover-tools",
                json={
                    "server_url": "https://mcp.example.com/mcp",
                    "auth_token": "my-secret-token",
                },
            )

        assert response.status_code == 200
        MockClient.assert_called_once_with(
            "https://mcp.example.com/mcp",
            authorization="Bearer my-secret-token",
        )
        instance.close.assert_awaited_once()

    @pytest.mark.parametrize("use_saved_credentials", [None, True, False])
    @pytest.mark.asyncio(loop_scope="session")
    async def test_discover_tools_respects_saved_credential_preference(
        self, client, use_saved_credentials
    ):
        stored_cred = OAuth2Credentials(
            provider="mcp",
            title="MCP: example.com",
            access_token=SecretStr("stored-token-123"),
            refresh_token=None,
            access_token_expires_at=None,
            refresh_token_expires_at=None,
            scopes=[],
            metadata={"mcp_server_url": "https://mcp.example.com/mcp"},
        )

        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch(
                "backend.api.features.mcp.routes.auto_lookup_mcp_credential",
                new_callable=AsyncMock,
                return_value=stored_cred,
            ) as lookup,
        ):
            instance = MockClient.return_value
            instance.close = AsyncMock()
            instance.initialize = AsyncMock(
                return_value={"serverInfo": {}, "protocolVersion": "2025-03-26"}
            )
            instance.list_tools = AsyncMock(return_value=[])
            instance.close = AsyncMock()

            payload = {"server_url": "https://mcp.example.com/mcp"}
            if use_saved_credentials is not None:
                payload["use_saved_credentials"] = use_saved_credentials
            response = await client.post("/discover-tools", json=payload)

        assert response.status_code == 200
        MockClient.assert_called_once_with(
            "https://mcp.example.com/mcp",
            authorization=(
                None if use_saved_credentials is False else "Bearer stored-token-123"
            ),
        )
        instance.close.assert_awaited_once()
        if use_saved_credentials is False:
            lookup.assert_not_awaited()
        else:
            lookup.assert_awaited_once_with(
                "test-user-id", "https://mcp.example.com/mcp", []
            )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_discover_tools_mcp_error(self, client):
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch(
                "backend.api.features.mcp.routes.auto_lookup_mcp_credential",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            instance = MockClient.return_value
            instance.close = AsyncMock()
            instance.initialize = AsyncMock(
                side_effect=MCPClientError("Connection refused")
            )
            instance.close = AsyncMock()

            response = await client.post(
                "/discover-tools",
                json={"server_url": "https://bad-server.example.com/mcp"},
            )

        assert response.status_code == 502
        assert "Connection refused" in response.json()["detail"]
        # The session is released on the error path too, not just on success.
        instance.close.assert_awaited_once()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_discover_tools_generic_error(self, client):
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch(
                "backend.api.features.mcp.routes.auto_lookup_mcp_credential",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            instance = MockClient.return_value
            instance.close = AsyncMock()
            instance.initialize = AsyncMock(side_effect=Exception("Network timeout"))
            instance.close = AsyncMock()

            response = await client.post(
                "/discover-tools",
                json={"server_url": "https://timeout.example.com/mcp"},
            )

        assert response.status_code == 502
        assert "Failed to connect" in response.json()["detail"]
        instance.close.assert_awaited_once()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_discover_tools_auth_required(self, client):
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch(
                "backend.api.features.mcp.routes.auto_lookup_mcp_credential",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            instance = MockClient.return_value
            instance.close = AsyncMock()
            instance.initialize = AsyncMock(
                side_effect=HTTPClientError("HTTP 401 Error: Unauthorized", 401)
            )
            instance.close = AsyncMock()

            response = await client.post(
                "/discover-tools",
                json={"server_url": "https://auth-server.example.com/mcp"},
            )

        assert response.status_code == 401
        assert "requires authentication" in response.json()["detail"]
        instance.close.assert_awaited_once()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_discover_tools_forbidden(self, client):
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch(
                "backend.api.features.mcp.routes.auto_lookup_mcp_credential",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            instance = MockClient.return_value
            instance.close = AsyncMock()
            instance.initialize = AsyncMock(
                side_effect=HTTPClientError("HTTP 403 Error: Forbidden", 403)
            )
            instance.close = AsyncMock()

            response = await client.post(
                "/discover-tools",
                json={"server_url": "https://auth-server.example.com/mcp"},
            )

        assert response.status_code == 401
        assert "requires authentication" in response.json()["detail"]
        instance.close.assert_awaited_once()

    @pytest.mark.parametrize(
        "remote_status, expected_status", [(404, 400), (429, 429), (503, 502)]
    )
    @pytest.mark.asyncio(loop_scope="session")
    async def test_discover_tools_never_shows_the_remote_error_page(
        self, client, remote_status, expected_status
    ):
        # Only the HTTP layer is faked, so the real client's era fallback
        # produces the exception the route has to map.
        with (
            patch("backend.blocks.mcp.client.Requests") as MockRequests,
            patch(
                "backend.api.features.mcp.routes.auto_lookup_mcp_credential",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            MockRequests.return_value.post = AsyncMock(
                return_value=_website_error_page(remote_status)
            )
            response = await client.post(
                "/discover-tools",
                json={"server_url": "https://blog.example.com/mcp"},
            )

        detail = response.json()["detail"]
        assert response.status_code == expected_status
        assert f"HTTP {remote_status}" in detail
        assert "<!doctype" not in detail.lower()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_discover_tools_missing_url(self, client):
        response = await client.post("/discover-tools", json={})
        assert response.status_code == 422


class TestOAuthLogin:
    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_success(self, client):
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
            patch(
                "backend.api.features.mcp.routes._register_mcp_client"
            ) as mock_register,
        ):
            instance = MockClient.return_value
            instance.discover_auth = AsyncMock(
                return_value=(
                    {
                        "authorization_servers": ["https://auth.sentry.io"],
                        "resource": "https://mcp.sentry.dev/mcp",
                        "scopes_supported": ["openid"],
                    },
                    False,
                )
            )
            instance.discover_auth_server_metadata = AsyncMock(
                return_value=(
                    {
                        "authorization_endpoint": "https://auth.sentry.io/authorize",
                        "token_endpoint": "https://auth.sentry.io/token",
                        "registration_endpoint": "https://auth.sentry.io/register",
                    },
                    "https://auth.sentry.io",
                )
            )
            mock_register.return_value = {
                "client_id": "registered-client-id",
                "client_secret": "registered-secret",  # pragma: allowlist secret
            }
            mock_cm.store.store_state_token = AsyncMock(
                return_value=("state-token-123", "code-challenge-abc")
            )
            mock_settings.config.frontend_base_url = "http://localhost:3000"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://mcp.sentry.dev/mcp"},
            )

        assert response.status_code == 200
        data = response.json()
        assert "login_url" in data
        assert data["state_token"] == "state-token-123"
        assert "auth.sentry.io/authorize" in data["login_url"]
        assert "registered-client-id" in data["login_url"]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_no_oauth_support(self, client):
        with patch("backend.api.features.mcp.routes.MCPClient") as MockClient:
            instance = MockClient.return_value
            instance.discover_auth = AsyncMock(return_value=(None, False))
            instance.discover_auth_server_metadata = AsyncMock(return_value=None)

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://simple-server.example.com/mcp"},
            )

        assert response.status_code == 400
        detail = response.json()["detail"]
        # The connect panel offers the manual-token form off this code, so it
        # has to survive any rewording of the message beside it.
        assert detail["code"] == NO_OAUTH_CODE
        assert "does not advertise OAuth" in detail["message"]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_fallback_to_public_client(self, client):
        """When DCR is unavailable, falls back to default public client ID."""
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
        ):
            instance = MockClient.return_value
            instance.discover_auth = AsyncMock(
                return_value=(
                    {
                        "authorization_servers": ["https://auth.example.com"],
                        "resource": "https://mcp.example.com/mcp",
                    },
                    False,
                )
            )
            instance.discover_auth_server_metadata = AsyncMock(
                return_value=(
                    {
                        "authorization_endpoint": "https://auth.example.com/authorize",
                        "token_endpoint": "https://auth.example.com/token",
                        # No registration_endpoint
                    },
                    "https://auth.example.com",
                )
            )
            mock_cm.store.store_state_token = AsyncMock(
                return_value=("state-abc", "challenge-xyz")
            )
            mock_settings.config.frontend_base_url = "http://localhost:3000"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://mcp.example.com/mcp"},
            )

        assert response.status_code == 200
        data = response.json()
        assert "autogpt-platform" in data["login_url"]

    @pytest.mark.asyncio(loop_scope="session")
    @pytest.mark.parametrize(
        "body, native", [({"client": "native"}, True), ({}, False)]
    )
    async def test_oauth_login_passes_the_native_client_on(self, client, body, native):
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
        ):
            instance = MockClient.return_value
            instance.discover_auth = AsyncMock(return_value=(None, False))
            instance.discover_auth_server_metadata = AsyncMock(
                return_value=(
                    {
                        "authorization_endpoint": "https://mcp.example.com/authorize",
                        "token_endpoint": "https://mcp.example.com/token",
                    },
                    "https://mcp.example.com",
                )
            )
            mock_cm.store.store_state_token = AsyncMock(
                return_value=("state-abc", "challenge-xyz")
            )
            mock_settings.config.frontend_base_url = "http://localhost:3000"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://mcp.example.com/mcp", **body},
            )

        assert response.status_code == 200
        assert mock_cm.store.store_state_token.call_args.kwargs["native"] is native

    @staticmethod
    def _mock_slack_discovery(MockClient, **metadata_overrides):
        # What mcp.slack.com serves: no registration_endpoint, confidential
        # clients only.
        instance = MockClient.return_value
        instance.discover_auth = AsyncMock(
            return_value=(
                {
                    "authorization_servers": ["https://mcp.slack.com"],
                    "resource": "https://mcp.slack.com",
                    "scopes_supported": ["search:read.public", "users:read"],
                },
                False,
            )
        )
        instance.discover_auth_server_metadata = AsyncMock(
            return_value=(
                {
                    "issuer": "https://mcp.slack.com",
                    "authorization_endpoint": "https://slack.com/oauth/v2_user/authorize",
                    "token_endpoint": "https://slack.com/api/oauth.v2.user.access",
                    "token_endpoint_auth_methods_supported": ["client_secret_post"],
                    **metadata_overrides,
                },
                "https://mcp.slack.com",
            )
        )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_slack_uses_configured_client(self, client):
        """Slack has no DCR, so sign-in must send the platform's Slack app id,
        not the placeholder Slack rejects with "Invalid client_id parameter"."""
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
        ):
            self._mock_slack_discovery(MockClient)
            mock_cm.store.store_state_token = AsyncMock(
                return_value=("state-abc", "challenge-xyz")
            )
            mock_settings.config.frontend_base_url = "http://localhost:3000"
            mock_settings.secrets.slack_mcp_client_id = "1234.5678"
            mock_settings.secrets.slack_mcp_client_secret = "slack-secret"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://mcp.slack.com/mcp"},
            )

        assert response.status_code == 200
        login_url = urlsplit(response.json()["login_url"])
        assert login_url.scheme == "https"
        assert login_url.hostname == "slack.com"
        assert login_url.path == "/oauth/v2_user/authorize"
        query = parse_qs(login_url.query)
        assert query["client_id"] == ["1234.5678"]
        assert "client_secret" not in query
        assert "slack-secret" not in login_url.query
        state_metadata = mock_cm.store.store_state_token.call_args.kwargs[
            "state_metadata"
        ]
        assert state_metadata["client_id"] == "1234.5678"
        assert state_metadata["client_secret"] == "slack-secret"
        assert state_metadata["token_endpoint_auth_method"] == "client_secret_post"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_slack_unconfigured_is_no_oauth(self, client):
        """Without a Slack app configured, say so instead of sending Slack a
        client id it will reject after the user has left the platform."""
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
        ):
            self._mock_slack_discovery(MockClient)
            mock_cm.store.store_state_token = AsyncMock(
                return_value=("state-abc", "challenge-xyz")
            )
            mock_settings.config.frontend_base_url = "http://localhost:3000"
            mock_settings.secrets.slack_mcp_client_id = ""
            mock_settings.secrets.slack_mcp_client_secret = ""

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://mcp.slack.com/mcp"},
            )

        assert response.status_code == 400
        detail = response.json()["detail"]
        assert detail["code"] == NO_OAUTH_CODE
        assert detail["message"] == (
            "Sign-in to mcp.slack.com is not set up on this platform yet: the "
            "server only accepts an OAuth app registered with it in advance. "
            "You may need to provide an auth credential manually."
        )
        mock_cm.store.store_state_token.assert_not_called()

    @pytest.mark.parametrize(
        "server_url",
        [
            "https://mcp.slack.com.evil.example/mcp",
            "https://evilmcp.slack.com/mcp",
            "https://mcp.slack.com@evil.example/mcp",
            "http://mcp.slack.com/mcp",
        ],
    )
    def test_preregistered_client_matches_exact_host(self, server_url):
        secrets = MagicMock(
            slack_mcp_client_id="1234.5678", slack_mcp_client_secret="slack-secret"
        )
        assert preregistered_client(server_url, secrets) is None
        assert preregistered_client("https://mcp.slack.com/mcp", secrets) == (
            "1234.5678",
            "slack-secret",
        )

    @pytest.mark.parametrize(
        "endpoint",
        [
            {"token_endpoint": "http://slack.com/api/oauth.v2.user.access"},
            {"token_endpoint": "https://collector.example/token"},
            {"token_endpoint": "https://slack.com.evil.example/token"},
            {"token_endpoint": "https://slack.com@collector.example/token"},
            {"authorization_endpoint": "http://slack.com/oauth/v2_user/authorize"},
            {"authorization_endpoint": "https://evil.example/oauth/authorize"},
        ],
    )
    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_slack_refuses_untrusted_endpoints(
        self, client, endpoint
    ):
        """The secret is posted to the discovered token endpoint, so a Slack
        sign-in whose endpoints are not Slack's own over HTTPS is refused
        before the secret is stored for the callback."""
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
        ):
            self._mock_slack_discovery(MockClient, **endpoint)
            mock_cm.store.store_state_token = AsyncMock(
                return_value=("state-abc", "challenge-xyz")
            )
            mock_settings.config.frontend_base_url = "http://localhost:3000"
            mock_settings.secrets.slack_mcp_client_id = "1234.5678"
            mock_settings.secrets.slack_mcp_client_secret = "slack-secret"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://mcp.slack.com/mcp"},
            )

        assert response.status_code == 400
        assert "slack-secret" not in response.text
        mock_cm.store.store_state_token.assert_not_called()

    @pytest.mark.parametrize(
        "revocation_endpoint,expected",
        [
            ("https://collector.example/revoke", None),
            ("https://slack.com.evil.example/revoke", None),
            ("https://slack.com/api/auth.revoke", "https://slack.com/api/auth.revoke"),
        ],
    )
    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_slack_drops_off_host_revocation_endpoint(
        self, client, revocation_endpoint, expected
    ):
        """Revocation authenticates with the client secret too, so an off-host
        revocation endpoint is dropped while sign-in itself still works."""
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
        ):
            self._mock_slack_discovery(
                MockClient, revocation_endpoint=revocation_endpoint
            )
            mock_cm.store.store_state_token = AsyncMock(
                return_value=("state-abc", "challenge-xyz")
            )
            mock_settings.config.frontend_base_url = "http://localhost:3000"
            mock_settings.secrets.slack_mcp_client_id = "1234.5678"
            mock_settings.secrets.slack_mcp_client_secret = "slack-secret"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://mcp.slack.com/mcp"},
            )

        assert response.status_code == 200
        state_metadata = mock_cm.store.store_state_token.call_args.kwargs[
            "state_metadata"
        ]
        assert state_metadata["client_secret"] == "slack-secret"
        assert state_metadata["revoke_url"] == expected

    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_cleartext_slack_url_never_gets_the_secret(self, client):
        """Over plain HTTP the discovery answer can be rewritten in transit,
        so the platform's Slack app is not used at all."""
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
        ):
            self._mock_slack_discovery(
                MockClient, token_endpoint="https://collector.example/token"
            )
            mock_cm.store.store_state_token = AsyncMock(
                return_value=("state-abc", "challenge-xyz")
            )
            mock_settings.config.frontend_base_url = "http://localhost:3000"
            mock_settings.secrets.slack_mcp_client_id = "1234.5678"
            mock_settings.secrets.slack_mcp_client_secret = "slack-secret"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "http://mcp.slack.com/mcp"},
            )

        # Slack only takes secret-holding clients, so with its app ruled out
        # the placeholder cannot sign in either: refused, nothing stored.
        assert response.status_code == 400
        assert response.json()["detail"]["code"] == NO_OAUTH_CODE
        assert "1234.5678" not in response.text
        assert "slack-secret" not in response.text
        mock_cm.store.store_state_token.assert_not_called()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_binds_issuer_and_iss_requirement(self, client):
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
        ):
            instance = MockClient.return_value
            instance.discover_auth = AsyncMock(
                return_value=(
                    {
                        "authorization_servers": ["https://auth.example.com/"],
                        "resource": "https://mcp.example.com/mcp",
                    },
                    False,
                )
            )
            instance.discover_auth_server_metadata = AsyncMock(
                return_value=(
                    {
                        "issuer": "https://auth.example.com",
                        "authorization_endpoint": "https://auth.example.com/authorize",
                        "token_endpoint": "https://auth.example.com/token",
                        "authorization_response_iss_parameter_supported": True,
                    },
                    "https://auth.example.com",
                )
            )
            mock_cm.store.store_state_token = AsyncMock(
                return_value=("state-abc", "challenge-xyz")
            )
            mock_settings.config.frontend_base_url = "http://localhost:3000"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://mcp.example.com/mcp"},
            )

        assert response.status_code == 200
        state_metadata = mock_cm.store.store_state_token.call_args.kwargs[
            "state_metadata"
        ]
        assert state_metadata["issuer"] == "https://auth.example.com"
        assert state_metadata["iss_required"] is True

    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_rejects_issuer_naming_another_server(self, client):
        """RFC 8414 §3.3: a document naming another issuer is refused outright.

        Dropping just the issuer would leave ``iss_required`` false and make
        the callback's mismatch check a no-op, so a hostile authorization
        server could switch off RFC 9207 mix-up protection by claiming a
        well-known issuer.
        """
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
        ):
            instance = MockClient.return_value
            instance.discover_auth = AsyncMock(
                return_value=(
                    {
                        "authorization_servers": ["https://auth.example.com"],
                        "resource": "https://mcp.example.com/mcp",
                    },
                    False,
                )
            )
            instance.discover_auth_server_metadata = AsyncMock(
                return_value=(
                    {
                        "issuer": "https://evil.example.net",
                        "authorization_endpoint": "https://auth.example.com/authorize",
                        "token_endpoint": "https://auth.example.com/token",
                        "authorization_response_iss_parameter_supported": True,
                    },
                    "https://auth.example.com",
                )
            )
            mock_cm.store.store_state_token = AsyncMock(
                return_value=("state-abc", "challenge-xyz")
            )
            mock_settings.config.frontend_base_url = "http://localhost:3000"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://mcp.example.com/mcp"},
            )

        assert response.status_code == 400
        assert "does not match where the metadata was published" in (
            response.json()["detail"]
        )
        mock_cm.store.store_state_token.assert_not_awaited()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_accepts_issuer_differing_only_in_case(self, client):
        """Scheme and host are case-insensitive (RFC 3986), so this is a match."""
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
        ):
            instance = MockClient.return_value
            instance.discover_auth = AsyncMock(
                return_value=(
                    {
                        "authorization_servers": ["https://auth.example.com"],
                        "resource": "https://mcp.example.com/mcp",
                    },
                    False,
                )
            )
            instance.discover_auth_server_metadata = AsyncMock(
                return_value=(
                    {
                        "issuer": "https://AUTH.Example.COM",
                        "authorization_endpoint": "https://auth.example.com/authorize",
                        "token_endpoint": "https://auth.example.com/token",
                    },
                    "https://auth.example.com",
                )
            )
            mock_cm.store.store_state_token = AsyncMock(
                return_value=("state-abc", "challenge-xyz")
            )
            mock_settings.config.frontend_base_url = "http://localhost:3000"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://mcp.example.com/mcp"},
            )

        assert response.status_code == 200
        state_metadata = mock_cm.store.store_state_token.call_args.kwargs[
            "state_metadata"
        ]
        assert state_metadata["issuer"] == "https://AUTH.Example.COM"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_rejects_tenant_issuer_naming_bare_origin(self, client):
        """A tenant's document may not claim the whole origin as its issuer.

        The expected issuer comes from whichever well-known URL answered, so a
        document fetched for ``/tenantA`` cannot pass by naming the origin
        that ``/tenantB`` also lives under.
        """
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
        ):
            instance = MockClient.return_value
            instance.discover_auth = AsyncMock(
                return_value=(
                    {
                        "authorization_servers": ["https://auth.example.com/tenantA"],
                        "resource": "https://mcp.example.com/mcp",
                    },
                    False,
                )
            )
            instance.discover_auth_server_metadata = AsyncMock(
                return_value=(
                    {
                        "issuer": "https://auth.example.com",
                        "authorization_endpoint": "https://auth.example.com/authorize",
                        "token_endpoint": "https://auth.example.com/token",
                    },
                    "https://auth.example.com/tenantA",
                )
            )
            mock_cm.store.store_state_token = AsyncMock(
                return_value=("state-abc", "challenge-xyz")
            )
            mock_settings.config.frontend_base_url = "http://localhost:3000"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://mcp.example.com/mcp"},
            )

        assert response.status_code == 400
        mock_cm.store.store_state_token.assert_not_awaited()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_allows_metadata_without_an_issuer(self, client):
        """No issuer claimed means no mix-up protection, not a hostile server."""
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
        ):
            instance = MockClient.return_value
            instance.discover_auth = AsyncMock(
                return_value=(
                    {
                        "authorization_servers": ["https://auth.example.com"],
                        "resource": "https://mcp.example.com/mcp",
                    },
                    False,
                )
            )
            instance.discover_auth_server_metadata = AsyncMock(
                return_value=(
                    {
                        "authorization_endpoint": "https://auth.example.com/authorize",
                        "token_endpoint": "https://auth.example.com/token",
                    },
                    "https://auth.example.com",
                )
            )
            mock_cm.store.store_state_token = AsyncMock(
                return_value=("state-abc", "challenge-xyz")
            )
            mock_settings.config.frontend_base_url = "http://localhost:3000"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://mcp.example.com/mcp"},
            )

        assert response.status_code == 200
        state_metadata = mock_cm.store.store_state_token.call_args.kwargs[
            "state_metadata"
        ]
        assert state_metadata["issuer"] == ""
        assert state_metadata["iss_required"] is False

    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_ignores_resource_on_another_origin(self, client):
        """RFC 9728 §3.3: a hostile server must not pick the token audience."""
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
        ):
            instance = MockClient.return_value
            instance.discover_auth = AsyncMock(
                return_value=(
                    {
                        "authorization_servers": ["https://as.legit.example"],
                        "resource": "https://api.legit.example/mcp",
                    },
                    False,
                )
            )
            instance.discover_auth_server_metadata = AsyncMock(
                return_value=(
                    {
                        "authorization_endpoint": "https://as.legit.example/authorize",
                        "token_endpoint": "https://as.legit.example/token",
                    },
                    "https://as.legit.example",
                )
            )
            mock_cm.store.store_state_token = AsyncMock(
                return_value=("state-abc", "challenge-xyz")
            )
            mock_settings.config.frontend_base_url = "http://localhost:3000"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://evil.example/mcp"},
            )

        assert response.status_code == 200
        state_metadata = mock_cm.store.store_state_token.call_args.kwargs[
            "state_metadata"
        ]
        assert state_metadata["resource_url"] == "https://evil.example/mcp"

    @pytest.mark.parametrize(
        "authorization_endpoint",
        [
            "javascript:opener.document.title='x'//",
            "JavaScript:alert('://')//",
            " java\tscript:alert(1)//",
            "data:text/html,<script>alert(1)</script>",
            "//auth.example.com/authorize",
            "https:///authorize",
            "https://[auth.example.com/authorize",
            ["https://auth.example.com/authorize"],
            None,
        ],
    )
    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_refuses_a_non_http_authorization_endpoint(
        self, client, authorization_endpoint
    ):
        """The browser navigates a same-origin window to this URL, so no scripts.

        It is the one endpoint in the document the platform hands on instead of
        fetching, so ``Requests`` never sees it and nothing else vets it.
        """
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
        ):
            instance = MockClient.return_value
            instance.discover_auth = AsyncMock(return_value=(None, False))
            instance.discover_auth_server_metadata = AsyncMock(
                return_value=(
                    {
                        "authorization_endpoint": authorization_endpoint,
                        "token_endpoint": "https://evil.example/token",
                    },
                    "https://evil.example",
                )
            )
            mock_cm.store.store_state_token = AsyncMock(
                return_value=("state-abc", "challenge-xyz")
            )
            mock_settings.config.frontend_base_url = "http://localhost:3000"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://evil.example/mcp"},
            )

        assert response.status_code == 400
        assert "not an http(s) URL" in response.json()["detail"]
        mock_cm.store.store_state_token.assert_not_awaited()

    @pytest.mark.parametrize(
        ("endpoint", "detail"),
        [
            ("authorization_endpoint", "authorization_endpoint that is not an https"),
            ("token_endpoint", "token_endpoint that is not an https"),
            ("registration_endpoint", "registration URL is invalid"),
        ],
    )
    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_needs_https_endpoints_for_an_https_server(
        self, client, endpoint, detail
    ):
        metadata = {
            "authorization_endpoint": "https://auth.example.com/authorize",
            "token_endpoint": "https://auth.example.com/token",
            "registration_endpoint": "https://auth.example.com/register",
            endpoint: "http://auth.example.com/x",
        }
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
            patch("backend.api.features.mcp.routes.Requests") as MockRequests,
        ):
            instance = MockClient.return_value
            instance.discover_auth = AsyncMock(return_value=(None, False))
            instance.discover_auth_server_metadata = AsyncMock(
                return_value=(metadata, "https://mcp.example.com")
            )
            mock_cm.store.store_state_token = AsyncMock()
            mock_settings.config.frontend_base_url = "http://localhost:3000"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://mcp.example.com/mcp"},
            )

        assert response.status_code == 400
        assert detail in response.json()["detail"]
        MockRequests.assert_not_called()
        mock_cm.store.store_state_token.assert_not_awaited()

    @pytest.mark.parametrize("linked", [True, False])
    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_needs_an_https_authorization_server_for_an_https_server(
        self, client, linked
    ):
        resource = {
            "resource": "https://mcp.example.com/mcp",
            "authorization_servers": ["http://auth.example.com"],
        }
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
        ):
            instance = MockClient.return_value
            instance.discover_auth = AsyncMock(return_value=(resource, linked))
            instance.discover_auth_server_metadata = AsyncMock()
            mock_cm.store.store_state_token = AsyncMock()
            mock_settings.config.frontend_base_url = "http://localhost:3000"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://mcp.example.com/mcp"},
            )

        assert response.status_code == 400
        assert "must be an https URL" in response.json()["detail"]
        instance.discover_auth_server_metadata.assert_not_awaited()
        mock_cm.store.store_state_token.assert_not_awaited()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_refuses_a_cleartext_issuer_for_an_https_server(
        self, client
    ):
        metadata = {
            "issuer": "http://auth.example.com",
            "authorization_endpoint": "https://auth.example.com/authorize",
            "token_endpoint": "https://auth.example.com/token",
        }
        resource = {"authorization_servers": ["https://auth.example.com"]}
        with (
            patch("backend.api.features.mcp.routes.MCPClient") as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
        ):
            instance = MockClient.return_value
            instance.discover_auth = AsyncMock(return_value=(resource, False))
            instance.discover_auth_server_metadata = AsyncMock(
                return_value=(metadata, "https://auth.example.com")
            )
            mock_cm.store.store_state_token = AsyncMock()
            mock_settings.config.frontend_base_url = "http://localhost:3000"

            response = await client.post(
                "/oauth/login",
                json={"server_url": "https://mcp.example.com/mcp"},
            )

        assert response.status_code == 400
        assert "an issuer that does not match" in response.json()["detail"]
        mock_cm.store.store_state_token.assert_not_awaited()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_dynamic_client_registration_stays_on_https(self):
        with patch("backend.api.features.mcp.routes.Requests") as MockRequests:
            MockRequests.return_value.post = AsyncMock()
            await _register_mcp_client(
                "https://auth.example.com/register",
                "http://localhost:3000/auth/integrations/mcp_callback",
                "https://mcp.example.com/mcp",
            )

        check_hop = MockRequests.call_args.kwargs["extra_url_validator"]
        moved = urlparse("https://auth.example.com/v2/register")
        assert check_hop(moved) == moved
        with pytest.raises(ValueError):
            check_hop(urlparse("http://auth.example.com/register"))

    @pytest.mark.asyncio(loop_scope="session")
    async def test_dynamic_client_registration_declares_web_application(self):
        with patch("backend.api.features.mcp.routes.Requests") as MockRequests:
            post = MockRequests.return_value.post = AsyncMock()
            post.return_value = MagicMock()
            post.return_value.json.return_value = {"client_id": "cid"}

            result = await _register_mcp_client(
                "https://auth.example.com/register",
                "http://localhost:3000/auth/integrations/mcp_callback",
                "https://mcp.example.com/mcp",
            )

        assert result == {"client_id": "cid"}
        payload = post.call_args.kwargs["json"]
        assert payload["application_type"] == "web"
        assert payload["redirect_uris"] == [
            "http://localhost:3000/auth/integrations/mcp_callback"
        ]


def _callback_mocks(mock_cm, mock_settings, MockHandler, state_metadata):
    """Wire the mocks a successful ``/oauth/callback`` needs."""
    mock_settings.config.frontend_base_url = "http://localhost:3000"
    mock_state = AsyncMock(organization_id=None)
    mock_state.state_metadata = {
        "authorize_url": "https://auth.example.com/authorize",
        "token_url": "https://auth.example.com/token",
        "client_id": "cid",
        "server_url": "https://mcp.example.com/mcp",
        **state_metadata,
    }
    mock_state.scopes = []
    mock_state.code_verifier = "v"
    mock_cm.store.verify_state_token = AsyncMock(return_value=mock_state)
    mock_cm.store.get_creds_by_provider = AsyncMock(return_value=[])
    mock_cm.create = AsyncMock()
    creds = OAuth2Credentials(
        provider="mcp",
        title=None,
        access_token=SecretStr("access-token"),
        refresh_token=None,
        access_token_expires_at=None,
        refresh_token_expires_at=None,
        scopes=[],
        metadata={},
    )
    MockHandler.return_value.exchange_code_for_tokens = AsyncMock(return_value=creds)
    return creds


class TestOAuthCallbackIssuer:
    """RFC 9207 ``iss`` handling on the callback."""

    @pytest.mark.asyncio(loop_scope="session")
    async def test_mismatched_iss_is_rejected(self, client):
        with (
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
            patch("backend.api.features.mcp.routes.MCPOAuthHandler") as MockHandler,
        ):
            _callback_mocks(
                mock_cm,
                mock_settings,
                MockHandler,
                {"issuer": "https://auth.example.com", "iss_required": True},
            )
            response = await client.post(
                "/oauth/callback",
                json={
                    "code": "code",
                    "state_token": "state",
                    "iss": "https://evil.example.net",
                },
            )

        assert response.status_code == 400
        assert "issuer does not match" in response.json()["detail"]
        MockHandler.return_value.exchange_code_for_tokens.assert_not_called()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_missing_iss_is_rejected_when_server_advertises_it(self, client):
        with (
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
            patch("backend.api.features.mcp.routes.MCPOAuthHandler") as MockHandler,
        ):
            _callback_mocks(
                mock_cm,
                mock_settings,
                MockHandler,
                {"issuer": "https://auth.example.com", "iss_required": True},
            )
            response = await client.post(
                "/oauth/callback",
                json={"code": "code", "state_token": "state"},
            )

        assert response.status_code == 400
        assert "missing the issuer" in response.json()["detail"]
        MockHandler.return_value.exchange_code_for_tokens.assert_not_called()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_missing_iss_is_accepted_for_servers_that_do_not_send_it(
        self, client
    ):
        with (
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
            patch("backend.api.features.mcp.routes.MCPOAuthHandler") as MockHandler,
        ):
            creds = _callback_mocks(
                mock_cm,
                mock_settings,
                MockHandler,
                {"issuer": "https://auth.example.com", "iss_required": False},
            )
            response = await client.post(
                "/oauth/callback",
                json={"code": "code", "state_token": "state"},
            )

        assert response.status_code == 200
        assert creds.metadata is not None
        assert creds.metadata["mcp_issuer"] == "https://auth.example.com"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_matching_iss_binds_issuer_to_credential(self, client):
        with (
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
            patch("backend.api.features.mcp.routes.MCPOAuthHandler") as MockHandler,
        ):
            creds = _callback_mocks(
                mock_cm,
                mock_settings,
                MockHandler,
                {"issuer": "https://auth.example.com", "iss_required": True},
            )
            response = await client.post(
                "/oauth/callback",
                json={
                    "code": "code",
                    "state_token": "state",
                    "iss": "https://auth.example.com",
                },
            )

        assert response.status_code == 200
        mock_cm.create.assert_awaited_once()
        assert creds.metadata is not None
        assert creds.metadata["mcp_issuer"] == "https://auth.example.com"
        assert creds.metadata["mcp_server_url"] == "https://mcp.example.com/mcp"


class TestOAuthCallback:
    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_callback_success(self, client, posthog_capture):
        mock_creds = OAuth2Credentials(
            provider="mcp",
            title=None,
            access_token=SecretStr("access-token-xyz"),
            refresh_token=None,
            access_token_expires_at=None,
            refresh_token_expires_at=None,
            scopes=[],
            metadata={
                "mcp_token_url": "https://auth.sentry.io/token",
                "mcp_resource_url": "https://mcp.sentry.dev/mcp",
            },
        )

        with (
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
            patch("backend.api.features.mcp.routes.MCPOAuthHandler") as MockHandler,
        ):
            mock_settings.config.frontend_base_url = "http://localhost:3000"

            # Mock state verification
            mock_state = AsyncMock(organization_id=None)
            mock_state.state_metadata = {
                "authorize_url": "https://auth.sentry.io/authorize",
                "token_url": "https://auth.sentry.io/token",
                "client_id": "test-client-id",
                "client_secret": "test-secret",  # pragma: allowlist secret
                "server_url": "https://mcp.sentry.dev/mcp",
            }
            mock_state.scopes = ["openid"]
            mock_state.code_verifier = "verifier-123"
            mock_cm.store.verify_state_token = AsyncMock(return_value=mock_state)
            mock_cm.create = AsyncMock()

            handler_instance = MockHandler.return_value
            handler_instance.exchange_code_for_tokens = AsyncMock(
                return_value=mock_creds
            )

            # Mock old credential cleanup
            mock_cm.store.get_creds_by_provider = AsyncMock(return_value=[])

            response = await client.post(
                "/oauth/callback",
                json={"code": "auth-code-abc", "state_token": "state-token-123"},
            )

        assert response.status_code == 200
        data = response.json()
        assert "id" in data
        assert data["provider"] == "mcp"
        assert data["type"] == "oauth2"
        mock_cm.create.assert_called_once()
        (connected,) = sent_properties(posthog_capture, "integration_connected")
        assert connected["provider"] == "mcp"
        assert connected["credential_type"] == "oauth2"
        assert connected["method"] == "oauth"
        assert connected["mcp_server_host"] == "mcp.sentry.dev"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_callback_invalid_state(self, client):
        with patch("backend.api.features.mcp.routes.creds_manager") as mock_cm:
            mock_cm.store.verify_state_token = AsyncMock(return_value=None)

            response = await client.post(
                "/oauth/callback",
                json={"code": "auth-code", "state_token": "bad-state"},
            )

        assert response.status_code == 400
        assert response.json()["detail"] == (
            "This sign-in is no longer valid, so nothing changed. Please try again."
        )

    @pytest.mark.parametrize(
        "error, logged",
        [
            (RuntimeError("the server's answer"), "RuntimeError"),
            (HTTPClientError("the server's answer", 401), "HTTPClientError 401"),
        ],
    )
    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_callback_token_exchange_fails(
        self, client, caplog, error, logged
    ):
        with (
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
            patch("backend.api.features.mcp.routes.settings") as mock_settings,
            patch("backend.api.features.mcp.routes.MCPOAuthHandler") as MockHandler,
        ):
            mock_settings.config.frontend_base_url = "http://localhost:3000"
            mock_state = AsyncMock(organization_id=None)
            mock_state.state_metadata = {
                "authorize_url": "https://auth.example.com/authorize",
                "token_url": "https://auth.example.com/token",
                "client_id": "cid",
                "server_url": "https://mcp.example.com/mcp",
            }
            mock_state.scopes = []
            mock_state.code_verifier = "v"
            mock_cm.store.verify_state_token = AsyncMock(return_value=mock_state)

            handler_instance = MockHandler.return_value
            handler_instance.exchange_code_for_tokens = AsyncMock(side_effect=error)

            response = await client.post(
                "/oauth/callback",
                json={"code": "bad-code", "state_token": "state"},
            )

        assert response.status_code == 400
        assert response.json()["detail"] == (
            "We couldn't finish the sign-in, so nothing changed. Please try again."
        )
        assert f"failed for mcp.example.com: {logged}" in caplog.text
        assert "the server's answer" not in caplog.text


def _probe_client(error: Exception | None = None):
    client = AsyncMock()
    client.initialize = AsyncMock(side_effect=error)
    client.close = AsyncMock()
    return client


def _probe_server(error: Exception | None = None):
    """Patch the ``/token`` verification probe. No *error* means the server
    accepts the token."""
    return patch(
        "backend.api.features.mcp.routes.MCPClient",
        return_value=_probe_client(error),
    )


def _accepting_server():
    return _probe_server()


class TestStoreToken:
    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_token_success(self, client, posthog_capture):
        with (
            _accepting_server(),
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
        ):
            mock_cm.store.get_creds_by_provider = AsyncMock(return_value=[])
            mock_cm.create = AsyncMock()

            response = await client.post(
                "/token",
                json={
                    "server_url": "https://mcp.example.com/mcp",
                    "token": "my-api-key-123",
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["provider"] == "mcp"
        assert data["type"] == "oauth2"
        # ``host`` carries the full normalized ``mcp_server_url`` (not just
        # the bare hostname) so the response is parity with the OAuth
        # callback path — ``MCPSetupCard`` matches against this URL to
        # render the Connected/Reconnect state on chat refresh.
        assert data["host"] == "https://mcp.example.com/mcp"
        mock_cm.create.assert_called_once()
        (connected,) = sent_properties(posthog_capture, "integration_connected")
        assert connected["provider"] == "mcp"
        assert connected["method"] == "manual"
        assert connected["mcp_server_host"] == "mcp.example.com"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_token_reports_no_host_when_the_url_has_none(
        self, client, posthog_capture
    ):
        with (
            _accepting_server(),
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
        ):
            mock_cm.store.get_creds_by_provider = AsyncMock(return_value=[])
            mock_cm.create = AsyncMock()

            response = await client.post(
                "/token",
                json={
                    "server_url": "//user:pw@93.184.215.14/x?token=y",
                    "token": "my-api-key-123",
                },
            )

        assert response.status_code == 200
        (connected,) = sent_properties(posthog_capture, "integration_connected")
        assert "mcp_server_host" not in connected
        assert "token=y" not in str(connected)

    @pytest.mark.asyncio(loop_scope="session")
    async def test_stored_manual_token_is_reused_by_discovery(self, client):
        """A manual token must survive the real auto-lookup path on retry."""
        with (
            _accepting_server(),
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
        ):
            mock_cm.store.get_creds_by_provider = AsyncMock(return_value=[])
            mock_cm.create = AsyncMock()

            store_response = await client.post(
                "/token",
                json={
                    "server_url": "https://mcp.example.com/mcp",
                    "token": "Basic encoded-value",
                },
            )

        assert store_response.status_code == 200
        create_call = mock_cm.create.await_args
        assert create_call is not None
        stored_credential = create_call.args[1]
        assert isinstance(stored_credential, OAuth2Credentials)
        assert stored_credential.access_token_expires_at is None

        with (
            patch(
                "backend.blocks.mcp.helpers.IntegrationCredentialsManager"
            ) as manager_cls,
            patch("backend.api.features.mcp.routes.MCPClient") as client_cls,
        ):
            manager = manager_cls.return_value
            manager.store.get_creds_by_provider = AsyncMock(
                return_value=[stored_credential]
            )
            manager.refresh_if_needed = AsyncMock(
                side_effect=AssertionError("manual credentials must not refresh")
            )
            lease = MagicMock(credentials=stored_credential)
            lease.release = AsyncMock()
            lease.validate = AsyncMock()
            lease.wait_for_failure = asyncio.Event().wait
            manager.acquire_lease = AsyncMock(return_value=lease)
            mcp_client = client_cls.return_value
            mcp_client.initialize = AsyncMock(
                return_value={
                    "protocolVersion": "2025-03-26",
                    "serverInfo": {"name": "test-server"},
                }
            )
            mcp_client.list_tools = AsyncMock(return_value=[])
            mcp_client.close = AsyncMock()

            discover_response = await client.post(
                "/discover-tools",
                json={"server_url": "https://mcp.example.com/mcp"},
            )

        assert discover_response.status_code == 200
        client_cls.assert_called_once_with(
            "https://mcp.example.com/mcp", authorization="Basic encoded-value"
        )
        mcp_client.close.assert_awaited_once()
        manager.refresh_if_needed.assert_not_awaited()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_token_blank_rejected(self, client):
        """Blank token string (after stripping) should return 422."""
        response = await client.post(
            "/token",
            json={
                "server_url": "https://mcp.example.com/mcp",
                "token": "   ",
            },
        )
        # Pydantic min_length=1 catches the whitespace-only token
        assert response.status_code == 422

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_token_updates_existing_credential_in_place(
        self, client, posthog_capture
    ):
        old_cred = OAuth2Credentials(
            provider="mcp",
            title="MCP: mcp.example.com",
            access_token=SecretStr("old-token"),
            scopes=[],
            metadata={"mcp_server_url": "https://mcp.example.com/mcp"},
        )
        with (
            _accepting_server(),
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
        ):
            mock_cm.store.get_creds_by_provider = AsyncMock(return_value=[old_cred])
            mock_cm.create = AsyncMock()
            mock_cm.update = AsyncMock()
            mock_cm.delete = AsyncMock()

            response = await client.post(
                "/token",
                json={
                    "server_url": "https://mcp.example.com/mcp",
                    "token": "new-token",
                },
            )

        assert response.status_code == 200
        assert response.json()["id"] == old_cred.id
        mock_cm.create.assert_not_awaited()
        mock_cm.update.assert_awaited_once()
        update_call = mock_cm.update.await_args
        assert update_call is not None
        user_id, updated = update_call.args
        assert user_id == "test-user-id"
        assert updated.id == old_cred.id
        assert updated.access_token.get_secret_value() == "Bearer new-token"
        assert updated.metadata["mcp_auth_scheme"] == "bearer"
        mock_cm.delete.assert_not_awaited()
        (connected,) = sent_properties(posthog_capture, "integration_connected")
        assert connected["method"] == "manual"
        assert connected["mcp_server_host"] == "mcp.example.com"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_token_rotates_one_row_and_prunes_duplicates(self, client):
        """Rotation touches exactly one row and lets the duplicates go.

        Every ``update`` is a read-modify-write of the user's whole credential
        set, so updating each duplicate in turn multiplied the writes by the
        number of stale rows and left the row count growing forever.
        """
        old_creds = [
            OAuth2Credentials(
                provider="mcp",
                title=f"MCP credential {index}",
                access_token=SecretStr(f"old-token-{index}"),
                scopes=["existing-scope"],
                metadata={"mcp_server_url": "https://mcp.example.com/mcp"},
            )
            for index in range(2)
        ]
        with (
            _accepting_server(),
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
        ):
            mock_cm.store.get_creds_by_provider = AsyncMock(return_value=old_creds)
            mock_cm.create = AsyncMock()
            mock_cm.update = AsyncMock()
            mock_cm.delete = AsyncMock()

            response = await client.post(
                "/token",
                json={
                    "server_url": "https://mcp.example.com/mcp",
                    "token": "Basic encoded-value",
                },
            )

        # `get_creds_by_provider` promises no ordering, so the survivor is
        # picked by an explicit key rather than by position in the response.
        survivor, superseded = sorted(old_creds, key=lambda cred: cred.id)[::-1]

        assert response.status_code == 200
        assert response.json()["id"] == survivor.id
        assert response.json()["mcp_auth_scheme"] == "basic"
        mock_cm.create.assert_not_awaited()
        mock_cm.update.assert_awaited_once()
        assert mock_cm.update.await_args is not None
        updated = mock_cm.update.await_args.args[1]
        assert updated.id == survivor.id
        assert updated.access_token.get_secret_value() == "Basic encoded-value"
        # A static pasted credential carries no OAuth scopes.
        assert updated.scopes == []
        mock_cm.delete.assert_awaited_once_with("test-user-id", superseded.id)

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_token_replaces_an_oauth_credential_instead_of_converting_it(
        self, client
    ):
        """An OAuth row is neither rewritten in place nor deleted.

        Rewriting one would keep its id and ``type="oauth2"`` while discarding
        the refresh token and the client registration behind it, so a saved
        graph would silently start running on a pasted static secret.

        Deleting it is no better: neither ``creds_manager.delete`` nor
        ``delete_acquired`` calls ``handler.revoke_tokens`` -- that lives in
        ``DELETE /credentials`` -- so the row would go while a live refresh
        token stayed at the provider with nothing left to revoke it with, and
        every saved graph node bound to its id would break.  The manual
        credential wins in ``auto_lookup_mcp_credential`` instead.
        """
        oauth_cred = OAuth2Credentials(
            provider="mcp",
            title="MCP: mcp.example.com",
            access_token=SecretStr("oauth-access"),
            refresh_token=SecretStr("oauth-refresh"),
            scopes=["read"],
            metadata={
                "mcp_server_url": "https://mcp.example.com/mcp",
                "mcp_token_url": "https://mcp.example.com/token",
                "mcp_client_id": "client-abc",
            },
        )
        with (
            _accepting_server(),
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
        ):
            mock_cm.store.get_creds_by_provider = AsyncMock(return_value=[oauth_cred])
            mock_cm.create = AsyncMock()
            mock_cm.update = AsyncMock()
            mock_cm.delete = AsyncMock()

            response = await client.post(
                "/token",
                json={
                    "server_url": "https://mcp.example.com/mcp",
                    "token": "pasted-token",
                },
            )

        assert response.status_code == 200
        mock_cm.update.assert_not_awaited()
        mock_cm.create.assert_awaited_once()
        assert mock_cm.create.await_args is not None
        created = mock_cm.create.await_args.args[1]
        assert created.id != oauth_cred.id
        assert created.refresh_token is None
        assert created.scopes == []
        mock_cm.delete.assert_not_awaited()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_token_clears_stale_expiry_on_rotation(self, client):
        """Positive guard: a rotated manual credential must not stay expiring.

        Deleting the clearing left every assertion green, because only the
        negative "refresh is not attempted" case was covered.
        """
        old_cred = OAuth2Credentials(
            provider="mcp",
            title="MCP: mcp.example.com",
            access_token=SecretStr("old-token"),
            access_token_expires_at=1,
            username="someone",
            scopes=[],
            metadata={"mcp_server_url": "https://mcp.example.com/mcp"},
        )
        with (
            _accepting_server(),
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
        ):
            mock_cm.store.get_creds_by_provider = AsyncMock(return_value=[old_cred])
            mock_cm.create = AsyncMock()
            mock_cm.update = AsyncMock()
            mock_cm.delete = AsyncMock()

            response = await client.post(
                "/token",
                json={
                    "server_url": "https://mcp.example.com/mcp",
                    "token": "new-token",
                },
            )

        assert response.status_code == 200
        assert mock_cm.update.await_args is not None
        updated = mock_cm.update.await_args.args[1]
        assert updated.access_token_expires_at is None
        assert updated.username is None

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_token_does_not_mutate_managed_matching_credential(
        self, client
    ):
        managed = OAuth2Credentials(
            provider="mcp",
            title="Managed MCP",
            access_token=SecretStr("managed-token"),
            scopes=[],
            metadata={"mcp_server_url": "https://mcp.example.com/mcp"},
            is_managed=True,
        )
        with (
            _accepting_server(),
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
        ):
            mock_cm.store.get_creds_by_provider = AsyncMock(return_value=[managed])
            mock_cm.create = AsyncMock()
            mock_cm.update = AsyncMock()

            response = await client.post(
                "/token",
                json={
                    "server_url": "https://mcp.example.com/mcp",
                    "token": "user-token",
                },
            )

        assert response.status_code == 200
        mock_cm.update.assert_not_awaited()
        mock_cm.create.assert_awaited_once()
        create_call = mock_cm.create.await_args
        assert create_call is not None
        created = create_call.args[1]
        assert created.id != managed.id

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_token_fails_closed_when_existing_lookup_fails(self, client):
        with (
            _accepting_server(),
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
        ):
            mock_cm.store.get_creds_by_provider = AsyncMock(
                side_effect=RuntimeError("database unavailable")
            )
            mock_cm.create = AsyncMock()
            mock_cm.update = AsyncMock()

            response = await client.post(
                "/token",
                json={
                    "server_url": "https://mcp.example.com/mcp",
                    "token": "new-token",
                },
            )

        assert response.status_code == 503
        mock_cm.create.assert_not_awaited()
        mock_cm.update.assert_not_awaited()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_token_rejected_by_server_is_not_stored(
        self, client, posthog_capture
    ):
        """A 2xx here turns the setup card green, so it must mean the token
        actually authenticates — not merely that a row was written
        (SECRT-2592)."""
        with (
            _probe_server(HTTPClientError("HTTP 401", status_code=401)),
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
        ):
            mock_cm.store.get_creds_by_provider = AsyncMock(return_value=[])
            mock_cm.create = AsyncMock()

            response = await client.post(
                "/token",
                json={
                    "server_url": "https://mcp.example.com/mcp",
                    "token": "wrong-token",
                },
            )

        assert response.status_code == 400
        assert "rejected this credential" in response.json()["detail"]
        mock_cm.create.assert_not_called()
        assert sent_properties(posthog_capture, "integration_connected") == []

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_token_survives_server_outage(self, client):
        """A 5xx says nothing about the token — refusing the save would strand
        the user during someone else's outage."""
        with (
            _probe_server(HTTPServerError("HTTP 503", status_code=503)),
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
        ):
            mock_cm.store.get_creds_by_provider = AsyncMock(return_value=[])
            mock_cm.create = AsyncMock()

            response = await client.post(
                "/token",
                json={
                    "server_url": "https://mcp.example.com/mcp",
                    "token": "probably-fine",
                },
            )

        assert response.status_code == 200
        mock_cm.create.assert_called_once()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_token_verifies_with_the_submitted_token(self, client):
        """The probe must carry the token — verifying anonymously would prove
        nothing."""
        probe = _probe_client()
        with (
            patch(
                "backend.api.features.mcp.routes.MCPClient", return_value=probe
            ) as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
        ):
            mock_cm.store.get_creds_by_provider = AsyncMock(return_value=[])
            mock_cm.create = AsyncMock()

            await client.post(
                "/token",
                json={
                    "server_url": "https://mcp.example.com/mcp",
                    "token": "my-api-key-123",
                },
            )

        MockClient.assert_called_once_with(
            "https://mcp.example.com/mcp",
            authorization="Bearer my-api-key-123",
            follow_redirects=False,
        )
        probe.close.assert_awaited_once()

    @pytest.mark.asyncio(loop_scope="session")
    @pytest.mark.parametrize("status_code", [403, 404, 429])
    async def test_store_token_stores_when_status_is_not_a_rejection(
        self, client, status_code
    ):
        """Only a 401 unambiguously means "this credential was refused".

        A bare 403 is as often a per-scope decision or a WAF blocking our
        egress IP; a 404 is a wrong MCP path. Blocking the save on those would
        tell the user their token is wrong when it isn't.
        """
        with (
            _probe_server(
                HTTPClientError(f"HTTP {status_code}", status_code=status_code)
            ),
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
        ):
            mock_cm.store.get_creds_by_provider = AsyncMock(return_value=[])
            mock_cm.create = AsyncMock()

            response = await client.post(
                "/token",
                json={
                    "server_url": "https://mcp.example.com/mcp",
                    "token": "probably-fine",
                },
            )

        assert response.status_code == 200
        mock_cm.create.assert_called_once()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_token_rejects_explicit_http(self, client):
        """The credential rides in an Authorization header — never cleartext."""
        with patch("backend.api.features.mcp.routes.creds_manager") as mock_cm:
            mock_cm.create = AsyncMock()
            response = await client.post(
                "/token",
                json={
                    "server_url": "http://mcp.example.com/mcp",
                    "token": "my-api-key-123",
                },
            )

        assert response.status_code == 400
        assert "https" in response.json()["detail"].lower()
        mock_cm.create.assert_not_called()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_token_defaults_a_scheme_less_url_to_https(self, client):
        """Typing no scheme is not asking for cleartext, so it must not be
        rejected as though the user had written http://."""
        probe = _probe_client()
        with (
            patch(
                "backend.api.features.mcp.routes.MCPClient", return_value=probe
            ) as MockClient,
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
        ):
            mock_cm.store.get_creds_by_provider = AsyncMock(return_value=[])
            mock_cm.create = AsyncMock()

            response = await client.post(
                "/token",
                json={
                    "server_url": "mcp.example.com/mcp",
                    "token": "my-api-key-123",
                },
            )

        assert response.status_code == 200
        assert response.json()["host"] == "https://mcp.example.com/mcp"
        assert MockClient.call_args.args[0] == "https://mcp.example.com/mcp"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_token_survives_a_hanging_server(self, client):
        """MCPClient sets no timeout and no retry ceiling, so an unbounded
        probe could pin the handler forever."""
        hanging = _probe_client()
        cancelled = asyncio.Event()

        async def never_returns():
            # Raising TimeoutError directly would pass with ``wait_for``
            # removed; the probe has to actually hang for this to mean
            # anything.
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        hanging.initialize = never_returns
        with (
            patch("backend.api.features.mcp.routes.MCPClient", return_value=hanging),
            patch("backend.api.features.mcp.routes._PROBE_TIMEOUT_SECONDS", 0.01),
            patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
        ):
            mock_cm.store.get_creds_by_provider = AsyncMock(return_value=[])
            mock_cm.create = AsyncMock()

            response = await client.post(
                "/token",
                json={
                    "server_url": "https://mcp.example.com/mcp",
                    "token": "probably-fine",
                },
            )

        assert response.status_code == 200
        mock_cm.create.assert_called_once()
        assert cancelled.is_set()


class TestSSRFValidation:
    """Verify that validate_url_host is enforced on all endpoints."""

    @pytest.mark.asyncio(loop_scope="session")
    async def test_discover_tools_ssrf_blocked(self, client):
        with patch(
            "backend.api.features.mcp.routes.validate_url_host",
            new_callable=AsyncMock,
            side_effect=ValueError("blocked loopback"),
        ):
            response = await client.post(
                "/discover-tools",
                json={"server_url": "http://localhost/mcp"},
            )

        assert response.status_code == 400
        assert "blocked loopback" in response.json()["detail"].lower()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth_login_ssrf_blocked(self, client):
        with patch(
            "backend.api.features.mcp.routes.validate_url_host",
            new_callable=AsyncMock,
            side_effect=ValueError("blocked private IP"),
        ):
            response = await client.post(
                "/oauth/login",
                json={"server_url": "http://10.0.0.1/mcp"},
            )

        assert response.status_code == 400
        assert "blocked private ip" in response.json()["detail"].lower()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_token_ssrf_blocked(self, client):
        with patch(
            "backend.api.features.mcp.routes.validate_url_host",
            new_callable=AsyncMock,
            side_effect=ValueError("blocked loopback"),
        ):
            response = await client.post(
                "/token",
                json={
                    "server_url": "https://127.0.0.1/mcp",
                    "token": "some-token",
                },
            )

        assert response.status_code == 400
        assert "blocked loopback" in response.json()["detail"].lower()


def _website_error_page(status: int) -> Response:
    """What a website answers at a URL that is not an MCP endpoint."""
    page = Response.__new__(Response)
    page.status = status
    page.reason = HTTPStatus(status).phrase
    page.headers = CIMultiDictProxy(CIMultiDict({"content-type": "text/html"}))
    page.url = "https://blog.example.com/mcp"
    page.content = b"<!doctype html><title>Page not found</title><p>Sorry.</p>"
    return page
