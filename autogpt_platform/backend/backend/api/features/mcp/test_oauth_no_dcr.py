"""Sign-in to MCP servers that offer no Dynamic Client Registration.

The HubSpot metadata below is what mcp.hubspot.com served on 2026-10-10, the
Asana and Xero metadata what their servers served on 2026-12-31, and the Zoom
metadata what mcp.zoom.us and zoom.us served on 2027-01-01: no
``registration_endpoint`` and confidential clients only.
"""

from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlsplit

import fastapi
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_request_context
from autogpt_libs.auth.models import RequestContext

from backend.api.credential_scope import credential_user_id
from backend.api.features.mcp.oauth_registration import PREREGISTERED_APPS
from backend.api.features.mcp.routes import NO_OAUTH_CODE, router
from backend.util.settings import Secrets


def _request_context(user_id: str) -> RequestContext:
    """The caller's request context, as the router's paywall reads it."""
    return RequestContext(
        user_id=user_id,
        org_id="test-org",
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


app = fastapi.FastAPI()
app.include_router(router)
app.dependency_overrides[credential_user_id] = lambda: "test-user-id"
# The router's paywall dependency reads the request context.
app.dependency_overrides[get_request_context] = lambda: _request_context("test-user-id")

HUBSPOT_PROTECTED_RESOURCE = {
    "resource": "https://mcp.hubspot.com",
    "authorization_servers": ["https://mcp.hubspot.com"],
    "scopes_supported": [],
}
HUBSPOT_AUTH_SERVER = {
    "issuer": "https://mcp.hubspot.com",
    "authorization_endpoint": "https://mcp.hubspot.com/oauth/authorize/user",
    "token_endpoint": "https://mcp.hubspot.com/oauth/v3/token",
    "scopes_supported": [],
    "response_types_supported": ["code"],
    "grant_types_supported": ["authorization_code", "refresh_token"],
    "token_endpoint_auth_methods_supported": ["client_secret_post"],
    "code_challenge_methods_supported": ["S256"],
}
ASANA_PROTECTED_RESOURCE = {
    "resource": "https://mcp.asana.com/v2/mcp",
    "authorization_servers": ["https://app.asana.com"],
    "scopes_supported": ["default"],
    "bearer_methods_supported": ["header"],
}
ASANA_AUTH_SERVER = {
    "issuer": "https://app.asana.com",
    "authorization_endpoint": "https://app.asana.com/-/oauth_authorize",
    "token_endpoint": "https://app.asana.com/-/oauth_token",
    "revocation_endpoint": "https://app.asana.com/-/oauth_revoke",
    "response_types_supported": ["code"],
    "grant_types_supported": [
        "authorization_code",
        "refresh_token",
        "urn:ietf:params:oauth:grant-type:jwt-bearer",
    ],
    "token_endpoint_auth_methods_supported": [
        "client_secret_post",
        "client_secret_basic",
    ],
    "code_challenge_methods_supported": ["S256"],
}
XERO_PROTECTED_RESOURCE = {
    "resource": "https://api.xero.com/mcp/v1",
    "authorization_servers": ["https://identity.xero.com"],
    "bearer_methods_supported": ["header"],
    "scopes_supported": [
        "openid",
        "profile",
        "email",
        "offline_access",
        "accounting.invoices",
        "accounting.invoices.read",
        "accounting.banktransactions",
        "accounting.banktransactions.read",
        "accounting.contacts",
        "accounting.contacts.read",
        "accounting.reports.profitandloss.read",
        "accounting.reports.trialbalance.read",
        "accounting.reports.balancesheet.read",
        "accounting.reports.aged.read",
        "accounting.settings",
        "accounting.settings.read",
        "accounting.payments",
        "accounting.payments.read",
        "accounting.manualjournals",
        "accounting.manualjournals.read",
    ],
}
XERO_AUTH_SERVER = {
    "issuer": "https://identity.xero.com",
    "authorization_endpoint": "https://login.xero.com/identity/connect/authorize",
    "token_endpoint": "https://identity.xero.com/connect/token",
    "revocation_endpoint": "https://identity.xero.com/connect/revocation",
    "grant_types_supported": [
        "authorization_code",
        "client_credentials",
        "refresh_token",
    ],
    "token_endpoint_auth_methods_supported": [
        "client_secret_basic",
        "client_secret_post",
    ],
    "code_challenge_methods_supported": ["S256"],
}
ZOOM_PROTECTED_RESOURCE = {
    "resource": "https://mcp.zoom.us/mcp/zoom/streamable",
    "authorization_servers": ["https://zoom.us"],
    "bearer_methods_supported": ["header"],
    "scopes_supported": [
        "cloud_recording:read:list_user_recordings",
        "meeting:write:meeting",
        "docs:read:list_file_collaborators",
        "cloud_recording:read:content",
        "my_notes:read:content",
        "meeting:update:in_meeting_controls",
        "hub:write:content",
        "meeting:update:meeting",
        "meeting:read:assets",
        "docs:read:export",
        "agentic_search:read:search",
        "agentic_search:read:ask",
        "meeting:read:search",
        "meeting:delete:meeting",
        "docs:update:collaborator",
        "hub:read:content",
        "docs:write:import",
        "docs:write:collaborator",
        "docs:delete:collaborator",
        "workflow:read:definition",
        "workflow:write:definition",
        "workflow:read:list_definitions",
    ],
}
ZOOM_AUTH_SERVER = {
    "issuer": "https://zoom.us",
    "authorization_endpoint": "https://zoom.us/oauth/authorize",
    "token_endpoint": "https://zoom.us/oauth/token",
    "response_types_supported": ["code"],
    "grant_types_supported": [
        "authorization_code",
        "refresh_token",
        "client_credentials",
        "urn:ietf:params:oauth:grant-type:jwt-bearer",
    ],
    "token_endpoint_auth_methods_supported": ["client_secret_basic"],
    "code_challenge_methods_supported": ["S256"],
}


@pytest_asyncio.fixture(scope="module")
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@contextmanager
def _discovering(
    protected_resource: dict[str, Any], auth_server: dict[str, Any], issuer: str
):
    with (
        patch("backend.api.features.mcp.routes.MCPClient") as mcp_client,
        patch("backend.api.features.mcp.routes.creds_manager") as manager,
        patch("backend.api.features.mcp.routes.settings") as settings,
        patch(
            "backend.api.features.mcp.routes.validate_url_host",
            new_callable=AsyncMock,
        ),
    ):
        auth_server = dict(auth_server)
        mcp_client.return_value.discover_auth = AsyncMock(
            return_value=(protected_resource, False)
        )
        mcp_client.return_value.discover_auth_server_metadata = AsyncMock(
            return_value=(auth_server, issuer)
        )
        manager.store.store_state_token = AsyncMock(
            return_value=("state-abc", "challenge-xyz")
        )
        settings.config.frontend_base_url = "https://platform.example.com"
        yield auth_server, settings, manager


@pytest.fixture
def login():
    with _discovering(
        HUBSPOT_PROTECTED_RESOURCE, HUBSPOT_AUTH_SERVER, "https://mcp.hubspot.com"
    ) as (auth_server, settings, manager):
        settings.secrets.hubspot_mcp_client_id = ""
        settings.secrets.hubspot_mcp_client_secret = ""
        yield auth_server, settings, manager


@pytest.mark.asyncio(loop_scope="session")
async def test_hubspot_signs_in_with_the_configured_app(client, login):
    _, settings, manager = login
    settings.secrets.hubspot_mcp_client_id = "hubspot-client-id"
    settings.secrets.hubspot_mcp_client_secret = "hubspot-secret"

    response = await client.post(
        "/oauth/login", json={"server_url": "https://mcp.hubspot.com"}
    )

    assert response.status_code == 200
    login_url = urlsplit(response.json()["login_url"])
    assert (login_url.scheme, login_url.hostname, login_url.path) == (
        "https",
        "mcp.hubspot.com",
        "/oauth/authorize/user",
    )
    query = parse_qs(login_url.query)
    assert query["client_id"] == ["hubspot-client-id"]
    assert query["code_challenge"] == ["challenge-xyz"]
    assert query["code_challenge_method"] == ["S256"]
    assert query["resource"] == ["https://mcp.hubspot.com"]
    assert query["redirect_uri"] == [
        "https://platform.example.com/auth/integrations/mcp_callback"
    ]
    assert "hubspot-secret" not in login_url.query
    state = manager.store.store_state_token.call_args.kwargs["state_metadata"]
    assert state["client_id"] == "hubspot-client-id"
    assert state["client_secret"] == "hubspot-secret"
    assert state["token_endpoint_auth_method"] == "client_secret_post"
    assert state["token_url"] == "https://mcp.hubspot.com/oauth/v3/token"


@pytest.mark.parametrize(
    "server_url,protected_resource,auth_server,id_field,secret_field,revoke_url",
    [
        pytest.param(
            "https://mcp.asana.com/v2/mcp",
            ASANA_PROTECTED_RESOURCE,
            ASANA_AUTH_SERVER,
            "asana_mcp_client_id",
            "asana_mcp_client_secret",
            ASANA_AUTH_SERVER["revocation_endpoint"],
            id="asana",
        ),
        # Xero's app is the Xero blocks' too, and revoking at Xero would
        # disconnect their organisations, so disconnecting only forgets the
        # tokens.
        pytest.param(
            "https://api.xero.com/mcp/v1",
            XERO_PROTECTED_RESOURCE,
            XERO_AUTH_SERVER,
            "xero_client_id",
            "xero_client_secret",
            None,
            id="xero",
        ),
        # Zoom advertises no revocation endpoint, so disconnecting only
        # forgets the tokens.
        pytest.param(
            "https://mcp.zoom.us/mcp/zoom/streamable",
            ZOOM_PROTECTED_RESOURCE,
            ZOOM_AUTH_SERVER,
            "zoom_mcp_client_id",
            "zoom_mcp_client_secret",
            None,
            id="zoom",
        ),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_registered_app_signs_in_with_its_configured_keys(
    client,
    server_url,
    protected_resource,
    auth_server,
    id_field,
    secret_field,
    revoke_url,
):
    with _discovering(protected_resource, auth_server, auth_server["issuer"]) as (
        _,
        settings,
        manager,
    ):
        setattr(settings.secrets, id_field, "registered-client-id")
        setattr(settings.secrets, secret_field, "registered-secret")

        response = await client.post("/oauth/login", json={"server_url": server_url})

    assert response.status_code == 200
    login_url = response.json()["login_url"]
    assert login_url.split("?")[0] == auth_server["authorization_endpoint"]
    query = parse_qs(urlsplit(login_url).query)
    assert query["client_id"] == ["registered-client-id"]
    assert query["resource"] == [protected_resource["resource"]]
    assert query["scope"] == [" ".join(protected_resource["scopes_supported"])]
    assert "registered-secret" not in login_url
    state = manager.store.store_state_token.call_args.kwargs["state_metadata"]
    assert state["client_secret"] == "registered-secret"
    assert state["token_endpoint_auth_method"] == "client_secret_basic"
    assert state["token_url"] == auth_server["token_endpoint"]
    assert state["revoke_url"] == revoke_url


@pytest.mark.parametrize(
    "host,app", PREREGISTERED_APPS.items(), ids=list(PREREGISTERED_APPS)
)
def test_every_registered_app_reads_settings_that_exist(host, app):
    assert {app.client_id_field, app.client_secret_field} <= Secrets.model_fields.keys()


# Zoom's authorization server is on a different host from its MCP server, so the
# host its metadata names is all that keeps the client secret on zoom.us.
@pytest.mark.parametrize(
    "endpoint,url",
    [
        pytest.param(
            "token_endpoint", "https://zoom.example.com/oauth/token", id="token"
        ),
        pytest.param(
            "authorization_endpoint",
            "https://example.com/oauth/authorize",
            id="authorize",
        ),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_registered_app_refuses_endpoints_off_its_hosts(client, endpoint, url):
    with _discovering(ZOOM_PROTECTED_RESOURCE, ZOOM_AUTH_SERVER, "https://zoom.us") as (
        auth_server,
        settings,
        manager,
    ):
        settings.secrets.zoom_mcp_client_id = "registered-client-id"
        settings.secrets.zoom_mcp_client_secret = "registered-secret"
        auth_server[endpoint] = url

        response = await client.post(
            "/oauth/login",
            json={"server_url": "https://mcp.zoom.us/mcp/zoom/streamable"},
        )

    assert response.status_code == 400
    assert "registered-secret" not in response.text
    manager.store.store_state_token.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_hubspot_without_an_app_says_sign_in_is_not_set_up(client, login):
    _, _, manager = login

    response = await client.post(
        "/oauth/login", json={"server_url": "https://mcp.hubspot.com/"}
    )

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["code"] == NO_OAUTH_CODE
    assert detail["message"].startswith(
        "Sign-in to mcp.hubspot.com is not set up on this platform yet"
    )
    manager.store.store_state_token.assert_not_called()


@pytest.mark.parametrize(
    "methods", [["client_secret_post"], ["client_secret_basic", "private_key_jwt"]]
)
@pytest.mark.asyncio(loop_scope="session")
async def test_unlisted_secret_only_server_is_refused_not_sent_a_placeholder(
    client, login, methods
):
    auth_server, _, manager = login
    auth_server["token_endpoint_auth_methods_supported"] = methods

    response = await client.post(
        "/oauth/login", json={"server_url": "https://mcp.vendor.example/mcp"}
    )

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["code"] == NO_OAUTH_CODE
    assert detail["message"] == (
        "Sign-in to mcp.vendor.example is not available on this platform: the "
        "server only accepts an OAuth app registered with it in advance, and "
        "none is registered for it here. "
        "You may need to provide an auth credential manually."
    )
    manager.store.store_state_token.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_cleartext_hubspot_url_is_refused_without_the_secret(client, login):
    _, settings, manager = login
    settings.secrets.hubspot_mcp_client_id = "hubspot-client-id"
    settings.secrets.hubspot_mcp_client_secret = "hubspot-secret"

    response = await client.post(
        "/oauth/login", json={"server_url": "http://mcp.hubspot.com"}
    )

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == NO_OAUTH_CODE
    manager.store.store_state_token.assert_not_called()


@pytest.mark.parametrize("methods", [["none"], ["client_secret_post", "none"], None])
@pytest.mark.asyncio(loop_scope="session")
async def test_server_accepting_public_clients_keeps_the_placeholder(
    client, login, methods
):
    auth_server, _, manager = login
    if methods is None:
        auth_server.pop("token_endpoint_auth_methods_supported")
    else:
        auth_server["token_endpoint_auth_methods_supported"] = methods

    response = await client.post(
        "/oauth/login", json={"server_url": "https://mcp.vendor.example/mcp"}
    )

    assert response.status_code == 200
    query = parse_qs(urlsplit(response.json()["login_url"]).query)
    assert query["client_id"] == ["autogpt-platform"]
    state = manager.store.store_state_token.call_args.kwargs["state_metadata"]
    assert state["client_secret"] == ""
    assert state["token_endpoint_auth_method"] == "none"
