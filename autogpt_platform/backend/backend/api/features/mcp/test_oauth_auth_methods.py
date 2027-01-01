import base64
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlparse

import fastapi
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_request_context
from autogpt_libs.auth.models import RequestContext

from backend.api.credential_scope import credential_user_id
from backend.api.features.mcp.routes import NO_OAUTH_CODE, router
from backend.data.model import OAuth2Credentials
from backend.integrations.creds_manager import create_mcp_oauth_handler
from backend.util.request import HTTPClientError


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


@pytest_asyncio.fixture(scope="module")
async def client():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


@pytest.fixture
def oauth_mocks():
    with (
        patch("backend.api.features.mcp.routes.MCPClient") as mcp_client,
        patch("backend.api.features.mcp.routes.creds_manager") as manager,
        patch("backend.api.features.mcp.routes.settings") as settings,
        patch("backend.api.features.mcp.routes.Requests") as requests,
        patch(
            "backend.api.features.mcp.routes.validate_url_host",
            new_callable=AsyncMock,
        ),
    ):
        metadata = {
            "issuer": "https://auth.example.com",
            "authorization_endpoint": "https://auth.example.com/authorize",
            "token_endpoint": "https://auth.example.com/token",
            "revocation_endpoint": "https://auth.example.com/revoke",
            "registration_endpoint": "https://auth.example.com/register",
            "token_endpoint_auth_methods_supported": ["none"],
        }
        mcp_client.return_value.discover_auth = AsyncMock(return_value=(None, False))
        mcp_client.return_value.discover_auth_server_metadata = AsyncMock(
            return_value=(metadata, "https://auth.example.com")
        )
        registration = {
            "client_id": "client:id",
            "client_secret": "<test secret>",
            "token_endpoint_auth_method": "none",
        }
        response = MagicMock()
        response.json.return_value = registration
        post = requests.return_value.post = AsyncMock(return_value=response)
        manager.store.store_state_token = AsyncMock(
            return_value=("state", "pkce-challenge")
        )
        manager.store.get_creds_by_provider = AsyncMock(return_value=[])
        manager.create = AsyncMock()
        settings.config.frontend_base_url = "https://app.example.com"
        yield metadata, registration, post, manager


@pytest.mark.parametrize(
    "advertised,requested,registered",
    [
        (["none"], "none", "none"),
        (["none"], "none", None),
        (["client_secret_basic"], "client_secret_basic", "client_secret_basic"),
        (["client_secret_post"], "client_secret_post", "client_secret_post"),
        (["client_secret_post", "none"], "none", "none"),
        (["client_secret_basic", "none"], "none", "none"),
        (["client_secret_basic", "client_secret_post", "none"], "none", "none"),
        (None, "client_secret_basic", "client_secret_basic"),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_registered_method_survives_token_lifecycle(
    client, oauth_mocks, advertised, requested, registered
):
    metadata, registration, post, manager = oauth_mocks
    if advertised is None:
        metadata.pop("token_endpoint_auth_methods_supported")
    else:
        metadata["token_endpoint_auth_methods_supported"] = advertised
    if registered is None:
        registration.pop("token_endpoint_auth_method")
        registered = requested
    else:
        registration["token_endpoint_auth_method"] = registered

    response = await client.post(
        "/oauth/login", json={"server_url": "https://mcp.example.com/mcp"}
    )

    assert response.status_code == 200
    assert post.call_args.kwargs["json"]["token_endpoint_auth_method"] == requested
    state_metadata = manager.store.store_state_token.call_args.kwargs["state_metadata"]
    assert state_metadata["token_endpoint_auth_method"] == registered
    assert state_metadata["client_secret"] == (
        "" if registered == "none" else "<test secret>"
    )
    assert "client_secret" not in response.text
    state = MagicMock(organization_id=None)
    state.state_metadata = state_metadata
    state.scopes = ["read"]
    state.code_verifier = "pkce-verifier"
    manager.store.verify_state_token = AsyncMock(return_value=state)

    with patch("backend.blocks.mcp.oauth.Requests") as token_requests:
        token_response = MagicMock()
        token_response.json.return_value = {
            "access_token": "<test-access-token>",
            "refresh_token": "<test-refresh-token>",
        }
        token_post = token_requests.return_value.post = AsyncMock(
            return_value=token_response
        )
        callback = await client.post(
            "/oauth/callback", json={"code": "code", "state_token": "state"}
        )
        assert callback.status_code == 200
        manager.store.verify_state_token.assert_awaited_once_with(
            "test-user-id", "state", "mcp"
        )
        exchange_args = token_post.call_args.kwargs
        assert exchange_args["data"]["code_verifier"] == "pkce-verifier"
        credentials = manager.create.call_args.args[1]
        assert credentials.metadata["mcp_token_endpoint_auth_method"] == registered
        assert credentials.metadata["mcp_client_secret"] == (
            "" if registered == "none" else "<test secret>"
        )
        assert "mcp_client_secret" not in callback.text
        await create_mcp_oauth_handler(credentials)._refresh_tokens(credentials)
        refresh_args = token_post.call_args.kwargs
        assert refresh_args["data"]["grant_type"] == "refresh_token"
        handler = create_mcp_oauth_handler(credentials)
        assert await handler.revoke_tokens(credentials)
        assert token_post.call_args.args[0] == "https://auth.example.com/revoke"
        revoke_args = token_post.call_args.kwargs
        assert revoke_args["data"]["token"] == "<test-access-token>"

    for args in (exchange_args, refresh_args, revoke_args):
        if registered == "client_secret_basic":
            assert (
                base64.b64decode(
                    args["headers"]["Authorization"].removeprefix("Basic ")
                ).decode()
                == "client%3Aid:%3Ctest+secret%3E"
            )
            # The id rides along for servers that do not read it from the
            # header (Miro answers "Missing client_id" otherwise); the
            # secret is what must stay out of the body.
            assert args["data"]["client_id"] == "client:id"
            assert "client_secret" not in args["data"]
            assert "client_secret" not in args["data"]
        else:
            assert "Authorization" not in args["headers"]
            assert args["data"]["client_id"] == "client:id"
            if registered == "none":
                assert "client_secret" not in args["data"]
            else:
                assert args["data"]["client_secret"] == "<test secret>"


@pytest.mark.parametrize("unsupported_at", ["metadata", "registration"])
@pytest.mark.asyncio(loop_scope="session")
async def test_unsupported_method_stops_login(client, oauth_mocks, unsupported_at):
    metadata, registration, post, manager = oauth_mocks
    if unsupported_at == "metadata":
        metadata["token_endpoint_auth_methods_supported"] = ["private_key_jwt"]
    else:
        registration["token_endpoint_auth_method"] = "private_key_jwt"

    response = await client.post(
        "/oauth/login", json={"server_url": "https://mcp.example.com/mcp"}
    )

    assert response.status_code == 400
    assert "authentication method" in response.json()["detail"]
    manager.store.store_state_token.assert_not_awaited()
    if unsupported_at == "metadata":
        post.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_missing_registered_secret_stops_login(client, oauth_mocks):
    metadata, registration, _, manager = oauth_mocks
    metadata["token_endpoint_auth_methods_supported"] = ["client_secret_post"]
    registration["token_endpoint_auth_method"] = "client_secret_post"
    registration.pop("client_secret")

    response = await client.post(
        "/oauth/login", json={"server_url": "https://mcp.example.com/mcp"}
    )

    assert response.status_code == 400
    assert "client secret" in response.json()["detail"]
    manager.store.store_state_token.assert_not_awaited()


@pytest.mark.parametrize(
    "failure", ["http_error", "missing_id", "empty_id", "invalid_url"]
)
@pytest.mark.asyncio(loop_scope="session")
async def test_failed_registration_does_not_open_an_unregistered_login(
    client, oauth_mocks, failure
):
    _, registration, post, manager = oauth_mocks
    if failure == "http_error":
        post.side_effect = HTTPClientError("Registration denied", 403)
    elif failure == "missing_id":
        registration.pop("client_id")
    elif failure == "empty_id":
        registration["client_id"] = ""

    with patch(
        "backend.api.features.mcp.routes.validate_url_host",
        new_callable=AsyncMock,
    ) as validate:
        if failure == "invalid_url":
            validate.side_effect = [None, ValueError("Private host")]
        response = await client.post(
            "/oauth/login", json={"server_url": "https://mcp.example.com/mcp"}
        )

    assert response.status_code == 400
    assert "register" in response.json()["detail"].lower()
    manager.store.store_state_token.assert_not_awaited()
    if failure == "invalid_url":
        post.assert_not_awaited()


@pytest.mark.parametrize("scope_source", ["resource", "authorization_server"])
@pytest.mark.asyncio(loop_scope="session")
async def test_discovered_required_scopes_are_included(
    client, oauth_mocks, scope_source
):
    metadata, _, post, manager = oauth_mocks
    required_scopes = ["openid", "offline_access"]
    metadata["scopes_supported"] = (
        ["other_scope"] if scope_source == "resource" else required_scopes
    )
    resource = {
        "resource": "https://mcp.example.com/mcp",
        "authorization_servers": ["https://auth.example.com"],
    }
    if scope_source == "resource":
        resource["scopes_supported"] = required_scopes
    with patch("backend.api.features.mcp.routes.MCPClient") as mcp_client:
        mcp_client.return_value.discover_auth = AsyncMock(
            return_value=(resource, False)
        )
        mcp_client.return_value.discover_auth_server_metadata = AsyncMock(
            return_value=(metadata, "https://auth.example.com")
        )
        response = await client.post(
            "/oauth/login", json={"server_url": "https://mcp.example.com/mcp"}
        )

    assert response.status_code == 200
    assert parse_qs(urlparse(response.json()["login_url"]).query)["scope"] == [
        "openid offline_access"
    ]
    assert manager.store.store_state_token.call_args.args[2] == required_scopes
    assert post.call_args.kwargs["json"]["scope"] == "openid offline_access"


@pytest.mark.parametrize(
    "advertised,expected",
    [
        (
            ["authorization_code", "refresh_token"],
            ["authorization_code", "refresh_token"],
        ),
        (
            ["refresh_token", "authorization_code"],
            ["authorization_code", "refresh_token"],
        ),
        (["authorization_code"], ["authorization_code"]),
        ([], ["authorization_code"]),
        (None, ["authorization_code"]),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_registration_requests_only_advertised_refresh_grant(
    client, oauth_mocks, advertised, expected
):
    metadata, _, post, _ = oauth_mocks
    if advertised is not None:
        metadata["grant_types_supported"] = advertised

    response = await client.post(
        "/oauth/login", json={"server_url": "https://mcp.example.com/mcp"}
    )

    assert response.status_code == 200
    payload = post.call_args.kwargs["json"]
    assert payload["grant_types"] == expected
    assert "scope" not in payload


@pytest.mark.parametrize(
    "requested,expected",
    [
        (["read"], ["read"]),
        ([], []),
        (None, ["read", "write"]),
        (
            ["mcp:read", "https://api.example.com/scope"],
            ["mcp:read", "https://api.example.com/scope"],
        ),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_explicit_scopes_propagate_to_registration_state_and_login(
    client, oauth_mocks, requested, expected
):
    metadata, _, post, manager = oauth_mocks
    metadata["scopes_supported"] = ["read", "write"]

    response = await client.post(
        "/oauth/login",
        json={"server_url": "https://mcp.example.com/mcp", "scopes": requested},
    )

    assert response.status_code == 200
    assert manager.store.store_state_token.call_args.args[2] == expected
    payload = post.call_args.kwargs["json"]
    query = parse_qs(urlparse(response.json()["login_url"]).query)
    if expected:
        assert payload["scope"] == " ".join(expected)
        assert query["scope"] == [" ".join(expected)]
    else:
        assert "scope" not in payload
        assert "scope" not in query


@pytest.mark.parametrize(
    "scope", ["", "read write", " read", "read\twrite", "read\nwrite", "read\x00write"]
)
@pytest.mark.asyncio(loop_scope="session")
async def test_invalid_explicit_scope_does_not_register(client, oauth_mocks, scope):
    _, _, post, manager = oauth_mocks

    response = await client.post(
        "/oauth/login",
        json={"server_url": "https://mcp.example.com/mcp", "scopes": [scope]},
    )

    assert response.status_code == 422
    post.assert_not_awaited()
    manager.store.store_state_token.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_issuer_mismatch_rejected_before_registration(client, oauth_mocks):
    metadata, _, post, manager = oauth_mocks
    metadata["issuer"] = "https://another.example.com"

    response = await client.post(
        "/oauth/login", json={"server_url": "https://mcp.example.com/mcp"}
    )

    assert response.status_code == 400
    assert "issuer" in response.json()["detail"].lower()
    post.assert_not_awaited()
    manager.store.store_state_token.assert_not_awaited()


@pytest.mark.parametrize(
    "server_url,scope_override,expected",
    [
        ("https://mcp.customer.io/mcp", None, ["read", "write"]),
        ("https://MCP.CUSTOMER.IO:443/mcp/", None, ["read", "write"]),
        ("https://mcp-eu.customer.io/mcp", None, ["read", "write"]),
        ("https://mcp.customer.io/mcp", ["read"], ["read"]),
        ("https://mcp.customer.io/mcp", [], []),
        ("https://mcp.craft.do/my/mcp", None, []),
        ("https://unknown.example.com/mcp", None, ["discovered"]),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_catalog_defaults_apply_to_generic_oauth_login(
    client, oauth_mocks, server_url, scope_override, expected
):
    metadata, _, post, manager = oauth_mocks
    metadata["scopes_supported"] = ["discovered"]

    response = await client.post(
        "/oauth/login", json={"server_url": server_url, "scopes": scope_override}
    )

    assert response.status_code == 200
    assert manager.store.store_state_token.call_args.args[2] == expected
    assert post.call_args.kwargs["json"].get("scope") == (
        " ".join(expected) if expected else None
    )
    assert parse_qs(urlparse(response.json()["login_url"]).query).get("scope") == (
        [" ".join(expected)] if expected else None
    )


CLOUDFLARE_IDENTITY_SCOPES = ["user:read", "account:read"]
CLOUDFLARE_ADVERTISED_SCOPES = [
    "offline_access",
    *CLOUDFLARE_IDENTITY_SCOPES,
    "dns.read",
    "dns.write",
]


@pytest.mark.parametrize(
    "server_url,advertised,expected",
    [
        (
            "https://mcp.cloudflare.com/mcp",
            CLOUDFLARE_ADVERTISED_SCOPES,
            CLOUDFLARE_ADVERTISED_SCOPES,
        ),
        ("https://mcp.cloudflare.com/mcp", None, CLOUDFLARE_IDENTITY_SCOPES),
        (
            "https://unknown.example.com/mcp",
            CLOUDFLARE_ADVERTISED_SCOPES,
            CLOUDFLARE_IDENTITY_SCOPES,
        ),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_catalog_entry_can_request_every_advertised_scope(
    client, oauth_mocks, server_url, advertised, expected
):
    metadata, _, post, manager = oauth_mocks
    if advertised is not None:
        metadata["scopes_supported"] = advertised
    resource = {
        "resource": server_url,
        "authorization_servers": ["https://auth.example.com"],
        "scopes_supported": CLOUDFLARE_IDENTITY_SCOPES,
    }
    with patch("backend.api.features.mcp.routes.MCPClient") as mcp_client:
        mcp_client.return_value.discover_auth = AsyncMock(
            return_value=(resource, False)
        )
        mcp_client.return_value.discover_auth_server_metadata = AsyncMock(
            return_value=(metadata, "https://auth.example.com")
        )
        response = await client.post("/oauth/login", json={"server_url": server_url})

    assert response.status_code == 200
    assert manager.store.store_state_token.call_args.args[2] == expected
    assert post.call_args.kwargs["json"]["scope"] == " ".join(expected)
    assert parse_qs(urlparse(response.json()["login_url"]).query)["scope"] == [
        " ".join(expected)
    ]


@pytest.mark.parametrize(
    "provider_name",
    ["mcp_antimetal", "mcp_brevo", "mcp_intercom"],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_token_connections_do_not_start_oauth(client, oauth_mocks, provider_name):
    from backend.integrations.mcp_catalog import get_mcp_catalog

    entry = next(entry for entry in get_mcp_catalog() if entry.name == provider_name)
    _, _, post, manager = oauth_mocks
    with patch("backend.api.features.mcp.routes.MCPClient") as mcp_client:
        response = await client.post(
            "/oauth/login", json={"server_url": entry.mcp_server.server_url}
        )

    assert response.status_code == 400
    detail = response.json()["detail"]
    # The code is what sends the connect panel to its manual-token form; these
    # services have no OAuth to offer under any wording of the message.
    assert detail["code"] == NO_OAUTH_CODE
    assert entry.display_name in detail["message"]
    assert "authentication" in detail["message"]
    mcp_client.assert_not_called()
    post.assert_not_awaited()
    manager.store.store_state_token.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_reconnect_replaces_credentials_under_either_url(client, oauth_mocks):
    """Context7 and Parallel sign in at one URL and serve tools at another.

    The new credential is filed under the tools URL, so the cleanup has to
    look for the old one there too — matching on the sign-in URL found
    nothing and left a dead token behind on every reconnection.
    """
    _, _, _, manager = oauth_mocks
    sign_in_url = "https://mcp.context7.com/mcp/oauth"
    tools_url = "https://mcp.context7.com/mcp"

    stale = MagicMock(spec=OAuth2Credentials)
    stale.id = "stale-credential-id"
    stale.metadata = {"mcp_server_url": tools_url}
    # Credentials stored before the URL was normalised sit under the sign-in
    # URL instead, and have to be swept up by the same pass.
    legacy = MagicMock(spec=OAuth2Credentials)
    legacy.id = "legacy-credential-id"
    legacy.metadata = {"mcp_server_url": sign_in_url}
    manager.store.get_creds_by_provider = AsyncMock(return_value=[stale, legacy])
    manager.store.delete_creds_by_id = AsyncMock()

    state = MagicMock(organization_id=None)
    state.state_metadata = {
        "server_url": sign_in_url,
        "client_id": "client:id",
        "client_secret": "",
        "authorize_url": "https://auth.example.com/authorize",
        "token_url": "https://auth.example.com/token",
        "token_endpoint_auth_method": "none",
    }
    state.scopes = ["read"]
    state.code_verifier = "pkce-verifier"
    manager.store.verify_state_token = AsyncMock(return_value=state)

    with patch("backend.blocks.mcp.oauth.Requests") as token_requests:
        token_response = MagicMock()
        token_response.json.return_value = {"access_token": "<test-access-token>"}
        token_requests.return_value.post = AsyncMock(return_value=token_response)
        callback = await client.post(
            "/oauth/callback", json={"code": "code", "state_token": "state"}
        )

    assert callback.status_code == 200
    assert manager.create.call_args.args[1].metadata["mcp_server_url"] == tools_url
    deleted = {
        call.args[1] for call in manager.store.delete_creds_by_id.await_args_list
    }
    assert deleted == {"stale-credential-id", "legacy-credential-id"}
