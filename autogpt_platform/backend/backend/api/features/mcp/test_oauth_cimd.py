"""Sign-in with AutoGPT's Client ID Metadata Document.

The client is chosen in this order: the app registered with the server in
advance, then Dynamic Client Registration, then the document, which also
stands in when registration fails. A document client is public: its ID is the
document's URL on the frontend, and the code is redeemed with PKCE and no
secret.
"""

from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import fastapi
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_request_context
from autogpt_libs.auth.models import RequestContext

from backend.api.credential_scope import credential_user_id
from backend.api.features.mcp.client_metadata_document import (
    CLIENT_METADATA_PATH,
    get_client_metadata_document,
    not_approved_message,
)
from backend.api.features.mcp.routes import NO_OAUTH_CODE, router
from backend.integrations.creds_manager import create_mcp_oauth_handler
from backend.integrations.oauth.base import SIGN_IN_NOT_FINISHED
from backend.util.request import HTTPClientError

FRONTEND = "https://platform.agpt.co"
DOCUMENT = f"{FRONTEND}/oauth/client-metadata.json"
CALLBACK = f"{FRONTEND}/auth/integrations/mcp_callback"
SERVER_URL = "https://mcp.vendor.example/mcp"
ISSUER = "https://auth.vendor.example"
REGISTERED_ID = "registered-client-id"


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


class _SignIn:
    """What a test arranges about the server, and what the route did."""

    def __init__(
        self,
        mcp_client: MagicMock,
        manager: MagicMock,
        settings: MagicMock,
        registration_post: AsyncMock,
    ):
        self.mcp_client = mcp_client
        self.manager = manager
        self.settings = settings
        self.registration_post = registration_post
        self.protected_resource = {
            "resource": SERVER_URL,
            "authorization_servers": [ISSUER],
        }
        # A server that takes client metadata documents and no registrations.
        self.metadata = {
            "issuer": ISSUER,
            "authorization_endpoint": f"{ISSUER}/authorize",
            "token_endpoint": f"{ISSUER}/token",
            "revocation_endpoint": f"{ISSUER}/revoke",
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "token_endpoint_auth_methods_supported": ["none", "client_secret_post"],
            "code_challenge_methods_supported": ["S256"],
            "client_id_metadata_document_supported": True,
        }
        self.registration = {
            "client_id": REGISTERED_ID,
            "token_endpoint_auth_method": "none",
        }

    def discovered(self, issuer: str = ISSUER):
        self.mcp_client.return_value.discover_auth = AsyncMock(
            return_value=(self.protected_resource, False)
        )
        self.mcp_client.return_value.discover_auth_server_metadata = AsyncMock(
            return_value=(self.metadata, issuer)
        )

    @property
    def state(self) -> dict:
        return self.manager.store.store_state_token.call_args.kwargs["state_metadata"]


@pytest.fixture
def sign_in():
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
        post = requests.return_value.post = AsyncMock()
        arranged = _SignIn(mcp_client, manager, settings, post)
        response = MagicMock()
        response.json.side_effect = lambda: arranged.registration
        post.return_value = response
        manager.store.store_state_token = AsyncMock(
            return_value=("state-abc", "challenge-xyz")
        )
        manager.store.get_creds_by_provider = AsyncMock(return_value=[])
        manager.create = AsyncMock()
        settings.config.frontend_base_url = FRONTEND
        settings.secrets.hubspot_mcp_client_id = ""
        settings.secrets.hubspot_mcp_client_secret = ""
        arranged.discovered()
        yield arranged


async def _login(client, server_url: str = SERVER_URL) -> httpx.Response:
    return await client.post("/oauth/login", json={"server_url": server_url})


def _query(response: httpx.Response) -> dict[str, list[str]]:
    return parse_qs(urlsplit(response.json()["login_url"]).query)


@pytest.mark.parametrize(
    "frontend", ["https://platform.agpt.co", "https://dev-builder.agpt.co"]
)
@pytest.mark.asyncio(loop_scope="session")
async def test_server_without_registration_signs_in_with_the_document(
    client, sign_in, frontend
):
    sign_in.settings.config.frontend_base_url = frontend

    response = await _login(client)

    assert response.status_code == 200
    assert response.json()["uses_client_metadata_document"] is True
    query = _query(response)
    assert query["client_id"] == [f"{frontend}/oauth/client-metadata.json"]
    # The only redirect URI the frontend's document lists.
    assert query["redirect_uri"] == [f"{frontend}/auth/integrations/mcp_callback"]
    assert query["code_challenge"] == ["challenge-xyz"]
    assert query["code_challenge_method"] == ["S256"]
    assert query["resource"] == [SERVER_URL]
    state = sign_in.state
    assert state["client_id"] == f"{frontend}/oauth/client-metadata.json"
    assert state["client_secret"] == ""
    assert state["token_endpoint_auth_method"] == "none"
    assert state["uses_client_metadata_document"] is True
    assert state["revoke_url"] == f"{ISSUER}/revoke"
    sign_in.registration_post.assert_not_awaited()


@pytest.mark.parametrize(
    "frontend,origin",
    [
        ("https://platform.agpt.co", "https://platform.agpt.co"),
        ("https://dev-builder.agpt.co", "https://dev-builder.agpt.co"),
        ("https://autogpt.example.com:8443", "https://autogpt.example.com:8443"),
        # A browser's own spellings of the same origin.
        ("https://platform.agpt.co:443", "https://platform.agpt.co"),
        ("https://platform.agpt.co/", "https://platform.agpt.co"),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_sign_in_sends_the_client_id_and_redirect_uri_the_document_names(
    client, sign_in, frontend, origin
):
    # Both read the deployment's frontend address, as in production.
    sign_in.settings.config.frontend_base_url = frontend
    with patch(
        "backend.api.features.mcp.client_metadata_document.settings"
    ) as document_settings:
        document_settings.config.frontend_base_url = frontend
        login = await _login(client)
        document = await get_client_metadata_document()

    query = _query(login)
    assert query["client_id"] == [document.client_id]
    assert query["redirect_uri"][0] in document.redirect_uris
    # What the authorization server fetches is the document it names.
    assert document.client_id == f"{origin}{CLIENT_METADATA_PATH}"
    assert document.redirect_uris == [f"{origin}/auth/integrations/mcp_callback"]


@pytest.mark.asyncio(loop_scope="session")
async def test_registration_comes_before_the_document(client, sign_in):
    sign_in.metadata["registration_endpoint"] = f"{ISSUER}/register"

    response = await _login(client)

    assert response.status_code == 200
    assert response.json()["uses_client_metadata_document"] is False
    assert _query(response)["client_id"] == [REGISTERED_ID]
    assert sign_in.state["client_id"] == REGISTERED_ID
    assert sign_in.state["uses_client_metadata_document"] is False
    sign_in.registration_post.assert_awaited_once()


@pytest.mark.parametrize(
    "refusal",
    [
        # What a server that registers only the redirect URLs it knows answers.
        pytest.param(
            HTTPClientError("HTTP 400", 400, b'{"error": "invalid_redirect_uri"}'),
            id="redirect-refused",
        ),
        pytest.param(HTTPClientError("HTTP 403", 403), id="forbidden"),
        pytest.param("no-client-id", id="unusable-answer"),
        pytest.param("http-endpoint", id="registration-url-refused"),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_refused_registration_falls_back_to_the_document(
    client, sign_in, refusal
):
    sign_in.metadata["registration_endpoint"] = f"{ISSUER}/register"
    if refusal == "no-client-id":
        sign_in.registration.pop("client_id")
    elif refusal == "http-endpoint":
        sign_in.metadata["registration_endpoint"] = "http://auth.vendor.example/reg"
    else:
        sign_in.registration_post.side_effect = refusal

    response = await _login(client)

    assert response.status_code == 200
    assert response.json()["uses_client_metadata_document"] is True
    assert _query(response)["client_id"] == [DOCUMENT]
    assert sign_in.state["client_secret"] == ""
    assert sign_in.state["token_endpoint_auth_method"] == "none"


@pytest.mark.parametrize(
    "unusable",
    [
        pytest.param({"frontend": "http://localhost:3000"}, id="frontend-not-https"),
        pytest.param({"advertised": False}, id="not-advertised"),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_refused_registration_without_the_document_is_still_an_error(
    client, sign_in, unusable
):
    sign_in.metadata["registration_endpoint"] = f"{ISSUER}/register"
    sign_in.registration_post.side_effect = HTTPClientError("HTTP 400", 400)
    if "frontend" in unusable:
        sign_in.settings.config.frontend_base_url = unusable["frontend"]
    else:
        sign_in.metadata["client_id_metadata_document_supported"] = False

    response = await _login(client)

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Could not register an OAuth client with this MCP server. "
        "Use a manual auth credential if supported."
    )
    sign_in.manager.store.store_state_token.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_an_app_registered_in_advance_comes_first(client, sign_in):
    sign_in.settings.secrets.hubspot_mcp_client_id = "hubspot-client-id"
    sign_in.settings.secrets.hubspot_mcp_client_secret = "hubspot-secret"
    sign_in.protected_resource = {
        "resource": "https://mcp.hubspot.com",
        "authorization_servers": ["https://mcp.hubspot.com"],
    }
    # The server would also register a client and take the document.
    sign_in.metadata.update(
        issuer="https://mcp.hubspot.com",
        authorization_endpoint="https://mcp.hubspot.com/oauth/authorize/user",
        token_endpoint="https://mcp.hubspot.com/oauth/v3/token",
        registration_endpoint="https://mcp.hubspot.com/oauth/register",
    )
    sign_in.metadata.pop("revocation_endpoint")
    sign_in.discovered("https://mcp.hubspot.com")

    response = await _login(client, "https://mcp.hubspot.com")

    assert response.status_code == 200
    assert response.json()["uses_client_metadata_document"] is False
    assert _query(response)["client_id"] == ["hubspot-client-id"]
    assert sign_in.state["client_id"] == "hubspot-client-id"
    sign_in.registration_post.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_a_server_awaiting_its_app_here_takes_the_document_meanwhile(
    client, sign_in
):
    sign_in.metadata.update(
        issuer="https://mcp.hubspot.com",
        authorization_endpoint="https://mcp.hubspot.com/oauth/authorize/user",
        token_endpoint="https://mcp.hubspot.com/oauth/v3/token",
    )
    sign_in.discovered("https://mcp.hubspot.com")

    response = await _login(client, "https://mcp.hubspot.com")

    assert response.status_code == 200
    assert _query(response)["client_id"] == [DOCUMENT]


@pytest.mark.parametrize(
    "frontend",
    [
        pytest.param("http://localhost:3000", id="local"),
        pytest.param("https://autogpt.example.com:08443", id="padded-port"),
        pytest.param("https://Platform.agpt.co", id="uppercase-host"),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_without_a_document_url_a_public_server_keeps_the_placeholder(
    client, sign_in, frontend
):
    sign_in.settings.config.frontend_base_url = frontend

    response = await _login(client)

    assert response.status_code == 200
    assert response.json()["uses_client_metadata_document"] is False
    assert _query(response)["client_id"] == ["autogpt-platform"]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_server_that_takes_only_keyed_clients_is_refused(client, sign_in):
    sign_in.metadata["token_endpoint_auth_methods_supported"] = ["private_key_jwt"]

    response = await _login(client)

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == NO_OAUTH_CODE
    sign_in.manager.store.store_state_token.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_a_server_found_through_its_link_takes_the_document(client, sign_in):
    # Only the server's link leads to metadata; the well-known URLs give none.
    sign_in.mcp_client.return_value.discover_auth = AsyncMock(
        side_effect=[(sign_in.protected_resource, True), (None, False)]
    )
    sign_in.mcp_client.return_value.discover_auth_server_metadata = AsyncMock(
        side_effect=[(sign_in.metadata, ISSUER), None]
    )

    response = await _login(client)

    assert response.status_code == 200
    assert _query(response)["client_id"] == [DOCUMENT]


@pytest.mark.asyncio(loop_scope="session")
async def test_the_document_keeps_the_issuer_and_revocation_checks(client, sign_in):
    sign_in.metadata["authorization_response_iss_parameter_supported"] = True
    sign_in.metadata["revocation_endpoint"] = "http://auth.vendor.example/revoke"

    response = await _login(client)

    assert response.status_code == 200
    assert sign_in.state["issuer"] == ISSUER
    assert sign_in.state["iss_required"] is True
    # Revocation carries the token, so never over plain HTTP.
    assert sign_in.state["revoke_url"] is None


def _verified(sign_in: _SignIn, state_metadata: dict) -> None:
    state = MagicMock(organization_id=None)
    state.state_metadata = state_metadata
    state.scopes = []
    state.code_verifier = "pkce-verifier"
    sign_in.manager.store.verify_state_token = AsyncMock(return_value=state)


@pytest.mark.asyncio(loop_scope="session")
async def test_the_document_client_redeems_refreshes_and_revokes_without_a_secret(
    client, sign_in
):
    await _login(client)
    _verified(sign_in, sign_in.state)

    with patch("backend.blocks.mcp.oauth.Requests") as token_requests:
        token_response = MagicMock()
        token_response.json.return_value = {
            "access_token": "<test-access-token>",
            "refresh_token": "<test-refresh-token>",
            "expires_in": 3600,
        }
        token_post = token_requests.return_value.post = AsyncMock(
            return_value=token_response
        )

        callback = await client.post(
            "/oauth/callback", json={"code": "code", "state_token": "state-abc"}
        )
        assert callback.status_code == 200
        exchange = token_post.call_args
        credentials = sign_in.manager.create.call_args.args[1]
        await create_mcp_oauth_handler(credentials)._refresh_tokens(credentials)
        refresh = token_post.call_args
        assert await create_mcp_oauth_handler(credentials).revoke_tokens(credentials)
        revoke = token_post.call_args

    assert exchange.args[0] == f"{ISSUER}/token"
    assert exchange.kwargs["data"]["grant_type"] == "authorization_code"
    assert exchange.kwargs["data"]["code_verifier"] == "pkce-verifier"
    assert exchange.kwargs["data"]["redirect_uri"] == CALLBACK
    assert refresh.kwargs["data"]["grant_type"] == "refresh_token"
    assert refresh.kwargs["data"]["refresh_token"] == "<test-refresh-token>"
    assert revoke.args[0] == f"{ISSUER}/revoke"
    for call in (exchange, refresh, revoke):
        assert call.kwargs["data"]["client_id"] == DOCUMENT
        assert "client_secret" not in call.kwargs["data"]
        assert "Authorization" not in call.kwargs["headers"]
    assert credentials.metadata["mcp_client_id"] == DOCUMENT
    assert credentials.metadata["mcp_client_secret"] == ""
    assert credentials.metadata["mcp_token_endpoint_auth_method"] == "none"


# What the connect panel reads as "no OAuth here", so it offers the token form.
_NOT_APPROVED = {
    "code": NO_OAUTH_CODE,
    "message": f"{not_approved_message('mcp.vendor.example')} "
    "You may need to provide an auth credential manually.",
}


@pytest.mark.parametrize(
    "answer,uses_document,detail",
    [
        pytest.param(
            HTTPClientError("HTTP 401", 401, b'{"error": "invalid_client"}'),
            True,
            _NOT_APPROVED,
            id="document-not-approved",
        ),
        pytest.param(
            HTTPClientError("HTTP 400", 400, b'{"error": "unauthorized_client"}'),
            True,
            _NOT_APPROVED,
            id="document-not-allowed",
        ),
        pytest.param(
            HTTPClientError("HTTP 400", 400, b'{"error": "invalid_grant"}'),
            True,
            SIGN_IN_NOT_FINISHED,
            id="document-code-expired",
        ),
        pytest.param(
            HTTPClientError("HTTP 401", 401, b'{"error": "invalid_client"}'),
            False,
            SIGN_IN_NOT_FINISHED,
            id="registered-client-refused",
        ),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_a_refused_document_says_the_server_has_not_approved_autogpt(
    client, sign_in, answer, uses_document, detail
):
    await _login(client)
    _verified(
        sign_in, {**sign_in.state, "uses_client_metadata_document": uses_document}
    )

    with patch("backend.blocks.mcp.oauth.Requests") as token_requests:
        token_requests.return_value.post = AsyncMock(side_effect=answer)
        callback = await client.post(
            "/oauth/callback", json={"code": "code", "state_token": "state-abc"}
        )

    assert callback.status_code == 400
    assert callback.json()["detail"] == detail
    sign_in.manager.create.assert_not_awaited()
