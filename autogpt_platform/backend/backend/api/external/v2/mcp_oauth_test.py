"""An MCP client signs in to the MCP server with OAuth, from the 401 alone.

Driven by the MCP SDK's own OAuth client against the real app and database:
it discovers the provider from the 401, registers itself if it has no client
ID, sends the user to consent, redeems the code at the token endpoint the way
RFC 6749 clients do, and then calls the MCP server with the token it got.
"""

import secrets
import uuid
from collections.abc import AsyncGenerator
from typing import Any, Optional
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
import pytest_asyncio
from autogpt_libs.api_key.keysmith import APIKeySmith
from autogpt_libs.auth import get_user_id
from mcp.client.auth import OAuthClientProvider
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken
from prisma.enums import APIKeyPermission
from prisma.models import OAuthApplication as PrismaOAuthApplication

from backend.api.external.v2.mcp_scopes import mcp_scopes
from backend.api.external.v2.mcp_server import mcp_mount, protected_resource_metadata
from backend.api.features import oauth_client_metadata, oauth_registration
from backend.api.features.oauth_client_metadata import ClientMetadataDocument
from backend.api.features.oauth_metadata import AUTHORIZE_PAGE_PATH
from backend.api.rest_api import app
from backend.data.auth.oauth import ACCESS_TOKEN_TTL
from backend.data.user import get_or_create_user_with_status

# Fixed, so reruns reuse one user instead of adding one per run.
USER_ID = "3c1a6c0e-6b51-4f0e-9a51-7d1c2f9e4a10"
REDIRECT_URI = "http://localhost:8765/callback"
INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "1"},
    },
}


@pytest_asyncio.fixture(loop_scope="session")
async def mcp_user(server) -> str:
    await get_or_create_user_with_status(
        {"sub": USER_ID, "email": "mcp-oauth-test@example.com"}
    )
    return USER_ID


@pytest_asyncio.fixture(loop_scope="session")
async def oauth_app(mcp_user: str) -> AsyncGenerator[OAuthClientInformationFull, None]:
    """A pre-registered app allowed every scope the MCP server asks for."""
    client_id = f"test_client_{secrets.token_urlsafe(8)}"
    client_secret = f"agpt_secret_{secrets.token_urlsafe(16)}"
    secret_hash, secret_salt = APIKeySmith().hash_key(client_secret)
    app_row = await PrismaOAuthApplication.prisma().create(
        data={
            "id": str(uuid.uuid4()),
            "name": "MCP OAuth test client",
            "clientId": client_id,
            "clientSecret": secret_hash,
            "clientSecretSalt": secret_salt,
            "redirectUris": [REDIRECT_URI],
            "scopes": [APIKeyPermission(s) for s in mcp_scopes()],
            "ownerId": USER_ID,
        }
    )
    yield OAuthClientInformationFull(
        client_id=client_id, client_secret=client_secret, redirect_uris=[REDIRECT_URI]
    )
    await PrismaOAuthApplication.prisma().delete(where={"id": app_row.id})


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("auth_method", ["client_secret_basic", "client_secret_post"])
async def test_an_mcp_client_signs_in_with_a_pre_registered_app(
    oauth_app: OAuthClientInformationFull,
    auth_method: str,
    monkeypatch: pytest.MonkeyPatch,
):
    storage = _Storage(
        oauth_app.model_copy(update={"token_endpoint_auth_method": auth_method})
    )
    consent = await _sign_in(
        storage, OAuthClientMetadata(redirect_uris=[REDIRECT_URI]), monkeypatch
    )

    assert urlparse(consent.authorization_url).path == AUTHORIZE_PAGE_PATH
    assert storage.tokens is not None
    assert set((storage.tokens.scope or "").split()) == set(mcp_scopes())
    assert 0 < (storage.tokens.expires_in or 0) <= ACCESS_TOKEN_TTL.total_seconds()


@pytest.mark.asyncio(loop_scope="session")
async def test_an_mcp_client_signs_in_at_the_url_without_its_trailing_slash(
    oauth_app: OAuthClientInformationFull, monkeypatch: pytest.MonkeyPatch
):
    """Claude's connector sends the server URL without its trailing slash and
    follows no redirect. The URL the resource document names is that one."""
    storage = _Storage(
        oauth_app.model_copy(
            update={"token_endpoint_auth_method": "client_secret_post"}
        )
    )

    await _sign_in(
        storage,
        OAuthClientMetadata(redirect_uris=[REDIRECT_URI]),
        monkeypatch,
        trailing_slash="",
    )

    assert storage.tokens is not None
    assert not str(protected_resource_metadata().resource).endswith("/")


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "redirect_uri",
    [REDIRECT_URI, "https://agents.example/oauth/callback"],
    ids=["an app on this computer", "a website"],
)
async def test_an_mcp_client_registers_itself_and_signs_in(
    mcp_user: str,
    monkeypatch: pytest.MonkeyPatch,
    fresh_registration_limits: None,
    redirect_uri: str,
):
    monkeypatch.setattr(
        oauth_registration.settings.config, "oauth_dynamic_client_registration", True
    )
    storage = _Storage(None)
    try:
        await _sign_in(
            storage,
            OAuthClientMetadata(
                redirect_uris=[redirect_uri],
                token_endpoint_auth_method="none",
                client_name="MCP test client",
            ),
            monkeypatch,
        )
    finally:
        if storage.client_info:
            await PrismaOAuthApplication.prisma().delete_many(
                where={"clientId": storage.client_info.client_id}
            )

    assert storage.client_info is not None
    assert storage.client_info.client_secret is None
    assert storage.tokens is not None
    assert set((storage.tokens.scope or "").split()) == set(mcp_scopes())
    assert 0 < (storage.tokens.expires_in or 0) <= ACCESS_TOKEN_TTL.total_seconds()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "auth_members",
    [
        {},
        # ChatGPT's: it prefers private_key_jwt, which this server doesn't
        # advertise, so it signs in with none, and it adds a grant type.
        {
            "token_endpoint_auth_method": "private_key_jwt",
            "token_endpoint_auth_methods_supported": ["none", "private_key_jwt"],
            "grant_types": [
                "authorization_code",
                "refresh_token",
                "urn:ietf:params:oauth:grant-type:jwt-bearer",
            ],
        },
    ],
    ids=["a public client's document", "ChatGPT's document"],
)
async def test_an_mcp_client_signs_in_with_a_metadata_document(
    mcp_user: str,
    monkeypatch: pytest.MonkeyPatch,
    fresh_metadata_document_limits: None,
    auth_members: dict[str, Any],
):
    """Given a metadata URL, the SDK's client uses it as its client ID once the
    server advertises support, with registration off. The server fetches the
    document (stubbed here) and accepts its port-less loopback redirect on
    the port the client listens on, as it must for Claude Code."""
    # Its own URL each run, so the fresh marker the sign-in leaves in Redis
    # belongs to no other run.
    client_id = f"https://agents.example/{uuid.uuid4().hex}/client.json"
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_client_id_metadata_documents",
        True,
    )
    document = ClientMetadataDocument(
        client_id=client_id,
        client_name="MCP test client",
        redirect_uris=["http://localhost/callback"],
        **auth_members,
    )
    fetch = AsyncMock(return_value=(document, 300))
    monkeypatch.setattr(oauth_client_metadata, "_fetch", fetch)
    storage = _Storage(None)
    try:
        await _sign_in(
            storage,
            OAuthClientMetadata(
                redirect_uris=[REDIRECT_URI],
                token_endpoint_auth_method="none",
                client_name="MCP test client",
            ),
            monkeypatch,
            client_metadata_url=client_id,
        )
    finally:
        await PrismaOAuthApplication.prisma().delete_many(where={"clientId": client_id})

    fetch.assert_awaited_with(client_id)
    assert storage.client_info is not None
    assert storage.client_info.client_id == client_id
    assert storage.tokens is not None
    assert set((storage.tokens.scope or "").split()) == set(mcp_scopes())


async def _sign_in(
    storage: "_Storage",
    client_metadata: OAuthClientMetadata,
    monkeypatch: pytest.MonkeyPatch,
    client_metadata_url: Optional[str] = None,
    trailing_slash: str = "/",
) -> "_ConsentPage":
    """Call the MCP server as a signed-out client; it must sign in to get a 200.
    Like Claude, the client follows no redirect."""
    server_url = str(protected_resource_metadata().resource)
    consent = _ConsentPage()
    provider = OAuthClientProvider(
        server_url=server_url,
        client_metadata=client_metadata,
        storage=storage,
        redirect_handler=consent.open,
        callback_handler=consent.callback,
        client_metadata_url=client_metadata_url,
    )
    # Put back, not removed: the session's server fixture sets its own.
    monkeypatch.setitem(app.dependency_overrides, get_user_id, lambda: USER_ID)
    # An address of its own: the first call carries no token, and v2 allows 5
    # such calls a minute per address, a budget the default address shares
    # with every other test in the shard.
    transport = httpx.ASGITransport(app=app, client=(_own_address(), 1234))
    async with mcp_mount.running(), httpx.AsyncClient(
        transport=transport, auth=provider
    ) as client:
        response = await client.post(
            f"{server_url}{trailing_slash}",
            json=INITIALIZE,
            headers={"Accept": "application/json, text/event-stream"},
        )

    assert response.status_code == 200, response.text
    assert "autogpt-platform" in response.text
    return consent


def _own_address() -> str:
    """A random address in 2001:db8::/32, the range kept for documentation, so
    no other test's calls count against the same per-address limits."""
    token = uuid.uuid4().hex
    return "2001:db8:" + ":".join(token[i : i + 4] for i in range(0, 24, 4))


class _ConsentPage:
    """What the frontend's consent page does when the user approves."""

    def __init__(self) -> None:
        self.authorization_url = ""
        self._redirect_url = ""

    async def open(self, authorization_url: str) -> None:
        self.authorization_url = authorization_url
        query = {
            k: v[0] for k, v in parse_qs(urlparse(authorization_url).query).items()
        }
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/oauth/authorize",
                json={
                    "client_id": query["client_id"],
                    "redirect_uri": query["redirect_uri"],
                    "scopes": query["scope"].split(),
                    "state": query["state"],
                    "response_type": query["response_type"],
                    "code_challenge": query["code_challenge"],
                    "code_challenge_method": query["code_challenge_method"],
                },
            )
        assert response.status_code == 200, response.text
        self._redirect_url = response.json()["redirect_url"]

    async def callback(self) -> tuple[str, str | None]:
        query = parse_qs(urlparse(self._redirect_url).query)
        return query["code"][0], query["state"][0]


class _Storage:
    def __init__(self, client_info: OAuthClientInformationFull | None) -> None:
        self.client_info = client_info
        self.tokens: OAuthToken | None = None

    async def get_tokens(self) -> OAuthToken | None:
        return self.tokens

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self.tokens = tokens

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        return self.client_info

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self.client_info = client_info
