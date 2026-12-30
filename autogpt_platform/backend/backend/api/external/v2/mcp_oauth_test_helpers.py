"""What the MCP sign-in tests share: the MCP SDK's own OAuth client, signed
out, calling the real app until it gets a 200, and the consent page approving
for the user."""

import uuid
from typing import Optional
from urllib.parse import parse_qs, urlparse

import httpx
import httpx2
import pytest
from autogpt_libs.auth import get_user_id
from mcp.client.auth import AuthorizationCodeResult, OAuthClientProvider
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken

from backend.api.external.v2.mcp_server import mcp_mount, protected_resource_metadata
from backend.api.rest_api import app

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


async def sign_in(
    user_id: str,
    storage: "Storage",
    client_metadata: OAuthClientMetadata,
    monkeypatch: pytest.MonkeyPatch,
    client_metadata_url: Optional[str] = None,
    trailing_slash: str = "/",
    server_url: Optional[str] = None,
) -> "ConsentPage":
    """Call the MCP server as a signed-out client; it must sign in, as
    `user_id`, to get a 200. Like Claude, the client follows no redirect.
    `server_url` is the URL the client is given, by default the server's URL
    on the platform's host."""
    server_url = server_url or str(protected_resource_metadata().resource)
    consent = ConsentPage()
    provider = OAuthClientProvider(
        server_url=server_url,
        client_metadata=client_metadata,
        storage=storage,
        redirect_handler=consent.open,
        callback_handler=consent.callback,
        client_metadata_url=client_metadata_url,
    )
    # Put back, not removed: the session's server fixture sets its own.
    monkeypatch.setitem(app.dependency_overrides, get_user_id, lambda: user_id)
    # An address of its own: the first call carries no token, and v2 allows 5
    # such calls a minute per address, a budget the default address shares
    # with every other test in the shard.
    # httpx2, not httpx: the SDK's OAuth client is an `httpx2.Auth`.
    transport = httpx2.ASGITransport(app=app, client=(own_address(), 1234))
    async with mcp_mount.running(), httpx2.AsyncClient(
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


def own_address() -> str:
    """A random address in 2001:db8::/32, the range kept for documentation, so
    no other test's calls count against the same per-address limits."""
    token = uuid.uuid4().hex
    return "2001:db8:" + ":".join(token[i : i + 4] for i in range(0, 24, 4))


class ConsentPage:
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

    async def callback(self) -> AuthorizationCodeResult:
        query = parse_qs(urlparse(self._redirect_url).query)
        # A refused sign-in comes back on the redirect too, with its reason.
        assert "code" in query, query
        # RFC 9207: the SDK checks the redirect's `iss` against the issuer.
        return AuthorizationCodeResult(
            code=query["code"][0],
            state=query["state"][0],
            iss=query.get("iss", [None])[0],
        )


class Storage:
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
