"""An MCP client signs in to the MCP server with OAuth, from the 401 alone.

Driven by the MCP SDK's own OAuth client against the real app and database:
it discovers the provider from the 401, registers itself if it has no client
ID, sends the user to consent, redeems the code at the token endpoint the way
RFC 6749 clients do, and then calls the MCP server with the token it got. The
same sign-in at the server's own host is in mcp_host_oauth_test.py.
"""

import secrets
import uuid
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock
from urllib.parse import urlparse

import pytest
import pytest_asyncio
from autogpt_libs.api_key.keysmith import APIKeySmith
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata
from prisma.enums import APIKeyPermission
from prisma.models import OAuthApplication as PrismaOAuthApplication

from backend.api.external.v2.mcp_oauth_test_helpers import (
    REDIRECT_URI,
    Storage,
    sign_in,
)
from backend.api.external.v2.mcp_scopes import mcp_scopes
from backend.api.external.v2.mcp_server import protected_resource_metadata
from backend.api.features import oauth_client_metadata, oauth_registration
from backend.api.features.oauth_client_metadata import ClientMetadataDocument
from backend.api.features.oauth_metadata import AUTHORIZE_PAGE_PATH
from backend.data.auth.oauth import ACCESS_TOKEN_TTL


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
            "ownerId": mcp_user,
        }
    )
    yield OAuthClientInformationFull(
        client_id=client_id, client_secret=client_secret, redirect_uris=[REDIRECT_URI]
    )
    await PrismaOAuthApplication.prisma().delete(where={"id": app_row.id})


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("auth_method", ["client_secret_basic", "client_secret_post"])
async def test_an_mcp_client_signs_in_with_a_pre_registered_app(
    mcp_user: str,
    oauth_app: OAuthClientInformationFull,
    auth_method: str,
    monkeypatch: pytest.MonkeyPatch,
):
    storage = Storage(
        oauth_app.model_copy(update={"token_endpoint_auth_method": auth_method})
    )
    consent = await sign_in(
        mcp_user,
        storage,
        OAuthClientMetadata(redirect_uris=[REDIRECT_URI]),
        monkeypatch,
    )

    assert urlparse(consent.authorization_url).path == AUTHORIZE_PAGE_PATH
    assert storage.tokens is not None
    assert set((storage.tokens.scope or "").split()) == set(mcp_scopes())
    assert 0 < (storage.tokens.expires_in or 0) <= ACCESS_TOKEN_TTL.total_seconds()


@pytest.mark.asyncio(loop_scope="session")
async def test_an_mcp_client_signs_in_at_the_url_without_its_trailing_slash(
    mcp_user: str,
    oauth_app: OAuthClientInformationFull,
    monkeypatch: pytest.MonkeyPatch,
):
    """Claude's connector sends the server URL without its trailing slash and
    follows no redirect. The URL the resource document names is that one."""
    storage = Storage(
        oauth_app.model_copy(
            update={"token_endpoint_auth_method": "client_secret_post"}
        )
    )

    await sign_in(
        mcp_user,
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
    storage = Storage(None)
    try:
        await sign_in(
            mcp_user,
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
    storage = Storage(None)
    try:
        await sign_in(
            mcp_user,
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
