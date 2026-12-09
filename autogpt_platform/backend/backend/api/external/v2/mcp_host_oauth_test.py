"""An MCP client signs in to the MCP server at its own host, as Claude adds
`https://mcp.agpt.co/mcp`: the URL without its trailing slash, a metadata
document for a client ID, and the platform's OAuth server on the platform's
host. Driven by the MCP SDK's own OAuth client against the real app and
database, like mcp_oauth_test.py.
"""

import uuid
from unittest.mock import AsyncMock

import pytest
from mcp.shared.auth import OAuthClientMetadata
from prisma.models import OAuthApplication as PrismaOAuthApplication

from backend.api.external.v2 import mcp_host
from backend.api.external.v2.mcp_oauth_test_helpers import (
    REDIRECT_URI,
    Storage,
    sign_in,
)
from backend.api.external.v2.mcp_scopes import mcp_scopes
from backend.api.features import oauth_client_metadata
from backend.api.features.oauth_client_metadata import ClientMetadataDocument

MCP_BASE_URL = "https://mcp.example.com"


@pytest.mark.asyncio(loop_scope="session")
async def test_an_mcp_client_signs_in_at_the_servers_own_host(
    mcp_user: str,
    monkeypatch: pytest.MonkeyPatch,
    fresh_metadata_document_limits: None,
):
    monkeypatch.setattr(mcp_host.settings.config, "mcp_base_url", MCP_BASE_URL)
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_client_id_metadata_documents",
        True,
    )
    client_id = f"https://agents.example/{uuid.uuid4().hex}/client.json"
    document = ClientMetadataDocument(
        client_id=client_id,
        client_name="MCP test client",
        redirect_uris=["http://localhost/callback"],
    )
    monkeypatch.setattr(
        oauth_client_metadata, "_fetch", AsyncMock(return_value=(document, 300))
    )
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
            trailing_slash="",
            server_url=f"{MCP_BASE_URL}/mcp",
        )
    finally:
        await PrismaOAuthApplication.prisma().delete_many(where={"clientId": client_id})

    assert storage.client_info is not None
    assert storage.client_info.client_id == client_id
    assert storage.tokens is not None
    assert set((storage.tokens.scope or "").split()) == set(mcp_scopes())
