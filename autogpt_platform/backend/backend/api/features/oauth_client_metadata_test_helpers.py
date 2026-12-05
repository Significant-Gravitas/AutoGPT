"""Helpers for the tests of clients that identify themselves with a Client ID
Metadata Document: the client ID they use, a document for it, and the app
stored under it."""

from datetime import UTC, datetime
from typing import Any, Optional

from prisma.enums import APIKeyPermission

from backend.api.features.oauth_client_metadata import ClientMetadataDocument
from backend.data.auth.oauth import OAuthApplicationInfo

CLIENT_ID = "https://agents.example/oauth/client.json"
USER = "user-1"
CALLBACK = "https://agents.example/oauth/callback"
# Claude Code's client ID, on a host OAUTH_VERIFIED_CLIENT_HOSTS lists.
VERIFIED_CLIENT_ID = "https://claude.ai/oauth/claude-code-client-metadata"


def metadata_document(**members: Any) -> ClientMetadataDocument:
    """A document for CLIENT_ID that describes a public client, with `members`
    changed."""
    return ClientMetadataDocument(
        **{"client_id": CLIENT_ID, "redirect_uris": [CALLBACK], **members}
    )


def oauth_app(
    owner_id: Optional[str], client_id: str = CLIENT_ID
) -> OAuthApplicationInfo:
    """The app stored under `client_id`; with no owner, a client a document
    describes."""
    now = datetime.now(UTC)
    return OAuthApplicationInfo(
        id="app-1",
        name="Agents",
        client_id=client_id,
        redirect_uris=[CALLBACK],
        grant_types=["authorization_code", "refresh_token"],
        scopes=[APIKeyPermission.READ_LIBRARY],
        owner_id=owner_id,
        is_active=True,
        is_public=True,
        created_at=now,
        updated_at=now,
    )
