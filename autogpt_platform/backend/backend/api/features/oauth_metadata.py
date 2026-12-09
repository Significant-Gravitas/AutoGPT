"""RFC 8414 discovery for the platform's OAuth provider.

An MCP client finds the provider through the MCP server's resource metadata,
which names `oauth_issuer()`; this document then tells it where to send the
user to consent and where to redeem the code.
"""

from typing import Optional

from mcp.shared.auth import OAuthMetadata
from prisma.enums import APIKeyPermission
from pydantic import AnyHttpUrl

from backend.api.features.oauth_client_metadata import metadata_documents_enabled
from backend.api.features.oauth_registration import registration_enabled
from backend.util.settings import Settings

# RFC 8414 §3.1: an issuer with no path has its document at the origin root.
# The single-container image's issuer ends in /_agpt; its nginx maps that here.
WELL_KNOWN_AUTHORIZATION_SERVER_PATH = "/.well-known/oauth-authorization-server"

# The consent page, which posts the user's approval to `/authorize` on this API.
AUTHORIZE_PAGE_PATH = "/auth/authorize"


class AuthorizationServerMetadata(OAuthMetadata):
    """RFC 8414 metadata, with the member the MCP SDK's model leaves out."""

    # RFC 9207: every authorization response carries `iss`.
    authorization_response_iss_parameter_supported: Optional[bool] = None


def oauth_issuer() -> AnyHttpUrl:
    """The provider's issuer: the backend's public URL, which has a path where
    a proxy serves the backend under a prefix (`/_agpt` in the single container)."""
    return AnyHttpUrl(Settings().config.platform_base_url or "https://platform.agpt.co")


def authorization_server_metadata(
    token_path: str, registration_path: str
) -> AuthorizationServerMetadata:
    """What the provider does, for a client that has only its issuer.

    The paths are where the routes are mounted, read from the app so the
    document follows a route if it moves. Registration and metadata documents
    are advertised only when the instance enables them.
    """
    config = Settings().config
    issuer = oauth_issuer()
    origin = str(issuer).rstrip("/")
    frontend = config.frontend_base_url or "http://localhost:3000"
    registration = registration_enabled()
    documents = metadata_documents_enabled()
    return AuthorizationServerMetadata(
        issuer=issuer,
        authorization_endpoint=AnyHttpUrl(f"{frontend}{AUTHORIZE_PAGE_PATH}"),
        token_endpoint=AnyHttpUrl(f"{origin}{token_path}"),
        registration_endpoint=(
            AnyHttpUrl(f"{origin}{registration_path}") if registration else None
        ),
        scopes_supported=[p.value for p in APIKeyPermission],
        response_types_supported=["code"],
        grant_types_supported=["authorization_code", "refresh_token"],
        token_endpoint_auth_methods_supported=[
            "client_secret_basic",
            "client_secret_post",
            # A client that registered or described itself is public. Claude
            # uses a metadata document only when `none` is listed.
            *(["none"] if registration or documents else []),
        ],
        # `/authorize` refuses a request without a code challenge.
        code_challenge_methods_supported=["S256", "plain"],
        client_id_metadata_document_supported=True if documents else None,
        authorization_response_iss_parameter_supported=True,
    )
