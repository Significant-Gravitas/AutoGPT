"""Signing in to MCP servers with AutoGPT's Client ID Metadata Document.

An authorization server that advertises ``client_id_metadata_document_supported``
takes an https URL as the client ID and reads the client's name, logo and
redirect URIs from the JSON document at that URL
(draft-ietf-oauth-client-id-metadata-document), so it needs neither a
registration nor an app made for AutoGPT in advance. It may still keep a list of
the clients it accepts and turn away any other.

The document is written here, from the same ``frontend_base_url`` that sign-in
builds the client ID and the redirect URI from, so the three always agree. The
frontend serves it at ``CLIENT_METADATA_PATH`` on its own origin, where the
client ID points.
"""

import functools
import json
import logging
from typing import Any
from urllib.parse import urlsplit

import fastapi
from pydantic import BaseModel

from backend.api.features.mcp.oauth_registration import requires_registered_client
from backend.api.features.oauth_client_metadata import is_metadata_document_client_id
from backend.util.request import HTTPClientError
from backend.util.settings import Settings

# Served by frontend/src/app/oauth/client-metadata.json/route.ts.
CLIENT_METADATA_PATH = "/oauth/client-metadata.json"
# The frontend page an MCP server's sign-in comes back to.
MCP_CALLBACK_PATH = "/auth/integrations/mcp_callback"

_DEFAULT_PORTS = {"http": 80, "https": 443}
# What a token endpoint answers a client it won't serve (RFC 6749 §5.2).
_REFUSED_CLIENT_ERRORS = ("invalid_client", "unauthorized_client")

logger = logging.getLogger(__name__)
settings = Settings()
# Public: authorization servers fetch the document with no session.
router = fastapi.APIRouter()


class ClientMetadataDocument(BaseModel):
    """AutoGPT's client metadata document: a public client that holds no
    secret, as a published document can't, and redeems codes with PKCE."""

    client_id: str
    client_name: str = "AutoGPT"
    client_uri: str = "https://agpt.co"
    logo_uri: str
    redirect_uris: list[str]
    grant_types: list[str] = ["authorization_code", "refresh_token"]
    response_types: list[str] = ["code"]
    token_endpoint_auth_method: str = "none"
    token_endpoint_auth_methods_supported: list[str] = ["none"]
    application_type: str = "web"


@router.get("/oauth/client-metadata", include_in_schema=False)
async def get_client_metadata_document() -> ClientMetadataDocument:
    """The document the frontend serves. It takes nothing from the request (the
    draft's section 4.5), and is 404 where this deployment's frontend address
    can't be a client ID, such as a plain-http one."""
    document = client_metadata_document(settings.config.frontend_base_url)
    if document is None:
        raise fastapi.HTTPException(
            status_code=404,
            detail="This deployment's frontend address isn't a public https "
            "origin, so it has no client metadata document.",
        )
    return document


def client_metadata_document(frontend_base_url: str) -> ClientMetadataDocument | None:
    """The document for the frontend at *frontend_base_url*, or ``None`` where
    that address can't make a client ID."""
    client_id = metadata_document_client_id(frontend_base_url)
    if client_id is None:
        return None
    origin = client_id.removesuffix(CLIENT_METADATA_PATH)
    return ClientMetadataDocument(
        client_id=client_id,
        logo_uri=f"{origin}/apple-touch-icon.png",
        redirect_uris=[mcp_redirect_uri(frontend_base_url)],
    )


def mcp_redirect_uri(frontend_base_url: str) -> str:
    """Where an MCP server's sign-in sends the person back to, whichever
    client it uses: on the same origin as the client ID. The document lists it
    as its only redirect URI."""
    origin = frontend_origin(frontend_base_url) or frontend_base_url.rstrip("/")
    return f"{origin}{MCP_CALLBACK_PATH}"


def accepts_metadata_document_client(metadata: dict[str, Any]) -> bool:
    """Whether an authorization server reads client metadata documents and
    serves a client that holds no secret, as AutoGPT's document describes."""
    return metadata.get(
        "client_id_metadata_document_supported"
    ) is True and not requires_registered_client(metadata)


def metadata_document_client_id(frontend_base_url: str) -> str | None:
    """The document's URL, which is AutoGPT's client ID, or ``None`` where the
    frontend's address can't make one: not https, or not an origin. A client ID
    is compared as a string (the draft's section 3), so it is built from the
    origin as a URL parser writes it back. An https address that makes none is
    logged once, since that deployment can't sign in with the document."""
    origin = frontend_origin(frontend_base_url)
    client_id = f"{origin}{CLIENT_METADATA_PATH}" if origin else None
    if client_id and is_metadata_document_client_id(client_id):
        return client_id
    if urlsplit(frontend_base_url).scheme.lower() == "https":
        _warn_no_document(frontend_base_url)
    return None


def frontend_origin(frontend_base_url: str) -> str | None:
    """The frontend's origin as a URL parser writes it back, or ``None`` where
    its address is more than an origin or spelled another way. A trailing slash
    and the scheme's default port are dropped, as a browser drops them; an
    uppercase host, a port written ``:08443``, a path or credentials give
    ``None``."""
    address = frontend_base_url.rstrip("/")
    origin = _canonical_origin(address)
    if origin is None:
        return None
    default_port = _DEFAULT_PORTS.get(urlsplit(origin).scheme)
    return origin if address in (origin, f"{origin}:{default_port}") else None


@functools.cache
def _warn_no_document(frontend_base_url: str) -> None:
    logger.warning(
        "MCP sign-in won't use AutoGPT's client metadata document: "
        "FRONTEND_BASE_URL %r isn't an https origin as a URL parser writes it "
        "back, such as https://autogpt.example.com",
        frontend_base_url,
    )


def _canonical_origin(url: str) -> str | None:
    """*url*'s origin as a URL parser writes it back: the scheme and host in
    lowercase, the port as a plain number and left out when it is the
    scheme's default, and nothing after it."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    if not parts.hostname:
        return None
    scheme = parts.scheme.lower()
    if port is None or port == _DEFAULT_PORTS.get(scheme):
        return f"{scheme}://{parts.hostname}"
    return f"{scheme}://{parts.hostname}:{port}"


def refuses_client(error: Exception) -> bool:
    """Whether a token endpoint's error turns the client itself away, as a
    server does a client ID it hasn't approved."""
    if not isinstance(error, HTTPClientError) or not error.body:
        return False
    try:
        answer = json.loads(error.body)
    except ValueError:
        return False
    return isinstance(answer, dict) and answer.get("error") in _REFUSED_CLIENT_ERRORS


def not_approved_message(host: str) -> str:
    """Why a server turned the document away at the token endpoint."""
    return (
        f"{host} hasn't approved AutoGPT yet, so it refused the sign-in and "
        "nothing changed."
    )
