"""Signing in to MCP servers with AutoGPT's Client ID Metadata Document.

An authorization server that advertises ``client_id_metadata_document_supported``
takes an https URL as the client ID and reads the client's name, logo and
redirect URIs from the JSON document at that URL
(draft-ietf-oauth-client-id-metadata-document). The frontend serves AutoGPT's
at ``CLIENT_METADATA_PATH`` on its own origin, naming the MCP sign-in callback
there as its one redirect URI, so such a server needs neither a registration
nor an app made for AutoGPT in advance. It may still keep a list of the clients
it accepts and turn away any other.
"""

import json
from typing import Any

from backend.api.features.mcp.oauth_registration import requires_registered_client
from backend.api.features.oauth_client_metadata import is_metadata_document_client_id
from backend.blocks.mcp.resource_metadata import url_origin
from backend.util.request import HTTPClientError

# Served by frontend/src/app/oauth/client-metadata.json/route.ts.
CLIENT_METADATA_PATH = "/oauth/client-metadata.json"

# What a token endpoint answers a client it won't serve (RFC 6749 §5.2).
_REFUSED_CLIENT_ERRORS = ("invalid_client", "unauthorized_client")


def accepts_metadata_document_client(metadata: dict[str, Any]) -> bool:
    """Whether an authorization server reads client metadata documents and
    serves a client that holds no secret, as AutoGPT's document describes."""
    return metadata.get(
        "client_id_metadata_document_supported"
    ) is True and not requires_registered_client(metadata)


def metadata_document_client_id(frontend_base_url: str) -> str | None:
    """The document's URL, which is AutoGPT's client ID, or ``None`` where the
    frontend's address can't make one: not https, or not the bare origin the
    frontend names itself by in the document."""
    scheme, host = url_origin(frontend_base_url)
    if frontend_base_url != f"{scheme}://{host}":
        return None
    client_id = f"{frontend_base_url}{CLIENT_METADATA_PATH}"
    return client_id if is_metadata_document_client_id(client_id) else None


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
    """What to tell someone a server turned away at the token endpoint."""
    return (
        f"{host} hasn't approved AutoGPT yet, so it refused the sign-in and "
        "nothing changed. You may need to provide an auth credential manually."
    )
