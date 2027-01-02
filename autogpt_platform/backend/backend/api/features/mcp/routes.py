"""
MCP (Model Context Protocol) API routes.

Provides endpoints for MCP tool discovery and OAuth authentication so the
frontend can list available tools on an MCP server before placing a block.
"""

import asyncio
import logging
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

import fastapi
from fastapi import Security
from pydantic import BaseModel, Field, SecretStr, field_validator

from backend.api.credential_scope import credential_user_id, oauth_credential_scope
from backend.api.features.integrations.router import (
    ConnectedResponse,
    to_connected_response,
)
from backend.api.features.mcp.client_metadata_document import (
    accepts_metadata_document_client,
    mcp_redirect_uri,
    metadata_document_client_id,
    not_approved_message,
    refuses_client,
)
from backend.api.features.mcp.oauth_registration import (
    MCPClientRegistration,
    check_preregistered_endpoints,
    preregistered_app_revokes_tokens,
    preregistered_client,
    preregistered_revocation_endpoint,
    requested_scopes,
    requires_registered_client,
    select_client_auth_method,
)
from backend.blocks.mcp.client import (
    MCPClient,
    MCPClientError,
    normalize_mcp_authorization,
)
from backend.blocks.mcp.helpers import (
    auto_lookup_mcp_credential,
    is_manual_mcp_credential,
    mcp_authorization_header,
    normalize_mcp_url,
    release_mcp_credential_leases,
    server_host,
)
from backend.blocks.mcp.oauth import MCPOAuthHandler, MCPTokenEndpointAuthMethod
from backend.blocks.mcp.resource_metadata import (
    first_authorization_server,
    is_as_secure_as,
    is_http_url,
    keeps_https,
    url_origin,
)
from backend.data.entitlement import enforce_payment_paywall
from backend.data.model import OAuth2Credentials
from backend.integrations.credential_lease import (
    CredentialLease,
    run_with_credential_lease_guard,
)
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.mcp_catalog import get_mcp_catalog_entry_for_url
from backend.integrations.oauth.base import (
    SIGN_IN_NO_LONGER_VALID,
    SIGN_IN_NOT_FINISHED,
)
from backend.integrations.providers import ProviderName
from backend.util.product_analytics import track_integration_connected
from backend.util.request import (
    AUTH_STATUS_CODES,
    CREDENTIAL_REJECTED_STATUS_CODES,
    HTTPClientError,
    HTTPServerError,
    Requests,
    validate_url_host,
)
from backend.util.settings import Settings

logger = logging.getLogger(__name__)

settings = Settings()
# Every route here reaches a server the user names.
router = fastapi.APIRouter(
    tags=["mcp"], dependencies=[fastapi.Depends(enforce_payment_paywall)]
)
creds_manager = IntegrationCredentialsManager()

# Verifying a token is best-effort; it must never outlast a user's patience.
_PROBE_TIMEOUT_SECONDS = 10
_PROBE_CLOSE_TIMEOUT_SECONDS = 5
# Bound on finding out how to sign in to a server, every lookup included.
_DISCOVERY_TIMEOUT_SECONDS = 20
# Bound within it on the authorization server a link leads to, so that a slow
# one leaves time for the details at the server's well-known URLs.
_LINKED_DETAILS_TIMEOUT_SECONDS = 5

# `/oauth/login` answers 400 for eight different reasons, and only one of them
# means "there is no OAuth here, use an API token". The connect panel has to
# tell that one apart to decide whether to offer the manual-token form, and
# matching on the prose broke the moment either message was reworded — so the
# two no-OAuth branches carry this code and the rest stay plain strings.
NO_OAUTH_CODE = "no_oauth"


# ====================== Tool Discovery ====================== #


# Bounds the per-character scan in `normalize_mcp_authorization`.
_MAX_CREDENTIAL_LENGTH = 8192


class DiscoverToolsRequest(BaseModel):
    """Request to discover tools on an MCP server."""

    server_url: str = Field(description="URL of the MCP server")
    use_saved_credentials: bool = Field(
        default=True,
        description="Use a saved credential when no auth token is supplied. "
        "Set false to discover public tools without signing in.",
    )
    auth_token: SecretStr | None = Field(
        default=None,
        min_length=1,
        max_length=_MAX_CREDENTIAL_LENGTH,
        description=(
            "Optional bare Bearer token, Basic/Bearer value, or complete "
            "Authorization header. Omit the field (or send null) for an "
            "unauthenticated server; an empty string is rejected."
        ),
    )


class MCPToolResponse(BaseModel):
    """A single MCP tool returned by discovery."""

    name: str
    description: str
    input_schema: dict[str, Any]


class DiscoverToolsResponse(BaseModel):
    """Response containing the list of tools available on an MCP server."""

    tools: list[MCPToolResponse]
    server_name: str | None = None
    protocol_version: str | None = None


@router.post(
    "/discover-tools",
    summary="Discover available tools on an MCP server",
    response_model=DiscoverToolsResponse,
)
async def discover_tools(
    request: DiscoverToolsRequest,
    user_id: Annotated[str, Security(credential_user_id)],
) -> DiscoverToolsResponse:
    """
    Connect to an MCP server and return its available tools.

    If the user has a stored MCP credential for this server URL, it will be
    used automatically unless use_saved_credentials is false.
    """
    # Validate URL to prevent SSRF — blocks loopback and private IP ranges.
    try:
        await validate_url_host(request.server_url)
    except ValueError as e:
        raise fastapi.HTTPException(status_code=400, detail=f"Invalid server URL: {e}")

    mcp_leases: list[CredentialLease] = []
    authorization: str | None = None
    explicit_token = (
        request.auth_token.get_secret_value() if request.auth_token else None
    )
    if explicit_token:
        try:
            authorization = normalize_mcp_authorization(explicit_token)
        except ValueError as e:
            raise fastapi.HTTPException(status_code=422, detail=str(e)) from e
    elif request.use_saved_credentials:
        # Auto-use stored MCP credential when no explicit token is provided.
        stored_credential = await auto_lookup_mcp_credential(
            user_id, normalize_mcp_url(request.server_url), mcp_leases
        )
        if stored_credential:
            authorization = mcp_authorization_header(stored_credential)

    client = MCPClient(request.server_url, authorization=authorization)
    hostname = server_host(request.server_url)

    async def initialize_and_list_tools():
        init_result = await client.initialize()
        return init_result, await client.list_tools()

    try:
        init_result, tools = await run_with_credential_lease_guard(
            initialize_and_list_tools(),
            mcp_leases,
        )
    except HTTPClientError as e:
        if e.status_code in AUTH_STATUS_CODES:
            raise fastapi.HTTPException(
                status_code=401,
                detail="This MCP server requires authentication. "
                "Please provide a valid auth credential.",
            )
        if e.status_code == 429:
            raise fastapi.HTTPException(
                status_code=429,
                detail=f"{hostname} is rate-limiting requests (HTTP 429). "
                "Please try again shortly.",
            )
        # The error text carries the site's whole error page; keep only the status.
        raise fastapi.HTTPException(
            status_code=400,
            detail=f"No MCP server answered at {hostname} (HTTP {e.status_code}). "
            "Please check the URL.",
        )
    except HTTPServerError as e:
        raise fastapi.HTTPException(
            status_code=502,
            detail=f"{hostname} failed to answer (HTTP {e.status_code}). "
            "Please try again later.",
        )
    except MCPClientError as e:
        raise fastapi.HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        raise fastapi.HTTPException(
            status_code=502,
            detail=f"Failed to connect to MCP server: {e}",
        )
    finally:
        await client.close()
        await release_mcp_credential_leases(mcp_leases)

    return DiscoverToolsResponse(
        tools=[
            MCPToolResponse(
                name=t.name,
                description=t.description,
                input_schema=t.input_schema,
            )
            for t in tools
        ],
        server_name=(
            init_result.get("serverInfo", {}).get("name") or hostname or "MCP"
        ),
        protocol_version=init_result.get("protocolVersion"),
    )


# ======================== OAuth Flow ======================== #


class MCPOAuthLoginRequest(BaseModel):
    """Request to start an OAuth flow for an MCP server."""

    server_url: str = Field(description="URL of the MCP server that requires OAuth")
    scopes: list[str] | None = Field(
        default=None,
        description="OAuth scopes to request. Omit or use null to use catalogue or discovered defaults; "
        "an empty list requests no scopes.",
    )
    client: Literal["native"] | None = Field(
        default=None,
        description="Set to native when the mobile app starts the sign-in",
    )

    @field_validator("scopes")
    @classmethod
    def validate_scopes(cls, scopes: list[str] | None) -> list[str] | None:
        if scopes is not None:
            for scope in scopes:
                if not scope or any(
                    char.isspace() or ord(char) < 32 or ord(char) == 127
                    for char in scope
                ):
                    raise ValueError(
                        "OAuth scopes must be nonempty tokens without whitespace "
                        "or control characters"
                    )
        return scopes


class MCPOAuthLoginResponse(BaseModel):
    """Response with the OAuth login URL for the user to authenticate."""

    login_url: str
    state_token: str
    uses_client_metadata_document: bool = Field(
        default=False,
        description="Whether the sign-in names AutoGPT by its client metadata "
        "document, which a server may turn away until it has approved AutoGPT",
    )


@router.post(
    "/oauth/login",
    summary="Initiate OAuth login for an MCP server",
)
async def mcp_oauth_login(
    request: MCPOAuthLoginRequest,
    user_id: Annotated[str, Security(credential_user_id)],
) -> MCPOAuthLoginResponse:
    """
    Discover OAuth metadata from the MCP server and return a login URL.

    1. Discovers the protected-resource metadata (RFC 9728)
    2. Fetches the authorization server metadata (RFC 8414)
    3. Chooses the OAuth client: an app registered in advance, Dynamic Client
       Registration (RFC 7591), or AutoGPT's Client ID Metadata Document
    4. Returns the authorization URL for the frontend to open in a popup
    """
    # Validate URL to prevent SSRF — blocks loopback and private IP ranges.
    try:
        await validate_url_host(request.server_url)
    except ValueError as e:
        raise fastapi.HTTPException(status_code=400, detail=f"Invalid server URL: {e}")

    # Normalize the URL so that credentials stored here are matched consistently
    # by auto_lookup_mcp_credential (which also uses normalized URLs).
    server_url = normalize_mcp_url(request.server_url)
    frontend_base_url = settings.config.frontend_base_url
    catalog_entry = get_mcp_catalog_entry_for_url(server_url)
    if catalog_entry and "oauth" not in catalog_entry.mcp_server.auth_methods:
        raise fastapi.HTTPException(
            status_code=400,
            detail={
                "code": NO_OAUTH_CODE,
                "message": f"{catalog_entry.display_name} uses "
                f"{' / '.join(catalog_entry.mcp_server.auth_methods)} "
                f"authentication. {catalog_entry.mcp_server.setup_instructions}",
            },
        )

    # Steps 1 and 2: Discover the protected-resource metadata (RFC 9728) and the
    # authorization server's (RFC 8414)
    try:
        async with asyncio.timeout(_DISCOVERY_TIMEOUT_SECONDS):
            details = await _discover_sign_in(server_url)
    except TimeoutError:
        raise fastapi.HTTPException(
            status_code=400,
            detail={
                "code": NO_OAUTH_CODE,
                "message": f"{server_host(server_url)} took too long to say how "
                "to sign in. Please try again shortly. "
                "You may need to provide an auth credential manually.",
            },
        )
    except ValueError as e:
        raise fastapi.HTTPException(
            status_code=400,
            detail=f"Invalid authorization server URL in metadata: {e}",
        )
    if not details:
        raise fastapi.HTTPException(
            status_code=400,
            detail={
                "code": NO_OAUTH_CODE,
                "message": "This MCP server does not advertise OAuth support. "
                "You may need to provide an auth credential manually.",
            },
        )

    metadata, issuer, resource_url = (
        details.metadata,
        details.issuer,
        details.resource_url,
    )
    authorize_url = metadata["authorization_endpoint"]
    token_url = metadata["token_endpoint"]
    revoke_url = metadata.get("revocation_endpoint")
    # The revocation call carries the token, and this URL comes from the
    # server's own metadata. Over plain HTTP that hands the token to anyone
    # on the path, so drop it rather than use it; revocation is best-effort.
    if isinstance(revoke_url, str) and not revoke_url.lower().startswith("https://"):
        logger.warning(
            "Ignoring non-HTTPS revocation endpoint advertised by %s",
            server_host(request.server_url),
        )
        revoke_url = None
    scopes = (
        request.scopes
        if request.scopes is not None
        else requested_scopes(
            catalog_entry.mcp_server if catalog_entry else None,
            details.resource,
            metadata,
        )
    )
    iss_required = bool(issuer) and (
        metadata.get("authorization_response_iss_parameter_supported") is True
    )

    # Step 3: The OAuth client to sign in with
    if not frontend_base_url:
        raise fastapi.HTTPException(
            status_code=500,
            detail="Frontend base URL is not configured.",
        )
    redirect_uri = mcp_redirect_uri(frontend_base_url)
    client = await _sign_in_client(
        details=details,
        server_url=server_url,
        redirect_uri=redirect_uri,
        scopes=scopes,
        frontend_base_url=frontend_base_url,
        revoke_url=revoke_url,
    )

    # Step 4: Store state token with OAuth metadata for the callback
    state_token, code_challenge = await creds_manager.store.store_state_token(
        user_id,
        ProviderName.MCP.value,
        scopes,
        state_metadata={
            "authorize_url": authorize_url,
            "token_url": token_url,
            "revoke_url": client.revoke_url,
            "resource_url": resource_url,
            "server_url": server_url,
            "client_id": client.client_id,
            "client_secret": client.client_secret,
            "token_endpoint_auth_method": client.token_endpoint_auth_method,
            "uses_client_metadata_document": client.metadata_document,
            "issuer": issuer,
            "iss_required": iss_required,
        },
        native=request.client == "native",
    )

    # Step 5: Build and return the login URL
    handler = MCPOAuthHandler(
        client_id=client.client_id,
        client_secret=client.client_secret,
        redirect_uri=redirect_uri,
        authorize_url=authorize_url,
        token_url=token_url,
        resource_url=resource_url,
        token_endpoint_auth_method=client.token_endpoint_auth_method,
    )
    login_url = handler.get_login_url(
        scopes, state_token, code_challenge=code_challenge
    )

    return MCPOAuthLoginResponse(
        login_url=login_url,
        state_token=state_token,
        uses_client_metadata_document=client.metadata_document,
    )


class MCPOAuthCallbackRequest(BaseModel):
    """Request to exchange an OAuth code for tokens."""

    code: str = Field(description="Authorization code from OAuth callback")
    state_token: str = Field(description="State token for CSRF verification")
    iss: str | None = Field(
        default=None,
        description="Issuer identifier from the authorization response (RFC 9207). "
        "Must match the authorization server discovered at login; required when "
        "that server advertises `authorization_response_iss_parameter_supported`.",
    )


@router.post(
    "/oauth/callback",
    summary="Exchange OAuth code for MCP tokens",
)
async def mcp_oauth_callback(
    request: MCPOAuthCallbackRequest,
    user_id: Annotated[str, Security(credential_user_id)],
) -> ConnectedResponse:
    """
    Exchange the authorization code for tokens and store the credential.

    The frontend calls this after receiving the OAuth code from the popup.
    On success, subsequent ``/discover-tools`` calls for the same server URL
    will automatically use the stored credential.
    """
    valid_state = await creds_manager.store.verify_state_token(
        user_id, request.state_token, ProviderName.MCP.value
    )
    if not valid_state:
        raise fastapi.HTTPException(
            status_code=400,
            detail=SIGN_IN_NO_LONGER_VALID,
        )

    async with oauth_credential_scope(user_id, valid_state):
        manager = creds_manager
        meta = valid_state.state_metadata
        expected_issuer = meta.get("issuer") or ""
        # RFC 9207 / MCP 2026-07-28: ``iss`` must match the issuer discovered at
        # login, otherwise the code may come from a mix-up attack.  A server that
        # advertises ``iss`` support must send it; older servers may omit it.
        if request.iss is None:
            if meta.get("iss_required"):
                raise fastapi.HTTPException(
                    status_code=400,
                    detail="Authorization response is missing the issuer identifier "
                    "the authorization server advertised it would send.",
                )
        elif expected_issuer and request.iss != expected_issuer:
            raise fastapi.HTTPException(
                status_code=400,
                detail="Authorization response issuer does not match the "
                "authorization server this login was started with.",
            )

        frontend_base_url = settings.config.frontend_base_url
        if not frontend_base_url:
            raise fastapi.HTTPException(
                status_code=500,
                detail="Frontend base URL is not configured.",
            )
        redirect_uri = mcp_redirect_uri(frontend_base_url)

        handler = MCPOAuthHandler(
            client_id=meta["client_id"],
            client_secret=meta.get("client_secret", ""),
            redirect_uri=redirect_uri,
            authorize_url=meta["authorize_url"],
            token_url=meta["token_url"],
            revoke_url=meta.get("revoke_url"),
            resource_url=meta.get("resource_url"),
            token_endpoint_auth_method=meta.get("token_endpoint_auth_method"),
        )

        try:
            credentials = await handler.exchange_code_for_tokens(
                request.code, valid_state.scopes, valid_state.code_verifier
            )
        except Exception as e:
            # Not the error's own text, which quotes the server's answer.
            failure = type(e).__name__
            if isinstance(e, (HTTPClientError, HTTPServerError)):
                failure = f"{failure} {e.status_code}"
            logger.warning(
                "MCP token exchange failed for "
                f"{server_host(meta['server_url'])}: {failure}"
            )
            # A server that keeps a list of the clients it accepts may turn
            # AutoGPT's document away only once someone has signed in. It has
            # no OAuth for us then, as a login that finds none hasn't.
            if meta.get("uses_client_metadata_document") and refuses_client(e):
                raise _refusal(
                    not_approved_message(server_host(meta["server_url"]))
                ) from e
            raise fastapi.HTTPException(
                status_code=400, detail=SIGN_IN_NOT_FINISHED
            ) from e

        # Enrich credential metadata for future lookup and token refresh
        if credentials.metadata is None:
            credentials.metadata = {}
        # Two catalog entries sign in at a different URL from the one their
        # tools are called on (Context7 and Parallel). Binding the credential to
        # the sign-in URL made lookup miss: the user completed OAuth, the dialog
        # said connected, and every later call fell back to public limits with
        # nothing reporting a problem. Record the URL the tools actually use.
        catalog_entry = get_mcp_catalog_entry_for_url(meta["server_url"])
        tools_url = (
            catalog_entry.mcp_server.server_url
            if catalog_entry and catalog_entry.mcp_server.server_url
            else meta["server_url"]
        )
        credentials.metadata["mcp_server_url"] = tools_url
        credentials.metadata["mcp_client_id"] = meta["client_id"]
        credentials.metadata["mcp_client_secret"] = (
            ""
            if meta.get("token_endpoint_auth_method") == "none"
            else meta.get("client_secret", "")
        )
        credentials.metadata["mcp_token_endpoint_auth_method"] = meta.get(
            "token_endpoint_auth_method"
        ) or ("client_secret_post" if meta.get("client_secret") else "none")
        credentials.metadata["mcp_token_url"] = meta["token_url"]
        credentials.metadata["mcp_revoke_url"] = meta.get("revoke_url")
        credentials.metadata["mcp_resource_url"] = meta.get("resource_url", "")
        credentials.metadata["mcp_issuer"] = expected_issuer

        hostname = server_host(meta["server_url"])
        credentials.title = f"MCP: {hostname}"

        # Remove old MCP credentials for the same server to prevent stale token buildup.
        made_new = False
        try:
            old_creds = await manager.store.get_creds_by_provider(
                user_id, ProviderName.MCP.value
            )
            replaces = False
            for old in old_creds:
                # Both URLs count. The new credential is filed under the tools
                # URL, but ones stored before that change are under the sign-in
                # URL, and for the two entries where those differ matching only
                # one of them leaves a dead token behind on every reconnection.
                if isinstance(old, OAuth2Credentials) and (old.metadata or {}).get(
                    "mcp_server_url"
                ) in {tools_url, meta["server_url"]}:
                    replaces = True
                    await manager.store.delete_creds_by_id(user_id, old.id)
                    logger.info(
                        "Removed old MCP credential %s for %s",
                        old.id,
                        server_host(meta["server_url"]),
                    )
            made_new = not replaces
        except Exception:
            logger.debug("Could not clean up old MCP credentials", exc_info=True)

        await manager.create(user_id, credentials)

        track_integration_connected(
            user_id=user_id,
            provider=ProviderName.MCP.value,
            credential_type=credentials.type,
            method="oauth",
            mcp_server_url=meta["server_url"],
        )

        return to_connected_response(credentials, made_new=made_new)


# ======================== Manual Authentication ======================== #


class MCPStoreTokenRequest(BaseModel):
    """Request to store a manual Basic/Bearer credential or Authorization header."""

    server_url: str = Field(
        description="MCP server URL the credential authenticates against"
    )
    token: SecretStr = Field(
        min_length=1,
        max_length=_MAX_CREDENTIAL_LENGTH,
        description=(
            "Bare Bearer token, Basic/Bearer value, or complete Authorization header"
        ),
    )


@router.post(
    "/token",
    # The summary names the generated client method, so it stays as is.
    summary="Store a bearer token for an MCP server",
    description=(
        "Store a manually entered MCP credential. Accepts a bare token "
        "(sent as Bearer, unchanged from before), an explicit `Basic <value>` "
        "or `Bearer <value>`, or a complete `Authorization:` header."
    ),
)
async def mcp_store_token(
    request: MCPStoreTokenRequest,
    user_id: Annotated[str, Security(credential_user_id)],
) -> ConnectedResponse:
    """
    Store a Basic/Bearer credential or complete Authorization header for an MCP server.

    Used by the Copilot MCPSetupCard when the server doesn't support the MCP
    OAuth discovery flow (returns 400 from /oauth/login).  Subsequent
    ``run_capability`` MCP calls will automatically pick up the credential via
    ``auto_lookup_mcp_credential``.
    """
    try:
        authorization = normalize_mcp_authorization(request.token.get_secret_value())
    except ValueError as e:
        raise fastapi.HTTPException(status_code=422, detail=str(e)) from e

    # Validate URL to prevent SSRF — blocks loopback and private IP ranges.
    try:
        await validate_url_host(request.server_url)
    except ValueError as e:
        raise fastapi.HTTPException(status_code=400, detail=f"Invalid server URL: {e}")

    # Normalize URL so trailing-slash and scheme-less variants match existing
    # credentials — and so the value stored below is the one every lookup path
    # re-derives from the same user input.
    server_url = normalize_mcp_url(request.server_url)

    hostname = server_host(server_url)

    # ``validate_url_host`` permits http:// for MCP servers generally, but a
    # credential travels in a header and must not go out in cleartext.
    if not server_url.lower().startswith("https://"):
        raise fastapi.HTTPException(
            status_code=400,
            detail=f"{hostname} must be reached over https:// — a credential "
            "cannot be sent over an unencrypted connection.",
        )

    # A 2xx from this endpoint is what turns the setup card's pill green, so
    # it has to mean "this credential authenticates against the server" rather
    # than "a row was written". One ``initialize`` round-trip is the cheapest
    # proof. Only an unambiguous rejection blocks the save: any other outcome
    # says nothing about the credential, and refusing to store would strand
    # the user.
    #
    # Redirects are not followed: a cross-host hop either carries the
    # credential somewhere the user never named, or drops it and earns a 401
    # we would wrongly report as "you mistyped this".
    probe_client = MCPClient(
        server_url, authorization=authorization, follow_redirects=False
    )
    try:
        # MCPClient sets no timeout and no retry ceiling of its own.
        await asyncio.wait_for(
            probe_client.initialize(), timeout=_PROBE_TIMEOUT_SECONDS
        )
    except (HTTPClientError, HTTPServerError) as e:
        if e.status_code in CREDENTIAL_REJECTED_STATUS_CODES:
            raise fastapi.HTTPException(
                status_code=400,
                detail=f"{hostname} rejected this credential. "
                "Please check that you copied it correctly and try again.",
            )
        logger.info(
            "Could not verify MCP credential against %s (HTTP %s) — storing anyway",
            hostname,
            e.status_code,
        )
    except Exception as e:
        # No ``exc_info``: the error text embeds a server-controlled body.
        logger.info(
            "Could not verify MCP credential against %s (%s) — storing anyway",
            hostname,
            type(e).__name__,
        )
    finally:
        # Without the DELETE the probe leaks a session row server-side.
        try:
            await asyncio.wait_for(
                probe_client.close(), timeout=_PROBE_CLOSE_TIMEOUT_SECONDS
            )
        except Exception:
            logger.debug("MCP probe close failed for %s", hostname)

    # Rotate the existing manual credential in place so saved graphs keep their
    # credential ID.  OAuth rows are left alone: rewriting one would drop its
    # refresh token, and deleting one here would not revoke it.
    manual_credentials: list[OAuth2Credentials] = []
    try:
        old_creds = await creds_manager.store.get_creds_by_provider(
            user_id, ProviderName.MCP.value
        )
        for old in old_creds:
            if (
                not isinstance(old, OAuth2Credentials)
                or old.is_managed
                or normalize_mcp_url((old.metadata or {}).get("mcp_server_url", ""))
                != server_url
            ):
                continue
            if is_manual_mcp_credential(old):
                manual_credentials.append(old)
    except Exception as e:
        logger.exception("Could not query existing MCP credentials")
        raise fastapi.HTTPException(
            status_code=503,
            detail="Could not safely update the MCP credential. Please try again.",
        ) from e

    auth_scheme = authorization.split(" ", 1)[0].lower()
    metadata = {"mcp_server_url": server_url, "mcp_auth_scheme": auth_scheme}
    manual_credentials.sort(key=lambda cred: cred.id)
    survivor = manual_credentials[-1] if manual_credentials else None
    superseded_ids = [old.id for old in manual_credentials[:-1]]
    if survivor is not None:
        credentials = survivor.model_copy(
            update={
                "title": f"MCP: {hostname}",
                "username": None,
                "access_token": SecretStr(authorization),
                "access_token_expires_at": None,
                "scopes": [],
                "metadata": metadata,
            }
        )
        await creds_manager.update(user_id, credentials)
    else:
        credentials = OAuth2Credentials(
            provider=ProviderName.MCP.value,
            title=f"MCP: {hostname}",
            access_token=SecretStr(authorization),
            scopes=[],
            metadata=metadata,
        )
        await creds_manager.create(user_id, credentials)
    track_integration_connected(
        user_id=user_id,
        provider=ProviderName.MCP.value,
        credential_type=credentials.type,
        method="manual",
        mcp_server_url=server_url,
    )

    # Deleted only after the new credential is stored, and through
    # `creds_manager.delete` so the lock and credentials-changed hook run.
    for old_id in superseded_ids:
        try:
            await creds_manager.delete(user_id, old_id)
        except Exception:
            logger.debug("Could not clean up superseded MCP credential", exc_info=True)

    return to_connected_response(credentials, made_new=survivor is None)


# ======================== Helpers ======================== #


class _SignInDetails(BaseModel):
    """What a server publishes about its sign-in, once sign-in accepts it."""

    # The protected-resource metadata, if any, and the resource to ask for.
    resource: dict[str, Any] | None
    resource_url: str | None
    # The authorization server's metadata, and its issuer if it declares one.
    metadata: dict[str, Any]
    issuer: str
    # Whether only the server's own link led here.
    linked: bool = False


async def _discover_sign_in(server_url: str) -> _SignInDetails | None:
    """The server's sign-in details, or ``None`` when it publishes none.

    Following the server's link never costs a sign-in that works without it:
    when the linked details are refused or slow, or offer no way to register a
    client, the ones at its well-known URLs are used if sign-in accepts those.

    Raises ``ValueError`` for an authorization server that may not be reached,
    ``TimeoutError`` for a slow one, and the 400 to answer with for metadata
    that is refused.
    """
    client = MCPClient(server_url)
    resource, linked = await client.discover_auth()
    if not linked:
        return await _sign_in_details(client, server_url, resource)

    details, refusal = None, None
    try:
        async with asyncio.timeout(_LINKED_DETAILS_TIMEOUT_SECONDS):
            details = await _sign_in_details(client, server_url, resource)
            if details and details.metadata.get("registration_endpoint"):
                await _checked_registration(details.metadata, server_url)
                return details
    except (TimeoutError, ValueError, fastapi.HTTPException) as e:
        refusal = e

    try:
        resource, _ = await client.discover_auth(follow_link=False)
        known = await _sign_in_details(client, server_url, resource)
    except (ValueError, fastapi.HTTPException):
        known = None
    if known:
        return known
    if refusal:
        raise refusal
    return details and details.model_copy(update={"linked": True})


async def _sign_in_details(
    client: MCPClient, server_url: str, resource: dict[str, Any] | None
) -> _SignInDetails | None:
    """The details that follow from the protected-resource metadata, or ``None``
    when they don't name both endpoints sign-in needs. Raises as
    ``_discover_sign_in`` does."""
    auth_server_url = first_authorization_server(resource)
    if auth_server_url:
        resource_url = _trusted_resource((resource or {}).get("resource"), server_url)
        if not is_as_secure_as(auth_server_url, server_url):
            raise ValueError("it must be an https URL, as the server's own is")
        # The URL comes from the server's metadata: check it, to prevent SSRF.
        await validate_url_host(auth_server_url)
    else:
        # Some MCP servers (e.g. Linear) are their own auth server and serve
        # OAuth metadata directly without protected-resource metadata. Don't
        # assume a resource_url — omitting it lets the auth server choose the
        # correct audience for the token (RFC 8707 resource is optional).
        auth_server_url, resource_url = server_url, None

    discovered = await client.discover_auth_server_metadata(auth_server_url)
    if not discovered:
        return None
    # The issuer the metadata document must declare, decided by which
    # well-known URL answered; its ``issuer`` is only trusted when it matches
    # (RFC 8414 §3.3).
    metadata, expected_issuer = discovered
    if "authorization_endpoint" not in metadata or "token_endpoint" not in metadata:
        return None
    return _SignInDetails(
        resource=resource,
        resource_url=resource_url,
        metadata=metadata,
        issuer=_checked_issuer(metadata, expected_issuer, server_url),
    )


async def _checked_registration(
    metadata: dict[str, Any], server_url: str
) -> MCPTokenEndpointAuthMethod:
    """How to authenticate the client that the metadata's registration endpoint
    would give us. Raises the 400 to answer with when we can't register there."""
    try:
        auth_method = select_client_auth_method(metadata)
    except ValueError as e:
        raise fastapi.HTTPException(status_code=400, detail=str(e))
    registration_endpoint = metadata["registration_endpoint"]
    try:
        if not is_as_secure_as(registration_endpoint, server_url):
            raise ValueError("The registration URL must use https")
        # Validate the registration endpoint from metadata to prevent SSRF.
        await validate_url_host(registration_endpoint)
    except ValueError:
        raise fastapi.HTTPException(
            status_code=400,
            detail="Could not register an OAuth client because the MCP server's "
            "registration URL is invalid. Use a manual auth credential if supported.",
        )
    return auth_method


def _checked_issuer(
    metadata: dict[str, Any], expected_issuer: str, server_url: str
) -> str:
    """The issuer ``_validated_issuer`` vouches for, once the endpoints sign-in
    needs have been checked too. Raises the 400 to answer with when any is
    refused."""
    # The only endpoint we hand to the browser instead of fetching ourselves,
    # so nothing downstream vets its scheme.
    if not is_http_url(metadata["authorization_endpoint"]):
        logger.warning(
            f"Rejecting metadata from {server_host(expected_issuer)}: its "
            "authorization endpoint is not an http(s) URL"
        )
        raise fastapi.HTTPException(
            status_code=400,
            detail="This MCP server's authorization server metadata names a "
            "sign-in page that is not an http(s) URL. Sign-in was stopped.",
        )
    for name in ("authorization_endpoint", "token_endpoint"):
        if not is_as_secure_as(metadata[name], server_url):
            logger.warning(
                f"Rejecting metadata from {server_host(expected_issuer)}: its "
                f"{name} is not an https URL"
            )
            raise fastapi.HTTPException(
                status_code=400,
                detail="This MCP server's authorization server metadata names a "
                f"{name} that is not an https URL. Sign-in was stopped.",
            )
    return _validated_issuer(metadata, expected_issuer)


def _trusted_resource(resource: Any, server_url: str) -> str:
    """The protected-resource ``resource`` identifier, if it names *server_url*.

    RFC 9728 §3.3 requires it to be the URL the metadata was fetched for.  A
    server naming another origin would have us request a token minted for a
    different API and then send it to itself (a mix-up); in that case the
    server URL is used as the resource indicator instead.

    Only the origin has to match, because metadata at a well-known URL often
    names the whole origin. Metadata reached through a server's link has already
    had to name the exact URL (``describes_server``).
    """
    if not isinstance(resource, str) or not resource:
        return server_url
    if url_origin(resource) != url_origin(server_url):
        logger.warning(
            "Ignoring resource %r from %s: it names another origin",
            resource,
            server_host(server_url),
        )
        return server_url
    return resource


def _canonical_issuer(url: str) -> str:
    """*url* with the scheme and host lowercased and a trailing slash dropped.

    Scheme and host are case-insensitive (RFC 3986 §3.1, §3.2.2); the path is
    not, so it is compared verbatim.
    """
    scheme, host = url_origin(url)
    return f"{scheme}://{host}{urlparse(url).path.rstrip('/')}"


def _validated_issuer(metadata: dict[str, Any], expected_issuer: str) -> str:
    """The metadata's ``issuer``, rejecting the document if it names another.

    RFC 8414 §3.3 requires the issuer in the metadata document to be the URL
    the document was fetched for.  A document declaring someone else's issuer
    is rejected outright rather than having just its issuer dropped: leaving
    the issuer empty would set ``iss_required`` to ``False`` and turn the
    callback's mismatch check into a no-op, so a hostile authorization server
    could disable RFC 9207 mix-up protection by claiming, say,
    ``https://accounts.google.com``.  We either trust this document or we do
    not; trusting its endpoints while discarding its issuer is the worst of
    both.

    A document that declares no issuer at all is a different case: it claims
    nothing, so there is nothing to bind and nothing to disbelieve.  Mix-up
    protection is simply unavailable, which is how servers predating RFC 9207
    behave.
    """
    issuer = metadata.get("issuer")
    if not isinstance(issuer, str) or not issuer:
        return ""
    if not is_http_url(issuer) or (
        _canonical_issuer(issuer) != _canonical_issuer(expected_issuer)
    ):
        logger.warning(
            "Rejecting metadata from %s: it declares issuer %r, which names "
            "another server",
            server_host(expected_issuer),
            issuer,
        )
        raise fastapi.HTTPException(
            status_code=400,
            detail="This MCP server's authorization server metadata declares "
            "an issuer that does not match where the metadata was published. "
            "Sign-in was stopped because the server's identity cannot be "
            "verified.",
        )
    return issuer


class _SignInClient(BaseModel):
    """The OAuth client a sign-in uses, and the revocation endpoint kept for it."""

    client_id: str
    client_secret: str = ""
    token_endpoint_auth_method: MCPTokenEndpointAuthMethod = "none"
    revoke_url: str | None = None
    # Whether the client ID is the URL of AutoGPT's client metadata document.
    metadata_document: bool = False


async def _sign_in_client(
    *,
    details: _SignInDetails,
    server_url: str,
    redirect_uri: str,
    scopes: list[str],
    frontend_base_url: str,
    revoke_url: str | None,
) -> _SignInClient:
    """The client to sign in with: the app registered with the server in
    advance, else one registered now (RFC 7591), else AutoGPT's client metadata
    document, else the placeholder a server that takes any public client
    accepts. Registration comes before the document so that every server that
    registers us keeps doing so, and the document stands in when registration
    fails. Raises the 400 to answer with when none will do."""
    metadata = details.metadata
    # ("", "") for a server that needs an app registered in advance, on a
    # deployment without that app's keys.
    preregistered = preregistered_client(server_url, settings.secrets)
    app_keys = preregistered if preregistered and all(preregistered) else None
    if app_keys:
        return _preregistered_client(server_url, metadata, app_keys, revoke_url)
    document = _metadata_document_client(metadata, frontend_base_url, revoke_url)
    if metadata.get("registration_endpoint"):
        try:
            return await _registered_client(
                metadata, server_url, redirect_uri, scopes, revoke_url
            )
        # Every 400 registration answers with means it gave no client we can
        # use: it refused us, its URL failed our checks, or what it returned
        # was unusable. The document stands in for any of them safely: it
        # holds no secret to leak, the server's metadata has already passed
        # every check, and the person still consents at the server.
        except fastapi.HTTPException:
            if not document:
                raise
            logger.info(
                "Could not register with %s: signing in with AutoGPT's client "
                "metadata document instead",
                server_host(server_url),
            )
    if document:
        return document
    if preregistered is not None:
        raise _refusal(
            f"Sign-in to {server_host(server_url)} is not set up on this "
            "platform yet: the server only accepts an OAuth app registered with "
            "it in advance."
        )
    # A server with no DCR that only takes secret-holding clients rejects the
    # placeholder with "invalid client id" on its own page, after the user has
    # left the platform. Say so here instead. One found only through its link
    # may say it takes public clients and still refuse the placeholder, so it
    # gets the same answer.
    if details.linked or requires_registered_client(metadata):
        raise _refusal(
            f"Sign-in to {server_host(server_url)} is not available on this "
            "platform: the server only accepts an OAuth app registered with it "
            "in advance, and none is registered for it here."
        )
    return _SignInClient(client_id="autogpt-platform", revoke_url=revoke_url)


def _refusal(reason: str) -> fastapi.HTTPException:
    """The 400 for a server this platform can't sign in to with OAuth, which
    tells the connect panel to offer the manual-token form."""
    return fastapi.HTTPException(
        status_code=400,
        detail={
            "code": NO_OAUTH_CODE,
            "message": f"{reason} "
            "You may need to provide an auth credential manually.",
        },
    )


def _preregistered_client(
    server_url: str,
    metadata: dict[str, Any],
    credentials: tuple[str, str],
    revoke_url: str | None,
) -> _SignInClient:
    """The app registered with the server in advance, once the endpoints its
    secret would be sent to are the provider's own."""
    try:
        check_preregistered_endpoints(server_url, metadata)
    except ValueError as e:
        logger.warning("Refusing pre-registered client sign-in: %s", e)
        raise fastapi.HTTPException(status_code=400, detail=str(e))
    trusted_revoke_url = preregistered_revocation_endpoint(server_url, revoke_url)
    if revoke_url and not trusted_revoke_url:
        logger.warning(
            "Ignoring off-host revocation endpoint advertised by %s",
            server_host(server_url),
        )
    try:
        auth_method = select_client_auth_method(metadata)
    except ValueError as e:
        raise fastapi.HTTPException(status_code=400, detail=str(e))
    client_id, client_secret = credentials
    return _SignInClient(
        client_id=client_id,
        client_secret=client_secret,
        token_endpoint_auth_method=auth_method,
        revoke_url=(
            trusted_revoke_url if preregistered_app_revokes_tokens(server_url) else None
        ),
    )


async def _registered_client(
    metadata: dict[str, Any],
    server_url: str,
    redirect_uri: str,
    scopes: list[str],
    revoke_url: str | None,
) -> _SignInClient:
    """A client registered with the server's registration endpoint now.
    Raises the 400 to answer with when the server won't register one we can
    use."""
    requested_auth_method = await _checked_registration(metadata, server_url)
    reg_result = await _register_mcp_client(
        metadata["registration_endpoint"],
        redirect_uri,
        server_url,
        requested_auth_method,
        scopes=scopes,
        supports_refresh_token="refresh_token"
        in (metadata.get("grant_types_supported") or []),
    )
    if not reg_result:
        raise fastapi.HTTPException(
            status_code=400,
            detail="Could not register an OAuth client with this MCP server. "
            "Use a manual auth credential if supported.",
        )
    try:
        registration = MCPClientRegistration.model_validate(
            {
                **reg_result,
                "token_endpoint_auth_method": reg_result.get(
                    "token_endpoint_auth_method", requested_auth_method
                ),
            }
        )
    except ValueError:
        raise fastapi.HTTPException(
            status_code=400,
            detail="The MCP server returned an invalid registered client, "
            "unsupported authentication method, or missing client secret. "
            "Use a manual auth credential if supported.",
        )
    return _SignInClient(
        client_id=registration.client_id,
        client_secret=registration.client_secret.get_secret_value(),
        token_endpoint_auth_method=registration.token_endpoint_auth_method,
        revoke_url=revoke_url,
    )


def _metadata_document_client(
    metadata: dict[str, Any], frontend_base_url: str, revoke_url: str | None
) -> _SignInClient | None:
    """AutoGPT's client metadata document as the client, where the server
    accepts such clients and this platform's frontend can serve one. It is a
    public client: the code is redeemed with PKCE and no secret."""
    if not accepts_metadata_document_client(metadata):
        return None
    client_id = metadata_document_client_id(frontend_base_url)
    if not client_id:
        return None
    return _SignInClient(
        client_id=client_id, revoke_url=revoke_url, metadata_document=True
    )


async def _register_mcp_client(
    registration_endpoint: str,
    redirect_uri: str,
    server_url: str,
    token_endpoint_auth_method: MCPTokenEndpointAuthMethod = "client_secret_post",
    *,
    scopes: list[str] | None = None,
    supports_refresh_token: bool = False,
) -> dict[str, Any] | None:
    """Attempt Dynamic Client Registration (RFC 7591) with an MCP auth server."""
    try:
        grant_types = ["authorization_code"]
        if supports_refresh_token:
            grant_types.append("refresh_token")
        payload: dict[str, str | list[str]] = {
            "client_name": "AutoGPT Platform",
            "redirect_uris": [redirect_uri],
            "grant_types": grant_types,
            "response_types": ["code"],
            "token_endpoint_auth_method": token_endpoint_auth_method,
            "application_type": "web",
        }
        if scopes:
            payload["scope"] = " ".join(scopes)
        response = await Requests(
            raise_for_status=True,
            extra_url_validator=keeps_https(registration_endpoint),
        ).post(
            registration_endpoint,
            json=payload,
        )
        data = response.json()
        if isinstance(data, dict) and "client_id" in data:
            return data
        return None
    except Exception as e:
        logger.warning(
            "Dynamic client registration failed for %s: %s", server_host(server_url), e
        )
        return None
