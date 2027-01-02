"""
OAuth 2.0 Provider Endpoints

Implements OAuth 2.0 Authorization Code flow with PKCE support.

Flow:
1. User clicks "Login with AutoGPT" in 3rd party app
2. App redirects user to /auth/authorize with client_id, redirect_uri, scope, state
3. User sees consent screen (if not already logged in, redirects to login first)
4. User approves → backend creates authorization code
5. User redirected back to app with code
6. App exchanges code for access/refresh tokens at /api/oauth/token
7. App uses access token to call external API endpoints
"""

import asyncio
import base64
import io
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Annotated, Literal, Optional
from urllib.parse import (
    parse_qsl,
    unquote,
    unquote_plus,
    urlencode,
    urlparse,
    urlsplit,
    urlunsplit,
)

from autogpt_libs.auth import get_user_id
from fastapi import (
    APIRouter,
    Body,
    Depends,
    HTTPException,
    Query,
    Request,
    Security,
    UploadFile,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from gcloud.aio import storage as async_storage
from PIL import Image
from prisma.enums import APIKeyPermission
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from backend.api.external.v2.mcp_scopes import mcp_scopes
from backend.api.features.local_executor.gating import is_local_executor_enabled
from backend.api.features.local_executor.oauth_app import is_local_pc_app
from backend.api.features.oauth_client_metadata import (
    ClientMetadataError,
    client_host,
    find_metadata_document_client,
    is_metadata_document_client_id,
    is_self_registered,
    open_client_refusal,
    shown_identity,
)
from backend.api.features.oauth_client_policy import redirect_host_blocked
from backend.api.features.oauth_metadata import oauth_issuer
from backend.api.features.oauth_registration import IGNORED_SCOPES
from backend.api.features.oauth_registration import router as registration_router
from backend.api.features.oauth_registration import without_ignored_scopes
from backend.api.middleware.body_limit import request_body_limit
from backend.api.utils.validation_errors import bounded_validation_errors
from backend.copilot.tools.local_pc_shim import get_shim_manager
from backend.data.account_deletion import refuse_closed_account
from backend.data.auth.oauth import (
    InvalidClientError,
    InvalidGrantError,
    OAuthAccessToken,
    OAuthApplicationInfo,
    OAuthRefreshToken,
    RefreshTokenFamilyRevokedError,
    TokenIntrospectionResult,
    confirm_code_still_granted,
    consume_authorization_code,
    create_access_token,
    create_authorization_code,
    create_refresh_token,
    get_oauth_application,
    get_oauth_application_by_id,
    introspect_token,
    list_user_oauth_applications,
    refresh_tokens,
    revoke_access_token,
    revoke_refresh_token,
    update_oauth_application,
    validate_client_credentials,
    validate_redirect_uri,
    validate_scopes,
)
from backend.data.entitlement import enforce_payment_paywall
from backend.util.settings import Settings
from backend.util.text_limits import MAX_URL_LENGTH
from backend.util.virus_scanner import scan_content_safe

settings = Settings()
logger = logging.getLogger(__name__)

router = APIRouter()
router.include_router(registration_router)

# The consent page sends the client's state to Approve and Deny alike, so
# both take the same bound, far above any state a client sends.
MAX_STATE_LENGTH = 16_384


async def push_shim_revocation(user_id: str, client_id: str) -> None:
    """Have this user's Local PC connections for the app recheck their tokens.

    Each computer signs in on its own, so only the connections whose own token
    was revoked close; the user's other computers stay connected."""
    try:
        notified = await get_shim_manager().push_token_revocation(user_id, client_id)
    except Exception:
        logger.exception(
            "Failed to push Local PC token revocation for user #%s app %s; "
            "the durable OAuth revocation remains effective",
            user_id,
            client_id,
        )
        return
    if notified:
        logger.info(
            "Asked %d Local PC connection(s) for user #%s app %s to recheck "
            "their tokens",
            notified,
            user_id,
            client_id,
        )


# ============================================================================
# Request/Response Models
# ============================================================================


class TokenResponse(BaseModel):
    """OAuth 2.0 token response"""

    token_type: Literal["Bearer"] = "Bearer"
    access_token: str
    access_token_expires_at: datetime
    expires_in: int = Field(description="Seconds until the access token expires")
    refresh_token: str
    refresh_token_expires_at: datetime
    scope: str = Field(description="The granted scopes, space-separated")
    scopes: list[str]


class ErrorResponse(BaseModel):
    """OAuth 2.0 error response"""

    error: str
    error_description: Optional[str] = None


class TokenErrorResponse(ErrorResponse):
    """A refused token request (RFC 6749 §5.2). `detail` repeats the
    description, as every other error this API sends carries one."""

    detail: str


class OAuthApplicationPublicInfo(BaseModel):
    """Public information about an OAuth application (for consent screen)"""

    name: str = Field(
        description="The application's name, or for one that registered itself "
        "with a verified client's callbacks, that client's"
    )
    description: Optional[str] = None
    logo_url: Optional[str] = None
    scopes: list[str]
    self_registered: bool = Field(
        description="The application registered or described itself; nobody has "
        "reviewed it"
    )
    client_host: Optional[str] = Field(
        default=None,
        description="The host that identifies the client: its metadata "
        "document's, or the verified callback's the sign-in returns to",
    )
    verified: bool = Field(
        default=False,
        description="The instance lists the client as verified",
    )
    local_pc: bool = Field(
        default=False,
        description="The application is this instance's own app for connecting "
        "a computer as a Local PC, which signs in from that computer",
    )


# ============================================================================
# Application Info Endpoint
# ============================================================================


@router.get(
    # A client ID can be a URL, whose slashes arrive decoded.
    "/app/{client_id:path}",
    responses={
        400: {"description": "redirect_uri is not registered for the application"},
        404: {"description": "Application not found or disabled"},
    },
)
async def get_oauth_app_info(
    client_id: str,
    redirect_uri: Optional[str] = Query(
        default=None,
        description=(
            "Where the page will send the user back to. When given, it must be "
            "one of the application's registered redirect URIs."
        ),
    ),
    user_id: str = Security(get_user_id),
) -> OAuthApplicationPublicInfo:
    """
    Get public information about an OAuth application.

    This endpoint is used by the consent screen and the integration setup
    wizard to display application details to the user before they authorize
    access. Both pages send the `redirect_uri` they were given and send the
    user back there only once this endpoint accepts it, so neither redirects
    to an address the application did not register (RFC 6749 4.1.2.1).

    Returns:
    - name: Application name
    - description: Application description (if provided)
    - scopes: List of scopes the application is allowed to request
    """
    try:
        app = await _find_app(client_id, user_id)
    except ClientMetadataError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"The application's metadata document can't be used: {e}",
        ) from e
    # A self-registered app stops with the setting that admits it, and a
    # blocked app stops everywhere, so the pages don't offer a sign-in that
    # /authorize or /token would refuse.
    if not app or not app.is_active or open_client_refusal(app) or _blocked(app):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Application not found",
        )
    if redirect_uri is not None and not validate_redirect_uri(app, redirect_uri):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="redirect_uri is not registered for this application",
        )

    identity = shown_identity(app, redirect_uri)
    return OAuthApplicationPublicInfo(
        name=identity.name,
        description=app.description,
        logo_url=app.logo_url,
        scopes=[s.value for s in app.scopes],
        self_registered=is_self_registered(app),
        client_host=identity.host,
        verified=identity.verified,
        local_pc=is_local_pc_app(app.client_id),
    )


async def _find_app(client_id: str, user_id: str) -> Optional[OAuthApplicationInfo]:
    """The app a client ID names, through its metadata document when the ID
    is one's URL, for the signed-in user."""
    if is_metadata_document_client_id(client_id):
        return await find_metadata_document_client(client_id, user_id)
    return await get_oauth_application(client_id)


# ============================================================================
# Authorization Endpoint
# ============================================================================


class AuthorizeRequest(BaseModel):
    """OAuth 2.0 authorization request"""

    client_id: str = Field(description="Client identifier")
    redirect_uri: str = Field(description="Redirect URI")
    scopes: list[str] = Field(
        max_length=len(APIKeyPermission) + len(IGNORED_SCOPES),
        description="List of scopes",
    )
    state: str = Field(
        description="Anti-CSRF token from client", max_length=MAX_STATE_LENGTH
    )
    response_type: str = Field(
        default="code", description="Must be 'code' for authorization code flow"
    )
    # Its format is checked in the handler, once the client and redirect
    # URI check out, so a bad challenge goes back to the client as
    # invalid_request rather than a 422 the client never sees.
    code_challenge: str = Field(
        description="RFC 7636 PKCE code challenge (required)",
    )
    code_challenge_method: Literal["S256", "plain"] = Field(
        default="S256", description="PKCE code challenge method (S256 recommended)"
    )


class AuthorizeResponse(BaseModel):
    """OAuth 2.0 authorization response with redirect URL"""

    redirect_url: str = Field(description="URL to redirect the user to")


class DenyAuthorizeRequest(BaseModel):
    """OAuth 2.0 authorization denial request."""

    # A metadata document's URL is a client ID too.
    client_id: str = Field(description="Client identifier", max_length=MAX_URL_LENGTH)
    redirect_uri: str = Field(description="Redirect URI", max_length=MAX_URL_LENGTH)
    # It goes back to the client on the redirect URL. Approve's bound: the
    # consent page sends Deny the same state.
    state: str = Field(
        description="Anti-CSRF token from client", max_length=MAX_STATE_LENGTH
    )


async def _get_valid_authorization_app(
    client_id: str, redirect_uri: str, user_id: str
) -> OAuthApplicationInfo:
    try:
        app = await _find_app(client_id, user_id)
    except ClientMetadataError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid OAuth client: {e}",
        ) from e
    if not app or not app.is_active or _blocked(app):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or inactive OAuth client",
        )
    if not validate_redirect_uri(app, redirect_uri):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid redirect_uri",
        )
    return app


def _blocked(app: OAuthApplicationInfo) -> bool:
    """Whether the blocklist cuts the app off: it sends users to a blocked
    host, or its metadata document is on one. App info, /authorize and /token
    all ask, through any of its redirect URIs, so no sign-in starts that
    /token would refuse."""
    document = [app.client_id] if client_host(app) else []
    return any(redirect_host_blocked(uri) for uri in [*app.redirect_uris, *document])


@router.post("/authorize")
async def authorize(
    request: AuthorizeRequest = Body(),
    user_id: str = Security(get_user_id),
) -> AuthorizeResponse:
    """
    OAuth 2.0 Authorization Endpoint

    User must be logged in (authenticated with Supabase JWT).
    This endpoint creates an authorization code and returns a redirect URL.

    PKCE (Proof Key for Code Exchange) is REQUIRED for all authorization requests.

    The frontend consent screen should call this endpoint after the user approves,
    then redirect the user to the returned `redirect_url`.

    Request Body:
    - client_id: The OAuth application's client ID
    - redirect_uri: Where to redirect after authorization (must match registered URI)
    - scopes: List of permissions (e.g., "EXECUTE_GRAPH READ_GRAPH")
    - state: Anti-CSRF token provided by client (will be returned in redirect)
    - response_type: Must be "code" (for authorization code flow)
    - code_challenge: PKCE code challenge (required)
    - code_challenge_method: "S256" (recommended) or "plain"

    Returns:
    - redirect_url: The URL to redirect the user to (includes authorization code)

    Error cases return a redirect_url with error parameters once the client and
    its redirect_uri check out; before that (unknown or inactive client, an
    unregistered redirect_uri) they raise HTTPException, so the platform never
    redirects to a URI no registered client vouches for (RFC 6749 4.1.2.1).
    """
    # Raises before any redirect is built, so nothing below can send the user to
    # a URI no registered, active client vouches for.
    try:
        app = await _get_valid_authorization_app(
            request.client_id, request.redirect_uri, user_id
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in authorization endpoint: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred",
        ) from e

    try:
        if request.response_type != "code":
            return _error_redirect_url(
                request.redirect_uri,
                request.state,
                "unsupported_response_type",
                "Only 'code' response type is supported",
            )

        if app.is_public and request.code_challenge_method != "S256":
            return _error_redirect_url(
                request.redirect_uri,
                request.state,
                "invalid_request",
                "Public clients must use the S256 PKCE challenge method",
            )
        if (
            request.code_challenge_method == "S256"
            and re.fullmatch(r"[A-Za-z0-9_-]{43}", request.code_challenge) is None
        ):
            return _error_redirect_url(
                request.redirect_uri,
                request.state,
                "invalid_request",
                "S256 code_challenge must be a 43-character base64url value",
            )
        if (
            request.code_challenge_method == "plain"
            and re.fullmatch(r"[A-Za-z0-9\-._~]{43,128}", request.code_challenge)
            is None
        ):
            return _error_redirect_url(
                request.redirect_uri,
                request.state,
                "invalid_request",
                "plain code_challenge must be 43 to 128 unreserved characters",
            )

        # Parse and validate scopes. offline_access alone leaves none, so it
        # is refused below: the consent page can't approve nothing.
        try:
            requested_scopes = [
                APIKeyPermission(s)
                for s in without_ignored_scopes(s.strip() for s in request.scopes)
            ]
        except ValueError as e:
            return _error_redirect_url(
                request.redirect_uri,
                request.state,
                "invalid_scope",
                f"Invalid scope: {e}",
            )

        if not requested_scopes:
            return _error_redirect_url(
                request.redirect_uri,
                request.state,
                "invalid_scope",
                "At least one scope is required",
            )

        if not validate_scopes(app, requested_scopes):
            return _error_redirect_url(
                request.redirect_uri,
                request.state,
                "invalid_scope",
                "Application is not authorized for all requested scopes. "
                f"Allowed: {', '.join(s.value for s in app.scopes)}",
            )
        # A self-registered app stops with the setting that admits its kind,
        # and gets only what the MCP tools need, which can be fewer permissions
        # than its row holds.
        if refusal := open_client_refusal(app):
            return _error_redirect_url(
                request.redirect_uri,
                request.state,
                "unauthorized_client",
                refusal[:1].upper() + refusal[1:],
            )
        if is_self_registered(app) and (
            outside := {s.value for s in requested_scopes} - set(mcp_scopes())
        ):
            return _error_redirect_url(
                request.redirect_uri,
                request.state,
                "invalid_scope",
                "A self-registered application can only request the MCP "
                f"server's permissions, not {', '.join(sorted(outside))}",
            )

        # Linking a computer belongs to the Local PC rollout, like every Local
        # PC route and connection. Checked at sign-in too, so a user outside
        # it gets no token at all rather than one every connection refuses.
        if (
            APIKeyPermission.CONNECT_LOCAL_EXECUTOR in requested_scopes
            and not await is_local_executor_enabled(user_id)
        ):
            return _error_redirect_url(
                request.redirect_uri,
                request.state,
                "access_denied",
                "Local PC isn't available for this account yet.",
            )

        # Auth's closed-account cache can lag the close by a few seconds.
        await refuse_closed_account(user_id)
        # Create authorization code
        auth_code = await create_authorization_code(
            application_id=app.id,
            user_id=user_id,
            scopes=requested_scopes,
            redirect_uri=request.redirect_uri,
            code_challenge=request.code_challenge,
            code_challenge_method=request.code_challenge_method,
        )

        # Build redirect URL with authorization code
        params = {
            "code": auth_code.code,
            "state": request.state,
            "iss": str(oauth_issuer()),
        }
        redirect_url = _redirect_url_with_params(request.redirect_uri, params)

        logger.info(
            f"Authorization code issued for user #{user_id} "
            f"and app {app.name} (#{app.id})"
        )

        return AuthorizeResponse(redirect_url=redirect_url)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in authorization endpoint: {e}", exc_info=True)
        return _error_redirect_url(
            request.redirect_uri,
            request.state,
            "server_error",
            "An unexpected error occurred",
        )


@router.post(
    "/authorize/deny",
    responses={
        400: {
            "description": "Unknown or inactive client, or an unregistered redirect_uri"
        }
    },
)
async def deny_authorization(
    request: DenyAuthorizeRequest = Body(),
    user_id: str = Security(get_user_id),
) -> AuthorizeResponse:
    await _get_valid_authorization_app(request.client_id, request.redirect_uri, user_id)
    return _error_redirect_url(
        request.redirect_uri,
        request.state,
        "access_denied",
        "User denied access",
    )


def _error_redirect_url(
    redirect_uri: str,
    state: str,
    error: str,
    error_description: Optional[str] = None,
) -> AuthorizeResponse:
    """Helper to build redirect URL with OAuth error parameters"""
    params = {
        "error": error,
        "state": state,
        "iss": str(oauth_issuer()),
    }
    if error_description:
        params["error_description"] = error_description

    redirect_url = _redirect_url_with_params(redirect_uri, params)
    return AuthorizeResponse(redirect_url=redirect_url)


def _redirect_url_with_params(redirect_uri: str, params: dict[str, str]) -> str:
    parts = urlsplit(redirect_uri)
    query = parse_qsl(parts.query, keep_blank_values=True)
    query.extend(params.items())
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)
    )


# ============================================================================
# Token Endpoint
# ============================================================================


_CLIENT_ID_DESCRIPTION = "Required unless the client authenticates with HTTP Basic"


class TokenRequestByCode(BaseModel):
    grant_type: Literal["authorization_code"]
    code: str = Field(description="Authorization code")
    redirect_uri: str = Field(
        description="Redirect URI (must match authorization request)"
    )
    client_id: str = Field(description=_CLIENT_ID_DESCRIPTION)
    client_secret: str = ""
    code_verifier: str = Field(max_length=128, description="PKCE code verifier")


class TokenRequestByRefreshToken(BaseModel):
    grant_type: Literal["refresh_token"]
    refresh_token: str
    client_id: str = Field(description=_CLIENT_ID_DESCRIPTION)
    client_secret: str = ""


OAuthTokenRequest = Annotated[
    TokenRequestByCode | TokenRequestByRefreshToken,
    Field(discriminator="grant_type"),
]
_TOKEN_REQUEST_ADAPTER = TypeAdapter(OAuthTokenRequest)


def _published_schema(model: type[BaseModel]) -> dict:
    # HTTP Basic can carry the client id; the parser copies it in before validating.
    schema = model.model_json_schema()
    schema["required"] = [f for f in schema["required"] if f != "client_id"]
    return schema


_TOKEN_REQUEST_BODY_SCHEMA = {
    "content": {
        content_type: {
            "schema": {
                "oneOf": [
                    _published_schema(TokenRequestByCode),
                    _published_schema(TokenRequestByRefreshToken),
                ],
                "discriminator": {"propertyName": "grant_type"},
            }
        }
        for content_type in (
            "application/json",
            "application/x-www-form-urlencoded",
        )
    },
    "required": True,
}


# A token request is a handful of short fields.
TOKEN_REQUEST_BODY_LIMIT = 64 * 1024


@router.post(
    "/token",
    response_model=TokenResponse,
    openapi_extra={"requestBody": _TOKEN_REQUEST_BODY_SCHEMA},
    responses={422: {"description": "The token request is malformed"}},
)
@request_body_limit(TOKEN_REQUEST_BODY_LIMIT)
async def token(
    http_request: Request,
) -> TokenResponse | JSONResponse:
    """
    OAuth 2.0 Token Endpoint

    Exchanges authorization code or refresh token for access token.

    Takes a form-encoded body, as RFC 6749 specifies, or a JSON body. The client
    authenticates with `client_id` and `client_secret` in the body, or with HTTP
    Basic.

    Grant Types:
    1. authorization_code: Exchange authorization code for tokens
       - Required: grant_type, code, redirect_uri, code_verifier, and client_id
         unless the client authenticates with HTTP Basic
       - client_secret is required only for confidential clients

    2. refresh_token: Exchange refresh token for new access token
       - Required: grant_type, refresh_token, and client_id unless the client
         authenticates with HTTP Basic
       - client_secret is required only for confidential clients

    Returns:
    - access_token: Bearer token for API access (1 hour TTL)
    - token_type: "Bearer"
    - expires_in: Seconds until access token expires
    - refresh_token: Token for refreshing access (30 days TTL)
    - scope: The granted scopes, space-separated
    - scopes: The same scopes, as a list

    A refused request gets an RFC 6749 §5.2 error: `error` (`invalid_client`,
    `invalid_grant`, `unauthorized_client` or `invalid_request`) and
    `error_description`, with `detail` repeating the description. A client
    that authenticated with HTTP Basic is refused with a `Basic` challenge.
    """
    try:
        return await _issue_tokens(http_request)
    except _TokenError as e:
        return e.response(basic_auth=_uses_basic_auth(http_request))


async def _issue_tokens(http_request: Request) -> TokenResponse:
    request = await _parse_token_request(http_request)

    # Validate client credentials. Public authorization-code clients prove
    # possession with PKCE. Public refresh clients authenticate with the
    # refresh token itself; refresh_tokens binds it to this application before
    # issuing anything. Confidential clients always require their secret.
    try:
        if request.grant_type == "authorization_code":
            app = await validate_client_credentials(
                request.client_id,
                request.client_secret,
                code_verifier=request.code_verifier,
            )
        else:
            app = await validate_client_credentials(
                request.client_id,
                request.client_secret,
                allow_public_without_secret=True,
            )
    except InvalidClientError as e:
        raise _TokenError(status.HTTP_401_UNAUTHORIZED, "invalid_client", str(e)) from e
    # RFC 6749 §5.2: a client uses only the grants it was registered for. A
    # public client refreshes with the refresh token alone, so this is the
    # only check between it and a grant its registration leaves out.
    if request.grant_type not in app.grant_types:
        # The description keeps the prefix `detail` had before `error`
        # existed, since callers match on it.
        raise _TokenError(
            status.HTTP_400_BAD_REQUEST,
            "unauthorized_client",
            "unauthorized_client: this application is not registered for the "
            f"{request.grant_type} grant",
        )
    # Turning the setting off stops every self-registered client getting
    # codes and tokens, not only new registrations. An access token it already
    # holds works until it expires, within the hour.
    if refusal := open_client_refusal(app):
        raise _TokenError(
            status.HTTP_400_BAD_REQUEST,
            "unauthorized_client",
            f"unauthorized_client: {refusal}",
        )
    # Blocking a host cuts off the apps that send users there, and a client
    # identified by a document on it: no new access tokens, so the ones they
    # hold run out within the hour.
    if _blocked(app):
        raise _TokenError(
            status.HTTP_400_BAD_REQUEST,
            "unauthorized_client",
            "unauthorized_client: this application has been blocked",
        )

    # Handle authorization_code grant
    if request.grant_type == "authorization_code":
        # Consume authorization code
        try:
            user_id, scopes = await consume_authorization_code(
                code=request.code,
                application_id=app.id,
                redirect_uri=request.redirect_uri,
                code_verifier=request.code_verifier,
            )
        except InvalidGrantError as e:
            raise _TokenError(
                status.HTTP_400_BAD_REQUEST, "invalid_grant", str(e)
            ) from e

        # Create access and refresh tokens
        refresh_family_id = str(uuid.uuid4())
        refresh_token = await create_refresh_token(
            app.id,
            user_id,
            scopes,
            family_id=refresh_family_id,
        )
        access_token = await create_access_token(
            app.id,
            user_id,
            scopes,
            refresh_family_id=refresh_family_id,
        )
        try:
            await confirm_code_still_granted(request.code, refresh_family_id)
        except InvalidGrantError as e:
            raise _TokenError(
                status.HTTP_400_BAD_REQUEST, "invalid_grant", str(e)
            ) from e

        logger.info(
            f"Access token issued for user #{user_id} and app {app.name} (#{app.id})"
            "via authorization code"
        )

        if not access_token.token or not refresh_token.token:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to generate tokens",
            )

        return _token_response(access_token, refresh_token)

    # Handle refresh_token grant
    else:
        # Refresh access token
        try:
            new_access_token, new_refresh_token = await refresh_tokens(
                request.refresh_token,
                app.id,
                # The MCP tools can need less by now than when the token was granted.
                grantable=set(mcp_scopes()) if is_self_registered(app) else None,
            )
        except RefreshTokenFamilyRevokedError as e:
            await push_shim_revocation(e.user_id, app.client_id)
            raise _TokenError(
                status.HTTP_400_BAD_REQUEST, "invalid_grant", str(e)
            ) from e
        except InvalidGrantError as e:
            raise _TokenError(
                status.HTTP_400_BAD_REQUEST, "invalid_grant", str(e)
            ) from e

        logger.info(
            f"Tokens refreshed for user #{new_access_token.user_id} "
            f"by app {app.name} (#{app.id})"
        )

        if not new_access_token.token or not new_refresh_token.token:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to generate tokens",
            )

        return _token_response(new_access_token, new_refresh_token)


async def _parse_token_request(http_request: Request) -> OAuthTokenRequest:
    """Parse the OAuth token request from JSON or standard form encoding.

    The client authenticates in the body or with HTTP Basic (RFC 6749 §2.3.1),
    which standard OAuth clients use by default.
    """
    content_type = (
        http_request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    )
    if content_type == "application/x-www-form-urlencoded":
        payload = dict(await http_request.form())
    elif content_type == "application/json" or content_type.endswith("+json"):
        try:
            payload = await http_request.json()
        except ValueError as exc:
            # JSONDecodeError and UnicodeDecodeError are both ValueErrors: a
            # body that isn't JSON, or isn't UTF-8, is the client's error.
            raise RequestValidationError(
                [
                    {
                        "type": "json_invalid",
                        "loc": ["body"],
                        "msg": "Invalid OAuth token request",
                    }
                ]
            ) from exc
    else:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Token requests must use JSON or application/x-www-form-urlencoded",
        )

    credentials = _basic_credentials(http_request.headers.get("authorization"))
    if credentials and isinstance(payload, dict):
        client_id, client_secret = credentials
        if (
            "client_secret" in payload
            or payload.get("client_id", client_id) != client_id
        ):
            raise _TokenError(
                status.HTTP_400_BAD_REQUEST,
                "invalid_request",
                "Authenticate the client with HTTP Basic or in the body, not both",
            )
        payload |= {"client_id": client_id, "client_secret": client_secret}

    try:
        return _TOKEN_REQUEST_ADAPTER.validate_python(payload)
    except ValidationError as exc:
        safe_errors = [
            {
                "type": error["type"],
                "loc": ["body", *error["loc"]],
                "msg": "Invalid OAuth token request",
            }
            for error in bounded_validation_errors(exc)
        ]
    raise RequestValidationError(safe_errors)


def _basic_credentials(authorization: Optional[str]) -> Optional[tuple[str, str]]:
    """The client id and secret from an HTTP Basic header, if there is one.

    RFC 6749 §2.3.1 form-encodes both before they are joined and base64'd.
    """
    scheme, _, encoded = (authorization or "").partition(" ")
    if scheme.lower() != "basic":
        return None
    try:
        decoded = base64.b64decode(encoded.strip(), validate=True).decode()
    except ValueError:  # bad base64, non-ASCII characters or non-UTF-8 bytes
        decoded = ""
    client_id, separator, client_secret = decoded.partition(":")
    if not separator:
        raise _TokenError(
            status.HTTP_401_UNAUTHORIZED,
            "invalid_client",
            "Malformed HTTP Basic client credentials",
        )
    return unquote_plus(client_id), unquote_plus(client_secret)


def _uses_basic_auth(http_request: Request) -> bool:
    scheme, _, _ = (http_request.headers.get("authorization") or "").partition(" ")
    return scheme.lower() == "basic"


class _TokenError(Exception):
    """A token request refused with an RFC 6749 §5.2 error code."""

    def __init__(self, status_code: int, error: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error = error
        self.message = message

    def response(self, basic_auth: bool) -> JSONResponse:
        # RFC 6749 §5.2: a client that authenticated with HTTP Basic is told
        # which scheme it failed, as an OAuth client library expects.
        headers = (
            {"WWW-Authenticate": 'Basic realm="oauth"'}
            if basic_auth and self.status_code == status.HTTP_401_UNAUTHORIZED
            else None
        )
        body = TokenErrorResponse(
            error=self.error, error_description=self.message, detail=self.message
        )
        return JSONResponse(
            status_code=self.status_code, content=body.model_dump(), headers=headers
        )


def _token_response(
    access_token: OAuthAccessToken, refresh_token: OAuthRefreshToken
) -> TokenResponse:
    scopes = [s.value for s in access_token.scopes]
    expires_in = access_token.expires_at - datetime.now(timezone.utc)
    return TokenResponse(
        access_token=access_token.token.get_secret_value(),
        access_token_expires_at=access_token.expires_at,
        expires_in=max(0, int(expires_in.total_seconds())),
        refresh_token=refresh_token.token.get_secret_value(),
        refresh_token_expires_at=refresh_token.expires_at,
        scope=" ".join(scopes),
        scopes=scopes,
    )


# ============================================================================
# Token Introspection Endpoint
# ============================================================================


@router.post("/introspect")
async def introspect(
    token: str = Body(description="Token to introspect"),
    token_type_hint: Optional[Literal["access_token", "refresh_token"]] = Body(
        None, description="Hint about token type ('access_token' or 'refresh_token')"
    ),
    client_id: str = Body(description="Client identifier"),
    client_secret: str = Body(description="Client secret"),
) -> TokenIntrospectionResult:
    """
    OAuth 2.0 Token Introspection Endpoint (RFC 7662)

    Allows clients to check if a token is valid and get its metadata.

    Returns:
    - active: Whether the token is currently active
    - scopes: List of authorized scopes (if active)
    - client_id: The client the token was issued to (if active)
    - user_id: The user the token represents (if active)
    - exp: Expiration timestamp (if active)
    - token_type: "access_token" or "refresh_token" (if active)
    """
    # Validate client credentials.
    # Introspect is a resource-server endpoint per RFC 7662 — public clients
    # don't typically call it. Confidential auth required; public clients
    # without a secret hit the standard "Public client requires PKCE
    # code_verifier" error from validate_client_credentials.
    try:
        await validate_client_credentials(client_id, client_secret)
    except InvalidClientError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(e),
        )

    # Introspect the token
    return await introspect_token(token, token_type_hint)


# ============================================================================
# Token Revocation Endpoint
# ============================================================================


@router.post("/revoke")
async def revoke(
    token: str = Body(description="Token to revoke"),
    token_type_hint: Optional[Literal["access_token", "refresh_token"]] = Body(
        None, description="Hint about token type ('access_token' or 'refresh_token')"
    ),
    client_id: str = Body(description="Client identifier"),
    client_secret: str | None = Body(None, description="Client secret"),
) -> dict[str, str]:
    """
    OAuth 2.0 Token Revocation Endpoint (RFC 7009)

    Allows clients to revoke an access or refresh token.

    Revoking a refresh token revokes its rotation family and associated access
    tokens. Revoking an access token does not revoke its refresh-token family.
    """
    # Validate client credentials
    try:
        app = await validate_client_credentials(
            client_id,
            client_secret or "",
            allow_public_without_secret=True,
        )
    except InvalidClientError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(e),
        )

    # Try to revoke as access token first
    # Note: We pass app.id to ensure the token belongs to the authenticated app
    if token_type_hint != "refresh_token":
        revoked = await revoke_access_token(token, app.id)
        if revoked:
            logger.info(
                f"Access token revoked for app {app.name} (#{app.id}); "
                f"user #{revoked.user_id}"
            )
            await push_shim_revocation(revoked.user_id, app.client_id)
            return {"status": "ok"}

    # Try to revoke as refresh token
    revoked = await revoke_refresh_token(token, app.id)
    if revoked:
        logger.info(
            f"Refresh token revoked for app {app.name} (#{app.id}); "
            f"user #{revoked.user_id}"
        )
        await push_shim_revocation(revoked.user_id, app.client_id)
        return {"status": "ok"}

    # Per RFC 7009, revocation endpoint returns 200 even if token not found
    # or if token belongs to a different application.
    # This prevents token scanning attacks.
    logger.warning(f"Unsuccessful token revocation attempt by app {app.name} #{app.id}")
    return {"status": "ok"}


# ============================================================================
# Application Management Endpoints (for app owners)
# ============================================================================


@router.get("/apps/mine")
async def list_my_oauth_apps(
    user_id: str = Security(get_user_id),
) -> list[OAuthApplicationInfo]:
    """
    List all OAuth applications owned by the current user.

    Returns a list of OAuth applications with their details including:
    - id, name, description, logo_url
    - client_id (public identifier)
    - redirect_uris, grant_types, scopes
    - is_active status
    - created_at, updated_at timestamps

    Note: client_secret is never returned for security reasons.
    """
    return await list_user_oauth_applications(user_id)


@router.patch("/apps/{app_id}/status")
async def update_app_status(
    app_id: str,
    user_id: str = Security(get_user_id),
    is_active: bool = Body(description="Whether the app should be active", embed=True),
) -> OAuthApplicationInfo:
    """
    Enable or disable an OAuth application.

    Only the application owner can update the status.
    When disabled, the application cannot be used for new authorizations
    and existing access tokens will fail validation.

    Returns the updated application info.
    """
    updated_app = await update_oauth_application(
        app_id=app_id,
        owner_id=user_id,
        is_active=is_active,
    )

    if not updated_app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Application not found or you don't have permission to update it",
        )

    action = "enabled" if is_active else "disabled"
    logger.info(f"OAuth app {updated_app.name} (#{app_id}) {action} by user #{user_id}")

    return updated_app


class UpdateAppLogoRequest(BaseModel):
    logo_url: str = Field(description="URL of the uploaded logo image")


@router.patch("/apps/{app_id}/logo")
async def update_app_logo(
    app_id: str,
    request: UpdateAppLogoRequest = Body(),
    user_id: str = Security(get_user_id),
) -> OAuthApplicationInfo:
    """
    Update the logo URL for an OAuth application.

    Only the application owner can update the logo.
    The logo should be uploaded first using the media upload endpoint,
    then this endpoint is called with the resulting URL.

    Logo requirements:
    - Must be square (1:1 aspect ratio)
    - Minimum 512x512 pixels
    - Maximum 2048x2048 pixels

    Returns the updated application info.
    """
    if (
        not (app := await get_oauth_application_by_id(app_id))
        or app.owner_id != user_id
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="OAuth App not found",
        )

    updated_app = await update_oauth_application(
        app_id=app_id,
        owner_id=user_id,
        logo_url=request.logo_url,
    )

    if not updated_app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Application not found or you don't have permission to update it",
        )

    if app.logo_url != request.logo_url:
        await _delete_app_current_logo_file(app)

    logger.info(
        f"OAuth app {updated_app.name} (#{app_id}) logo updated by user #{user_id}"
    )

    return updated_app


# Logo upload constraints
LOGO_MIN_SIZE = 512
LOGO_MAX_SIZE = 2048
LOGO_ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
# The Pillow parsers for LOGO_ALLOWED_TYPES. The content type is only what the
# client declared, so the bytes are handed to these parsers and no others.
LOGO_ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")
LOGO_MAX_FILE_SIZE = 3 * 1024 * 1024  # 3MB


@router.post(
    "/apps/{app_id}/logo/upload", dependencies=[Depends(enforce_payment_paywall)]
)
async def upload_app_logo(
    app_id: str,
    file: UploadFile,
    user_id: str = Security(get_user_id),
) -> OAuthApplicationInfo:
    """
    Upload a logo image for an OAuth application.

    Requirements:
    - Image must be square (1:1 aspect ratio)
    - Minimum 512x512 pixels
    - Maximum 2048x2048 pixels
    - Allowed formats: JPEG, PNG, WebP
    - Maximum file size: 3MB

    The image is uploaded to cloud storage and the app's logoUrl is updated.
    Returns the updated application info.
    """
    # Verify ownership to reduce vulnerability to DoS(torage) or DoM(oney) attacks
    if (
        not (app := await get_oauth_application_by_id(app_id))
        or app.owner_id != user_id
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="OAuth App not found",
        )

    # Check GCS configuration
    if not settings.config.resolved_public_site_media_bucket:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Media storage is not configured",
        )

    # Validate content type
    content_type = file.content_type
    if content_type not in LOGO_ALLOWED_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type. Allowed: JPEG, PNG, WebP. Got: {content_type}",
        )

    # Read file content
    try:
        file_bytes = await file.read()
    except Exception as e:
        logger.error(f"Error reading logo file: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to read uploaded file",
        )

    # Check file size
    if len(file_bytes) > LOGO_MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "File too large. "
                f"Maximum size is {LOGO_MAX_FILE_SIZE // 1024 // 1024}MB"
            ),
        )

    # Validate image dimensions
    try:
        width, height = await asyncio.to_thread(_logo_size, file_bytes)

        if width != height:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Logo must be square. Got {width}x{height}",
            )

        if width < LOGO_MIN_SIZE:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Logo too small. Minimum {LOGO_MIN_SIZE}x{LOGO_MIN_SIZE}. "
                f"Got {width}x{height}",
            )

        if width > LOGO_MAX_SIZE:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Logo too large. Maximum {LOGO_MAX_SIZE}x{LOGO_MAX_SIZE}. "
                f"Got {width}x{height}",
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error validating logo image: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image file",
        )

    # Scan for viruses
    filename = file.filename or "logo"
    await scan_content_safe(file_bytes, filename=filename)

    # Generate unique filename
    file_ext = os.path.splitext(filename)[1].lower() or ".png"
    unique_filename = f"{uuid.uuid4()}{file_ext}"
    storage_path = f"oauth-apps/{app_id}/logo/{unique_filename}"

    # Upload to GCS
    try:
        async with async_storage.Storage() as async_client:
            bucket_name = settings.config.resolved_public_site_media_bucket

            await async_client.upload(
                bucket_name, storage_path, file_bytes, content_type=content_type
            )

            logo_url = f"https://storage.googleapis.com/{bucket_name}/{storage_path}"
    except Exception as e:
        logger.error(f"Error uploading logo to GCS: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upload logo",
        )

    # Update the app with the new logo URL
    updated_app = await update_oauth_application(
        app_id=app_id,
        owner_id=user_id,
        logo_url=logo_url,
    )

    if not updated_app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Application not found or you don't have permission to update it",
        )

    await _delete_app_current_logo_file(app)

    logger.info(
        f"OAuth app {updated_app.name} (#{app_id}) logo uploaded by user #{user_id}"
    )

    return updated_app


def _logo_size(raw: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(raw), formats=LOGO_ALLOWED_FORMATS) as image:
        return image.size


async def _delete_app_current_logo_file(app: OAuthApplicationInfo):
    """
    Delete the current logo file for the given app, if there is one in our cloud storage
    """
    if not app.logo_url:
        return

    parsed = urlparse(app.logo_url)
    if parsed.scheme != "https" or parsed.netloc != "storage.googleapis.com":
        return

    bucket_and_path = unquote(parsed.path).lstrip("/").split("/", 1)
    if len(bucket_and_path) != 2:
        return
    bucket_name, object_path = bucket_and_path

    allowed_buckets = {
        settings.config.resolved_public_site_media_bucket,
        settings.config.resolved_private_user_data_bucket,
        settings.config.media_gcs_bucket_name,
    }
    allowed_buckets.discard("")
    expected_prefix = f"oauth-apps/{app.id}/logo/"
    if bucket_name not in allowed_buckets or not object_path.startswith(
        expected_prefix
    ):
        return

    try:
        async with async_storage.Storage() as async_client:
            await async_client.delete(bucket_name, object_path)
        logger.info(f"Deleted old logo for OAuth app #{app.id}: {object_path}")
    except Exception as e:
        logger.warning(
            f"Failed to delete old logo for OAuth app #{app.id}: {e}", exc_info=e
        )
