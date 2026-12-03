"""Dynamic client registration (RFC 7591), off unless the instance enables it.

MCP clients register themselves when they aren't given a client ID. Anyone can
call this, so it registers public clients only: no secret, PKCE with S256, and
the MCP server's permissions. A client may send users to an https site, the
loopback interface or a desktop app, so its name is only a claim: the consent
page marks it as unreviewed and names where it sends the user, and a name that
claims a well-known client must be backed by that client's own sites.
"""

import logging
import re
import unicodedata
from typing import Literal, Optional
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import JSONResponse
from prisma.enums import APIKeyPermission
from pydantic import BaseModel, Field

from backend.api.external.v2.mcp_scopes import mcp_scopes
from backend.api.utils.client_ip import ClientIP
from backend.api.utils.rate_limit import RateLimiter
from backend.data.auth.oauth import (
    is_loopback_host,
    is_safe_oauth_redirect_uri,
    register_public_client,
)
from backend.util.settings import Settings
from backend.util.text_limits import (
    MAX_DESCRIPTION_LENGTH,
    MAX_LIST_ENTRIES,
    MAX_LONG_NAME_LENGTH,
    NameText,
    URLText,
)

logger = logging.getLogger(__name__)
settings = Settings()
router = APIRouter()

SUPPORTED_GRANT_TYPES = ("authorization_code", "refresh_token")
MAX_REDIRECT_URIS = 5
MAX_REDIRECT_URI_LENGTH = 2000
MAX_CLIENT_NAME_LENGTH = 100
DEFAULT_CLIENT_NAME = "Unnamed application"

# A name that claims a well-known client may only send users to that client's
# own sites or to an app on their device; one that claims us, to no site at
# all, since a self-registered app is never ours. Keys are matched against the
# name folded to lowercase ASCII: within it, or as a whole word when short.
_CLAIMED_NAMES: dict[str, tuple[str, tuple[str, ...]]] = {
    "autogpt": ("AutoGPT", ()),
    "otto": ("Otto", ()),
    "claude": ("Claude", ("claude.ai", "claude.com", "anthropic.com")),
    "anthropic": ("Anthropic", ("claude.ai", "claude.com", "anthropic.com")),
    "chatgpt": ("ChatGPT", ("chatgpt.com", "openai.com")),
    "openai": ("OpenAI", ("chatgpt.com", "openai.com")),
}

# Per caller, then across everyone, so a spread of addresses is bounded too.
_per_ip_limiter = RateLimiter("oauth:register:ip", max_requests=10, window_seconds=3600)
_overall_limiter = RateLimiter("oauth:register", max_requests=500, window_seconds=3600)


class ClientRegistrationRequest(BaseModel):
    """The client metadata a client registers with (RFC 7591 §2).

    Members this server doesn't use, such as `logo_uri`, are ignored.
    """

    redirect_uris: list[URLText] = Field(max_length=MAX_LIST_ENTRIES)
    token_endpoint_auth_method: NameText = "none"
    grant_types: list[NameText] = Field(
        default=list(SUPPORTED_GRANT_TYPES), max_length=MAX_LIST_ENTRIES
    )
    response_types: list[NameText] = Field(
        default=["code"], max_length=MAX_LIST_ENTRIES
    )
    # Looser than MAX_CLIENT_NAME_LENGTH, so the policy answers RFC 7591's 400.
    client_name: Optional[str] = Field(default=None, max_length=MAX_LONG_NAME_LENGTH)
    scope: Optional[str] = Field(
        default=None,
        max_length=MAX_DESCRIPTION_LENGTH,
        description="Space-separated; every MCP server permission if omitted",
    )


class ClientRegistrationResponse(BaseModel):
    """The client as registered (RFC 7591 §3.2.1). It has no secret."""

    client_id: str
    client_id_issued_at: int
    client_name: str
    redirect_uris: list[str]
    grant_types: list[str]
    response_types: list[str] = ["code"]
    token_endpoint_auth_method: Literal["none"] = "none"
    scope: str


class ClientRegistrationError(BaseModel):
    """RFC 7591 §3.2.2."""

    error: Literal["invalid_redirect_uri", "invalid_client_metadata"]
    error_description: str


@router.post(
    "/register",
    status_code=status.HTTP_201_CREATED,
    response_model=ClientRegistrationResponse,
    responses={
        400: {"model": ClientRegistrationError},
        404: {"description": "Dynamic client registration is not enabled"},
        429: {"description": "Too many registrations"},
        503: {"description": "Registrations can't be counted right now"},
    },
)
async def register_client(
    metadata: ClientRegistrationRequest, ip: ClientIP
) -> ClientRegistrationResponse | JSONResponse:
    """Register a public OAuth client (RFC 7591), as MCP clients do to sign in."""
    if not registration_enabled():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dynamic client registration is not enabled",
        )
    # Each registration leaves a row behind, so an uncounted one is refused
    # rather than let through as the limiter does elsewhere. A refused request
    # counts too: a valid one is as easy to send, so counting only those
    # wouldn't bound a caller any better (docs/platform/rate-limits.md).
    if (
        await _per_ip_limiter.check(ip) is None
        or await _overall_limiter.check("all") is None
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Registration is unavailable right now. Try again shortly.",
        )

    if problem := registration_problem(metadata):
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST, content=problem.model_dump()
        )

    scopes = [APIKeyPermission(s) for s in _requested_scopes(metadata.scope)]
    app = await register_public_client(
        name=(metadata.client_name or "").strip() or DEFAULT_CLIENT_NAME,
        redirect_uris=metadata.redirect_uris,
        grant_types=metadata.grant_types,
        scopes=scopes,
    )
    logger.info(f"OAuth client {app.client_id} registered itself")
    return ClientRegistrationResponse(
        client_id=app.client_id,
        client_id_issued_at=int(app.created_at.timestamp()),
        client_name=app.name,
        redirect_uris=app.redirect_uris,
        grant_types=app.grant_types,
        scope=" ".join(s.value for s in scopes),
    )


def registration_enabled() -> bool:
    """The one reader of the setting, so a test that patches it reaches both
    the endpoint and the metadata that advertises it."""
    return settings.config.oauth_dynamic_client_registration


def registration_problem(
    metadata: ClientRegistrationRequest,
) -> Optional[ClientRegistrationError]:
    """Why this metadata can't be registered, or None if it can."""
    if not 1 <= len(metadata.redirect_uris) <= MAX_REDIRECT_URIS:
        return _invalid_redirect(f"Register 1 to {MAX_REDIRECT_URIS} redirect URIs")
    for uri in metadata.redirect_uris:
        if reason := redirect_problem(uri):
            return _invalid_redirect(f"{uri} can't be a redirect URI: {reason}")
    if metadata.token_endpoint_auth_method != "none":
        return _invalid_metadata(
            "Only public clients can register: token_endpoint_auth_method must be "
            "none"
        )
    if "authorization_code" not in metadata.grant_types or not set(
        metadata.grant_types
    ) <= set(SUPPORTED_GRANT_TYPES):
        return _invalid_metadata(
            "grant_types must include authorization_code and may add refresh_token"
        )
    if metadata.response_types != ["code"]:
        return _invalid_metadata('response_types must be ["code"]')
    if len(metadata.client_name or "") > MAX_CLIENT_NAME_LENGTH:
        return _invalid_metadata(
            f"client_name is longer than {MAX_CLIENT_NAME_LENGTH} characters"
        )
    if claimed := unbacked_claim(metadata.client_name or "", metadata.redirect_uris):
        return _invalid_metadata(
            f"client_name claims to be {claimed}, but a redirect URI sends users "
            f"to a site that isn't {claimed}'s"
        )
    registrable = set(mcp_scopes())
    if outside := [
        s for s in _requested_scopes(metadata.scope) if s not in registrable
    ]:
        return _invalid_metadata(
            f"Not a permission the MCP server uses: {', '.join(outside)}"
        )
    return None


def redirect_host_blocked(redirect_uri: str) -> bool:
    """Whether `OAUTH_BLOCKED_CLIENT_HOSTS` lists the URI's host or a domain
    it's under."""
    try:
        host = (urlsplit(redirect_uri).hostname or "").lower()
    except ValueError:
        return False
    for entry in settings.config.oauth_blocked_client_hosts:
        blocked = entry.strip().lower().removeprefix("*.").strip(".")
        if blocked and on_domain(host, (blocked,)):
            return True
    return False


def redirect_problem(uri: str) -> Optional[str]:
    """Why a client that registered or described itself can't send users to
    this URI, or None."""
    if len(uri) > MAX_REDIRECT_URI_LENGTH or not is_safe_oauth_redirect_uri(uri):
        return "use an https URL, http on localhost, or a desktop app's link"
    if redirect_host_blocked(uri):
        return "its host is blocked"
    parts = urlsplit(uri)
    if parts.scheme == "https" and (parts.hostname or "").lower() in _own_hosts():
        return "it's on this platform's own site"
    return None


def _own_hosts() -> set[str]:
    """The platform's sites, which a self-registered client never redirects to:
    a redirect onward from one of their pages would carry the code with it. A
    local install's localhost is the user's own computer, so it isn't one."""
    urls = (settings.config.frontend_base_url, settings.config.platform_base_url)
    hosts = {(urlsplit(url).hostname or "").lower() for url in urls}
    return {host for host in hosts if host and not is_loopback_host(host)}


def unbacked_claim(name: str, redirect_uris: list[str]) -> Optional[str]:
    """The name the client claims to be, if a site it redirects to isn't that
    name's. Redirects to an app on the user's device back any name."""
    claims = _claimed_names(name)
    sites = {
        (parts.hostname or "").lower()
        for parts in map(urlsplit, redirect_uris)
        if parts.scheme == "https"
    }
    if not claims or not sites:
        return None
    if any(
        domains and all(on_domain(site, domains) for site in sites)
        for _, domains in (_CLAIMED_NAMES[claim] for claim in claims)
    ):
        return None
    return _CLAIMED_NAMES[claims[0]][0]


def _claimed_names(name: str) -> list[str]:
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    words = re.findall(r"[a-z0-9]+", folded.lower())
    joined = "".join(words)
    return [
        key
        for key in _CLAIMED_NAMES
        if (key in words if len(key) <= 4 else key in joined)
    ]


def on_domain(host: str, domains: tuple[str, ...]) -> bool:
    return any(host == domain or host.endswith(f".{domain}") for domain in domains)


def _requested_scopes(scope: Optional[str]) -> list[str]:
    return list(dict.fromkeys((scope or "").split())) or mcp_scopes()


def _invalid_redirect(description: str) -> ClientRegistrationError:
    return ClientRegistrationError(
        error="invalid_redirect_uri", error_description=description
    )


def _invalid_metadata(description: str) -> ClientRegistrationError:
    return ClientRegistrationError(
        error="invalid_client_metadata", error_description=description
    )
