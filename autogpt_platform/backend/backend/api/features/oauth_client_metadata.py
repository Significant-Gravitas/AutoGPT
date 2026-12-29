"""Client ID Metadata Documents (CIMD), on unless the instance turns them off.

An MCP client with no prior relationship to this server can use an https URL
as its client ID. The JSON document at that URL names the client and lists its
redirect URIs (draft-ietf-oauth-client-id-metadata-document, which MCP's
2025-11-25 authorization spec prefers to registration). Claude, ChatGPT and
Claude Code use one when a server offers it. The URL's host is an identity the
consent page can show, and only the document's redirect URIs are accepted, so
nobody else can claim the client and have its code sent to them. Such a client
is public and gets only the MCP server's permissions, like one that registered
itself, and its row follows the document each time it's fetched.
"""

import asyncio
import logging
import re
from typing import Optional
from urllib.parse import unquote, urlsplit

from fastapi import HTTPException, status
from prisma.enums import APIKeyPermission
from pydantic import BaseModel, Field, ValidationError

from backend.api.external.v2.mcp_scopes import mcp_scopes
from backend.api.features.local_executor.oauth_app import is_local_pc_app
from backend.api.features.oauth_client_metadata_cache import (
    mark_fresh,
    recent_refusal,
    remember_refusal,
    still_fresh,
)
from backend.api.features.oauth_client_policy import (
    on_domain,
    redirect_host_blocked,
    redirect_problem,
    unbacked_claim,
    verified_callback_client,
)
from backend.api.features.oauth_registration import (
    MAX_CLIENT_NAME_LENGTH,
    SUPPORTED_GRANT_TYPES,
    registration_enabled,
)
from backend.api.utils.rate_limit import RateLimiter
from backend.data.auth.oauth import (
    OAuthApplicationInfo,
    get_oauth_application,
    is_canonical_host,
    save_metadata_document_client,
)
from backend.util.request import Requests, UnresolvableHostError
from backend.util.settings import Settings
from backend.util.text_limits import MAX_URL_LENGTH, NameText, URLText

logger = logging.getLogger(__name__)
settings = Settings()

FETCH_TIMEOUT_SECONDS = 5
MAX_DOCUMENT_BYTES = 10_000
MAX_DOCUMENT_REDIRECT_URIS = 20
# A fetched document is reused for its Cache-Control max-age, held to these
# bounds so that a client can't make every sign-in fetch it again.
MIN_CACHE_SECONDS = 300
# How long a new client's host that's down is remembered, so its retries
# don't each count against the new-client limits and wait on the host.
UNREACHABLE_SECONDS = 60
MAX_CACHE_SECONDS = 86_400

# Per user, then across everyone: a client ID no row has yet costs a fetch from
# its host and can leave a row behind, as a registration does. One on a
# verified host counts only against its user (see _count_new_client).
_per_user_limiter = RateLimiter("oauth:cimd:user", max_requests=10, window_seconds=3600)
_overall_limiter = RateLimiter("oauth:cimd", max_requests=500, window_seconds=3600)


class ClientMetadataError(ValueError):
    """A client ID's metadata document can't be fetched or used."""


class DocumentUnreachable(ClientMetadataError):
    """The document's host didn't answer, or failed, so a stored copy may
    stand in."""


class ClientMetadataDocument(BaseModel):
    """The members of a Client ID Metadata Document this server uses."""

    client_id: URLText
    # Any length: one too long to show gives way to the host, and the
    # document's size limit bounds it.
    client_name: Optional[str] = None
    redirect_uris: list[URLText] = Field(
        min_length=1, max_length=MAX_DOCUMENT_REDIRECT_URIS
    )
    grant_types: list[NameText] = Field(default=["authorization_code"], max_length=10)
    response_types: list[NameText] = Field(default=["code"], max_length=10)
    # The method the client prefers, and every method it can use (MCP
    # SEP-3149). It picks one this server advertises.
    token_endpoint_auth_method: NameText = "none"
    token_endpoint_auth_methods_supported: list[NameText] = Field(
        default=[], max_length=10
    )


def metadata_documents_enabled() -> bool:
    """The one reader of the setting, so a test that patches it reaches the
    metadata that advertises it and every check."""
    return settings.config.oauth_client_id_metadata_documents


def is_metadata_document_client_id(client_id: str) -> bool:
    """Whether a client ID is a metadata document's URL: https, with a host
    spelled the way a browser reaches it, in lowercase, and a path, and no
    fragment, credentials or dot segments."""
    # The fetch, like a browser, reads a backslash as a slash, and urlsplit
    # doesn't, so the host every check sees could differ from the one fetched.
    if len(client_id) > MAX_URL_LENGTH or any(
        char.isspace() or char == "\\" or not char.isprintable() for char in client_id
    ):
        return False
    try:
        parts = urlsplit(client_id)
        host = parts.hostname
    except ValueError:
        return False
    # The fetch decodes %2e and then resolves dot segments, so they're
    # read as it reads them: otherwise the URL fetched isn't the ID.
    segments = [unquote(segment) for segment in parts.path.split("/")]
    return (
        parts.scheme == "https"
        and bool(host)
        and is_canonical_host(host or "")
        # urlsplit hands back the scheme and host lowercased. The ID is the
        # client's identity, so as written they must already be: in another
        # casing, the same document would be another client.
        and client_id.startswith(f"https://{parts.netloc.lower()}")
        and parts.path not in ("", "/")
        and not parts.fragment
        and parts.username is None
        and parts.password is None
        and "." not in segments
        and ".." not in segments
    )


def client_host(app: OAuthApplicationInfo) -> Optional[str]:
    """The host a metadata-document client's ID is on, which identifies it. An
    app with an owner isn't identified by a document, whatever its ID."""
    if app.owner_id is not None or not is_metadata_document_client_id(app.client_id):
        return None
    return _host_of(app.client_id)


def is_verified_client_host(host: str) -> bool:
    verified = settings.config.oauth_verified_client_hosts
    return on_domain(host, tuple(h.strip().lower() for h in verified if h.strip()))


def is_verified_client_id(client_id: str) -> bool:
    """Whether a metadata document's URL is a verified client's: listed
    exactly, or on a host that is. Plain equality is enough because startup
    refuses any entry not written as a client sends it."""
    return client_id in settings.config.oauth_verified_client_ids or (
        is_verified_client_host(_host_of(client_id) or "")
    )


class ShownIdentity(BaseModel):
    """How the consent page names an app."""

    name: str
    host: Optional[str]
    verified: bool


def shown_identity(
    app: OAuthApplicationInfo, redirect_uri: Optional[str]
) -> ShownIdentity:
    """A metadata-document client by its document's host. One that registered
    itself with only a verified client's callbacks by that client's own name,
    never the registrant's, and the host of the callback the sign-in uses: its
    codes reach nobody else. Read from the settings each time, so a client
    taken off the list stops being vouched for at once."""
    if host := client_host(app):
        return ShownIdentity(
            name=app.name, host=host, verified=is_verified_client_id(app.client_id)
        )
    if is_self_registered(app) and (
        verified_client := verified_callback_client(app.redirect_uris)
    ):
        callback = (
            redirect_uri if redirect_uri in app.redirect_uris else app.redirect_uris[0]
        )
        return ShownIdentity(
            name=verified_client, host=_host_of(callback), verified=True
        )
    return ShownIdentity(name=app.name, host=None, verified=False)


def is_self_registered(app: OAuthApplicationInfo) -> bool:
    """Whether the app registered itself or is described by a metadata
    document, so nobody reviewed it: an app with no owner, except this
    deployment's own Local PC app, which an install registers before any
    account exists. That app is known by its stored client ID being the one the
    settings name. No registrant chooses that ID: a registration is given a
    generated one, and an ID that is a document's URL stays the document's,
    whatever the settings say."""
    if app.owner_id is not None:
        return False
    return is_metadata_document_client_id(app.client_id) or not is_local_pc_app(
        app.client_id
    )


def open_client_refusal(app: OAuthApplicationInfo) -> Optional[str]:
    """Why the server won't sign in this app, or None. An app that registered
    or described itself stops with the setting that admits its kind."""
    if not is_self_registered(app):
        return None
    if is_metadata_document_client_id(app.client_id):
        if metadata_documents_enabled():
            return None
        return "this server doesn't accept clients identified by a metadata document"
    if registration_enabled():
        return None
    return "this server no longer accepts self-registered applications"


async def find_metadata_document_client(
    client_id: str, user_id: str
) -> Optional[OAuthApplicationInfo]:
    """The app a URL client ID names: the one registered under it if there is
    one, else the client its metadata document describes, fetched again once
    the copy in use is stale. A client ID no row has yet counts against the
    signed-in user. Raises ClientMetadataError when the document can't be
    fetched or used."""
    app = await get_oauth_application(client_id)
    if not metadata_documents_enabled() or (app and app.owner_id is not None):
        return app
    if redirect_host_blocked(client_id):
        raise ClientMetadataError("the client's host is blocked")
    # A refusal comes first: two lookups at once can leave one, and a stored
    # copy marked fresh by the other while the host was down.
    if refusal := await recent_refusal(client_id):
        raise ClientMetadataError(refusal)
    if app and await still_fresh(client_id):
        return app
    if not app:
        await _count_new_client(user_id, client_id)
    try:
        document, max_age = await _fetch_usable(client_id)
    except DocumentUnreachable as e:
        if not app:
            # Nothing can stand in for a new client, so its retries get this
            # answer for a minute without a count or a fetch.
            await remember_refusal(client_id, str(e), UNREACHABLE_SECONDS)
            raise
        # The copy in use stands in while the host is down, for a while, so
        # each sign-in doesn't wait on the host again.
        logger.warning(f"Using the stored metadata document of {client_id}: {e}")
        await mark_fresh(client_id, MIN_CACHE_SECONDS)
        return app
    app = await save_metadata_document_client(
        client_id=client_id,
        name=_name(document, client_id),
        redirect_uris=document.redirect_uris,
        # Only grant types the token endpoint supports are stored.
        grant_types=[g for g in SUPPORTED_GRANT_TYPES if g in document.grant_types],
        scopes=[APIKeyPermission(s) for s in mcp_scopes()],
    )
    await mark_fresh(client_id, max_age)
    logger.info(f"OAuth client {client_id} identified by its metadata document")
    return app


async def _fetch_usable(client_id: str) -> tuple[ClientMetadataDocument, int]:
    """The document, checked, and how long to reuse it. A refusal stands for
    a while, so a document that breaks the rules, or a host that refuses it,
    isn't fetched again for each request; a host that's down isn't a refusal."""
    try:
        document, max_age = await _fetch(client_id)
        if problem := _document_problem(document, client_id):
            raise ClientMetadataError(problem)
    except DocumentUnreachable:
        raise
    except ClientMetadataError as e:
        await remember_refusal(client_id, str(e), MIN_CACHE_SECONDS)
        raise
    return document, max_age


async def _count_new_client(user_id: str, client_id: str) -> None:
    """Count a client ID no row has yet, against the user and against everyone.
    A verified one counts only against the user: only its publisher can put a
    document there, so the shared limit isn't needed to bound the rows its
    clients leave, and accounts working together can't use it up to keep a
    verified client out. As with registration, one that can't be counted is
    refused; past a limit, the limiter answers 429."""
    verified = is_verified_client_id(client_id)
    if await _per_user_limiter.check(user_id) is None or (
        not verified and await _overall_limiter.check("all") is None
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="New clients can't be accepted right now. Try again shortly.",
        )


async def _fetch(client_id: str) -> tuple[ClientMetadataDocument, int]:
    """The document at the client ID, and how long to reuse it."""
    # No host is trusted, not even the operator's TRUSTED_ENDPOINTS: this URL
    # comes from whoever starts a sign-in. Redirects aren't followed, as the
    # document must be at the URL it names.
    requests = Requests(
        trusted_origins=[],
        raise_for_status=False,
        retry_max_attempts=1,
        # Above the cut below, so a long body is cut rather than refused
        # and an error page of any length still shows its status.
        max_response_bytes=MAX_DOCUMENT_BYTES + 1,
    )
    try:
        # Requests' own timeout starts after it has looked the host up, so this
        # one bounds the lookup too.
        async with asyncio.timeout(FETCH_TIMEOUT_SECONDS):
            response = await requests.get(
                client_id,
                allow_redirects=False,
                timeout=FETCH_TIMEOUT_SECONDS,
                headers={"Accept": "application/json"},
                max_body_bytes=MAX_DOCUMENT_BYTES,
            )
    except UnresolvableHostError as e:
        # A name that doesn't resolve is the host's failure, like a timeout. It
        # reads as a refusal does: which names exist on our network isn't for
        # whoever starts a sign-in.
        raise DocumentUnreachable(
            "the client's metadata document couldn't be fetched"
        ) from e
    except ValueError as e:
        # Refused before or while reading: a private address, or too large.
        raise ClientMetadataError(
            "the client's metadata document couldn't be fetched"
        ) from e
    except Exception as e:
        raise DocumentUnreachable(
            "the client's metadata document couldn't be reached"
        ) from e
    # A timeout or a rate limit is the host being unavailable too, not a
    # refusal that every user of the client would then share. So is a 401 or
    # 403, which is more often a firewall turning this server's address away
    # than the client withdrawing its document.
    if response.status >= 500 or response.status in (401, 403, 408, 429):
        raise DocumentUnreachable(
            f"the client's metadata document answered HTTP {response.status}"
        )
    if response.status != 200:
        raise ClientMetadataError(
            f"the client's metadata document answered HTTP {response.status}"
        )
    if len(response.content) > MAX_DOCUMENT_BYTES:
        raise ClientMetadataError(
            f"the client's metadata document is larger than {MAX_DOCUMENT_BYTES} bytes"
        )
    try:
        document = ClientMetadataDocument.model_validate_json(response.content)
    except ValidationError as e:
        raise ClientMetadataError("the client's metadata document isn't valid") from e
    return document, _cache_seconds(response.headers.get("Cache-Control", ""))


def _document_problem(
    document: ClientMetadataDocument, client_id: str
) -> Optional[str]:
    """Why the document can't be used, or None."""
    if document.client_id != client_id:
        return "its client_id isn't the URL it was fetched from"
    # A client here has no secret, so it can sign in only with none: as its
    # preferred method, or as one it lists when it prefers a method this
    # server doesn't advertise.
    if "none" not in (
        document.token_endpoint_auth_method,
        *document.token_endpoint_auth_methods_supported,
    ):
        return (
            "only public clients can use one: none must be its "
            "token_endpoint_auth_method or in token_endpoint_auth_methods_supported"
        )
    if "authorization_code" not in document.grant_types:
        return "grant_types must include authorization_code"
    if document.response_types != ["code"]:
        return 'response_types must be ["code"]'
    for uri in document.redirect_uris:
        if reason := redirect_problem(uri):
            return f"{uri} can't be a redirect URI: {reason}"
    # The document's own host is the site a name it claims must be on. Only
    # a name the consent page shows can claim anything.
    if claimed := unbacked_claim(_shown_name(document) or "", [client_id]):
        return (
            f"its client_name claims to be {claimed}, but it isn't on {claimed}'s site"
        )
    return None


def _name(document: ClientMetadataDocument, client_id: str) -> str:
    """The client's name, or its host when the name is missing or too long."""
    return _shown_name(document) or _host_of(client_id) or client_id


def _shown_name(document: ClientMetadataDocument) -> Optional[str]:
    name = (document.client_name or "").strip()
    return name if 0 < len(name) <= MAX_CLIENT_NAME_LENGTH else None


def _host_of(url: str) -> Optional[str]:
    return (urlsplit(url).hostname or "").lower() or None


def _cache_seconds(cache_control: str) -> int:
    match = re.search(r"max-age=(\d{1,9})", cache_control)
    seconds = int(match.group(1)) if match else MIN_CACHE_SECONDS
    return max(MIN_CACHE_SECONDS, min(MAX_CACHE_SECONDS, seconds))
