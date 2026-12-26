"""
OAuth 2.0 Provider Data Layer

Handles management of OAuth applications, authorization codes,
access tokens, and refresh tokens.

Hashing strategy:
- Access tokens & Refresh tokens: SHA256 (deterministic, allows direct lookup by hash)
- Client secrets: Scrypt with salt (lookup by client_id, then verify with salt)
"""

import asyncio
import base64
import hashlib
import ipaddress
import logging
import re
import secrets
import uuid
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional
from urllib.parse import urlsplit, urlunsplit

from autogpt_libs.api_key.keysmith import APIKeySmith
from prisma import Prisma
from prisma.enums import APIKeyPermission as APIPermission
from prisma.errors import UniqueViolationError
from prisma.models import OAuthAccessToken as PrismaOAuthAccessToken
from prisma.models import OAuthApplication as PrismaOAuthApplication
from prisma.models import OAuthAuthorizationCode as PrismaOAuthAuthorizationCode
from prisma.models import OAuthRefreshToken as PrismaOAuthRefreshToken
from prisma.types import OAuthApplicationUpdateInput
from pydantic import BaseModel, Field, SecretStr

from backend.data.db import prisma, transaction
from backend.data.user import is_user_banned

from .base import APIAuthorizationInfo

logger = logging.getLogger(__name__)
keysmith = APIKeySmith()  # Only used for client secret hashing (Scrypt)

# A Scrypt check of a client secret costs about 30 ms of CPU and 16 MiB of
# memory. The checks get a pool of their own, so a burst of them queues here
# rather than taking the threads asyncio.to_thread hands to everything else,
# API-key checks included. Four threads use at most four cores and 64 MiB at
# once, and still get through about 130 checks a second.
CLIENT_SECRET_CHECK_THREADS = 4
_client_secret_checks = ThreadPoolExecutor(
    max_workers=CLIENT_SECRET_CHECK_THREADS, thread_name_prefix="oauth-secret"
)


def _generate_token() -> str:
    """Generate a cryptographically secure random token."""
    return secrets.token_urlsafe(32)


def _hash_token(token: str) -> str:
    """Hash a token using SHA256 (deterministic, for direct lookup)."""
    return hashlib.sha256(token.encode()).hexdigest()


# Token TTLs
AUTHORIZATION_CODE_TTL = timedelta(minutes=10)
ACCESS_TOKEN_TTL = timedelta(hours=1)
REFRESH_TOKEN_TTL = timedelta(days=30)
# A client that registered itself is deleted after this long without an
# authorization or a token issued to it.
IDLE_REGISTERED_CLIENT_TTL = timedelta(days=30)
# How stale a self-registered client's recorded last use may get. Only the
# cleanup above reads it, and it counts in days: a stamp up to an hour old
# moves a deletion by at most an hour, and a client's row is written at most
# once an hour, however many people sign in through it.
REGISTERED_CLIENT_USE_RESOLUTION = timedelta(hours=1)

ACCESS_TOKEN_PREFIX = "agpt_xt_"
REFRESH_TOKEN_PREFIX = "agpt_rt_"
_PKCE_VERIFIER_RE = re.compile(r"^[A-Za-z0-9\-._~]{43,128}$")


def is_access_token(credential: str) -> bool:
    """Whether a credential is in the OAuth access-token format.

    Such a value is only ever looked up as a token, never tried as an API key:
    a key issued before `APIKeySmith` reserved the prefix can start the same
    way, and trying every forged token as a key would cost a Scrypt hash each.
    """
    return credential.startswith(ACCESS_TOKEN_PREFIX)


# ============================================================================
# Exception Classes
# ============================================================================


class OAuthError(Exception):
    """Base OAuth error"""

    pass


class InvalidClientError(OAuthError):
    """Invalid client_id or client_secret"""

    pass


class InvalidGrantError(OAuthError):
    """Invalid or expired authorization code/refresh token"""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"Invalid grant: {reason}")


class RefreshTokenFamilyRevokedError(InvalidGrantError):
    """Refresh-token replay that requires live session revocation."""

    def __init__(self, reason: str, user_id: str, application_id: str):
        self.user_id = user_id
        self.application_id = application_id
        super().__init__(reason)


class InvalidTokenError(OAuthError):
    """Invalid, expired, or revoked token"""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"Invalid token: {reason}")


# ============================================================================
# Data Models
# ============================================================================


class OAuthApplicationInfo(BaseModel):
    """OAuth application information (without client secret hash)"""

    id: str
    name: str
    description: Optional[str] = None
    logo_url: Optional[str] = None
    client_id: str
    redirect_uris: list[str]
    grant_types: list[str]
    scopes: list[APIPermission]
    owner_id: Optional[str] = Field(
        description="None for a client that registered itself"
    )
    is_active: bool
    # Public clients (PKCE-only desktop / mobile / SPA apps) skip the
    # client_secret check. See `validate_client_credentials` for the
    # security-critical short-circuit and the OAuthApplication.isPublic
    # comment in schema.prisma for context.
    is_public: bool = False
    created_at: datetime
    updated_at: datetime
    organization_id: Optional[str] = None
    team_id_restriction: Optional[str] = None

    @staticmethod
    def from_db(app: PrismaOAuthApplication):
        return OAuthApplicationInfo(
            id=app.id,
            name=app.name,
            description=app.description,
            logo_url=app.logoUrl,
            client_id=app.clientId,
            redirect_uris=app.redirectUris,
            grant_types=app.grantTypes,
            scopes=[APIPermission(s) for s in app.scopes],
            owner_id=app.ownerId,
            is_active=app.isActive,
            is_public=app.isPublic,
            created_at=app.createdAt,
            updated_at=app.updatedAt,
            organization_id=app.organizationId,
            team_id_restriction=app.teamIdRestriction,
        )


class OAuthApplicationInfoWithSecret(OAuthApplicationInfo):
    """OAuth application with client secret hash (for validation)"""

    client_secret_hash: Optional[str]
    client_secret_salt: Optional[str]

    @staticmethod
    def from_db(app: PrismaOAuthApplication):
        return OAuthApplicationInfoWithSecret(
            **OAuthApplicationInfo.from_db(app).model_dump(),
            client_secret_hash=app.clientSecret,
            client_secret_salt=app.clientSecretSalt,
        )

    def verify_secret(self, plaintext_secret: str) -> bool:
        """Verify a plaintext client secret against the stored hash"""
        if self.client_secret_hash is None:
            return False
        # Use keysmith.verify_key() with stored salt
        return keysmith.verify_key(
            plaintext_secret, self.client_secret_hash, self.client_secret_salt
        )


class OAuthAuthorizationCodeInfo(BaseModel):
    """Authorization code information"""

    id: str
    code: str
    created_at: datetime
    expires_at: datetime
    application_id: str
    user_id: str
    scopes: list[APIPermission]
    redirect_uri: str
    code_challenge: Optional[str] = None
    code_challenge_method: Optional[str] = None
    used_at: Optional[datetime] = None

    @staticmethod
    def from_db(code: PrismaOAuthAuthorizationCode):
        return OAuthAuthorizationCodeInfo(
            id=code.id,
            code=code.code,
            created_at=code.createdAt,
            expires_at=code.expiresAt,
            application_id=code.applicationId,
            user_id=code.userId,
            scopes=[APIPermission(s) for s in code.scopes],
            redirect_uri=code.redirectUri,
            code_challenge=code.codeChallenge,
            code_challenge_method=code.codeChallengeMethod,
            used_at=code.usedAt,
        )


class OAuthAccessTokenInfo(APIAuthorizationInfo):
    """Access token information"""

    id: str
    expires_at: datetime  # type: ignore
    application_id: str
    refresh_family_id: Optional[str] = None

    type: Literal["oauth"] = "oauth"  # type: ignore

    @staticmethod
    def from_db(token: PrismaOAuthAccessToken):
        return OAuthAccessTokenInfo(
            id=token.id,
            user_id=token.userId,
            scopes=[APIPermission(s) for s in token.scopes],
            created_at=token.createdAt,
            expires_at=token.expiresAt,
            last_used_at=None,
            revoked_at=token.revokedAt,
            application_id=token.applicationId,
            refresh_family_id=token.refreshFamilyId,
        )


class OAuthAccessToken(OAuthAccessTokenInfo):
    """Access token with plaintext token included (sensitive)"""

    token: SecretStr = Field(description="Plaintext token (sensitive)")

    @staticmethod
    def from_db(token: PrismaOAuthAccessToken, plaintext_token: str):  # type: ignore
        return OAuthAccessToken(
            **OAuthAccessTokenInfo.from_db(token).model_dump(),
            token=SecretStr(plaintext_token),
        )


class OAuthRefreshTokenInfo(BaseModel):
    """Refresh token information"""

    id: str
    user_id: str
    scopes: list[APIPermission]
    created_at: datetime
    expires_at: datetime
    application_id: str
    revoked_at: Optional[datetime] = None
    family_id: str
    family_revoked_at: Optional[datetime] = None

    @staticmethod
    def from_db(token: PrismaOAuthRefreshToken):
        return OAuthRefreshTokenInfo(
            id=token.id,
            user_id=token.userId,
            scopes=[APIPermission(s) for s in token.scopes],
            created_at=token.createdAt,
            expires_at=token.expiresAt,
            application_id=token.applicationId,
            revoked_at=token.revokedAt,
            family_id=token.familyId,
            family_revoked_at=token.familyRevokedAt,
        )


class OAuthRefreshToken(OAuthRefreshTokenInfo):
    """Refresh token with plaintext token included (sensitive)"""

    token: SecretStr = Field(description="Plaintext token (sensitive)")

    @staticmethod
    def from_db(token: PrismaOAuthRefreshToken, plaintext_token: str):  # type: ignore
        return OAuthRefreshToken(
            **OAuthRefreshTokenInfo.from_db(token).model_dump(),
            token=SecretStr(plaintext_token),
        )


class TokenIntrospectionResult(BaseModel):
    """Result of token introspection (RFC 7662)"""

    active: bool
    scopes: Optional[list[str]] = None
    client_id: Optional[str] = None
    user_id: Optional[str] = None
    exp: Optional[int] = None  # Unix timestamp
    token_type: Optional[Literal["access_token", "refresh_token"]] = None


# ============================================================================
# OAuth Application Management
# ============================================================================


async def get_oauth_application(client_id: str) -> Optional[OAuthApplicationInfo]:
    """Get OAuth application by client ID (without secret)"""
    app = await PrismaOAuthApplication.prisma().find_unique(
        where={"clientId": client_id}
    )
    if not app:
        return None
    return OAuthApplicationInfo.from_db(app)


async def get_oauth_application_with_secret(
    client_id: str,
) -> Optional[OAuthApplicationInfoWithSecret]:
    """Get OAuth application by client ID (with secret hash for validation)"""
    app = await PrismaOAuthApplication.prisma().find_unique(
        where={"clientId": client_id}
    )
    if not app:
        return None
    return OAuthApplicationInfoWithSecret.from_db(app)


async def validate_client_credentials(
    client_id: str,
    client_secret: str,
    *,
    code_verifier: str | None = None,
    allow_public_without_secret: bool = False,
) -> OAuthApplicationInfo:
    """
    Validate client credentials and return application info.

    Confidential clients (the default) require a valid `client_secret`.
    Public clients (`isPublic=true` on the OAuthApplication row) skip the
    secret check **iff** a PKCE `code_verifier` is supplied — PKCE is the
    only legitimate credential for a public client per RFC 7636 / RFC 8252.
    Public clients without a code verifier are rejected unless
    ``allow_public_without_secret`` is set for a grant that carries its own
    bearer credential, such as a refresh token. The caller must still bind
    that credential to the returned application before minting tokens.

    Raises:
        InvalidClientError: If client_id is invalid, app is inactive, or
            the appropriate credential check (secret for confidential,
            code_verifier presence for public) fails.
    """
    app = await get_oauth_application_with_secret(client_id)
    if not app:
        raise InvalidClientError("Invalid client_id")

    if not app.is_active:
        raise InvalidClientError("Application is not active")

    if app.is_public:
        # Public client: PKCE is the credential. The actual PKCE
        # challenge/verifier check happens later in
        # `consume_authorization_code` (it has the stored code_challenge);
        # here we just refuse to mint a token without ANY credential at
        # all. Confidential clients still get the secret check below.
        if not allow_public_without_secret and (
            code_verifier is None or _PKCE_VERIFIER_RE.fullmatch(code_verifier) is None
        ):
            raise InvalidClientError(
                "Public client requires a valid RFC 7636 PKCE code_verifier; "
                "client_secret is not accepted for public clients"
            )
    else:
        # Confidential client: verify the secret. On the event loop, a
        # Scrypt check would stall every other request the worker is serving.
        secret_matches = await asyncio.get_running_loop().run_in_executor(
            _client_secret_checks, app.verify_secret, client_secret
        )
        if not secret_matches:
            raise InvalidClientError("Invalid client_secret")

    # Return without secret hash
    return OAuthApplicationInfo(
        **app.model_dump(exclude={"client_secret_hash", "client_secret_salt"})
    )


async def register_public_client(
    name: str,
    redirect_uris: list[str],
    grant_types: list[str],
    scopes: list[APIPermission],
) -> OAuthApplicationInfo:
    """Register a client that registered itself (RFC 7591): no owner, no secret."""
    app = await PrismaOAuthApplication.prisma().create(
        data={
            "id": str(uuid.uuid4()),
            "name": name,
            "clientId": f"agpt_client_{secrets.token_urlsafe(16)}",
            "redirectUris": redirect_uris,
            "grantTypes": grant_types,
            "scopes": scopes,
            "isPublic": True,
        }
    )
    return OAuthApplicationInfo.from_db(app)


async def save_metadata_document_client(
    client_id: str,
    name: str,
    redirect_uris: list[str],
    grant_types: list[str],
    scopes: list[APIPermission],
) -> OAuthApplicationInfo:
    """Store a client that identifies itself with a Client ID Metadata
    Document: its client ID is the document's URL, it has no owner and no
    secret, and its row follows the document each time it's fetched. An app
    with an owner under the same client ID, which an admin can register while
    the document is being fetched, is left as it is and returned."""
    updated = await PrismaOAuthApplication.prisma().update_many(
        where={"clientId": client_id, "ownerId": None},
        data={
            "name": name,
            "redirectUris": redirect_uris,
            "grantTypes": grant_types,
            "scopes": scopes,
        },
    )
    if not updated:
        try:
            await PrismaOAuthApplication.prisma().create(
                data={
                    "id": str(uuid.uuid4()),
                    "clientId": client_id,
                    "name": name,
                    "redirectUris": redirect_uris,
                    "grantTypes": grant_types,
                    "scopes": scopes,
                    "isPublic": True,
                }
            )
        except UniqueViolationError:
            pass  # Created meanwhile: an admin's app, or another fetch's row.
    app = await PrismaOAuthApplication.prisma().find_unique_or_raise(
        where={"clientId": client_id}
    )
    return OAuthApplicationInfo.from_db(app)


# An app's private-use scheme is a reverse domain name (RFC 8252 §7.1), so it
# carries a dot. These MCP clients use one without. Any other dotless scheme
# could be one the browser runs itself, and the consent page navigates to the
# redirect URI, so javascript: would run in its own origin; or it could be the
# operating system's (ms-msdt:, search-ms:).
APP_SCHEMES_WITHOUT_A_DOT = frozenset({"cursor"})
# A dotted scheme names its app after a domain the app's maker owns, so one
# under these makers' names belongs to the operating system: a Settings pane,
# the camera.
OS_SCHEME_PREFIXES = ("com.apple.", "x-apple.", "microsoft.", "windows.")
MAX_REDIRECT_URI_LENGTH = 2048


def is_safe_oauth_redirect_uri(redirect_uri: str) -> bool:
    """A redirect URI an app may register: https to any host, http on the
    loopback interface, or a desktop app's private-use scheme."""
    if not redirect_uri or len(redirect_uri) > MAX_REDIRECT_URI_LENGTH:
        return False
    if any(
        char.isspace() or char == "\\" or ord(char) < 32 or ord(char) == 127
        for char in redirect_uri
    ):
        return False

    try:
        parsed = urlsplit(redirect_uri)
        host = parsed.hostname
        parsed.port
    except ValueError:
        return False

    if parsed.fragment or parsed.username is not None or parsed.password is not None:
        return False
    if parsed.scheme in ("http", "https"):
        # Only here does a browser resolve the host, so only here must it be
        # spelled one way. An app's link may name any host it likes.
        if not host or not is_canonical_host(host):
            return False
        return parsed.scheme == "https" or is_loopback_host(host)
    return _is_app_scheme(parsed.scheme) and bool(parsed.netloc or parsed.path)


# Browsers keep an underscore as it is, so it's no other spelling of a host.
_LABEL = r"[a-z0-9_](?:[a-z0-9_-]{0,61}[a-z0-9_])?"
_CANONICAL_HOST = re.compile(rf"(?:{_LABEL}\.)*{_LABEL}")


def is_canonical_host(host: str) -> bool:
    """A host spelled the one way a browser reaches it: lowercase ASCII labels
    (an international name in its xn-- form), or an IP address as the browser
    writes it. Other spellings of the same host, percent-encoded, in Unicode,
    with a trailing dot, or an address such as 127.1 or 2130706433, would slip
    past checks that compare host names."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        # The URL Standard reads a host whose last label is a number as IPv4.
        if re.fullmatch(r"[0-9]+|0x[0-9a-f]*", host.rsplit(".", 1)[-1]):
            return False
        return bool(_CANONICAL_HOST.fullmatch(host))
    # An IPv4 address mapped into IPv6 is that IPv4 address by another name.
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        return False
    return str(address) == host


def is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_app_scheme(scheme: str) -> bool:
    if not re.fullmatch(r"[a-z][a-z0-9+.-]*", scheme):
        return False
    if scheme.startswith(OS_SCHEME_PREFIXES):
        return False
    return "." in scheme or scheme in APP_SCHEMES_WITHOUT_A_DOT


def validate_redirect_uri(app: OAuthApplicationInfo, redirect_uri: str) -> bool:
    """Validate that a redirect URI is safe and registered: exactly, or, for
    http on the loopback interface, on any port (RFC 8252 §7.3), as a native
    app listens wherever it can. Claude Code's metadata document lists its loopback
    redirects without one."""
    return is_safe_oauth_redirect_uri(redirect_uri) and is_registered_redirect_uri(
        app.redirect_uris, redirect_uri
    )


def is_registered_redirect_uri(registered: list[str], redirect_uri: str) -> bool:
    """Whether the URI is one of these: exactly, or, for http on the loopback
    interface, on any port."""
    if redirect_uri in registered:
        return True
    presented = _without_loopback_port(redirect_uri)
    return presented is not None and any(
        _without_loopback_port(uri) == presented for uri in registered
    )


def _without_loopback_port(uri: str) -> Optional[str]:
    """A loopback http URI with its port removed, else None."""
    try:
        parts = urlsplit(uri)
        host = parts.hostname
    except ValueError:
        return None
    if parts.scheme != "http" or not host or not is_loopback_host(host):
        return None
    netloc = f"[{host}]" if ":" in host else host
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, ""))


def validate_scopes(
    app: OAuthApplicationInfo, requested_scopes: list[APIPermission]
) -> bool:
    """Validate that all requested scopes are allowed for the application"""
    return all(scope in app.scopes for scope in requested_scopes)


# ============================================================================
# Authorization Code Flow
# ============================================================================


def _generate_authorization_code() -> str:
    """Generate a cryptographically secure authorization code"""
    # 32 bytes = 256 bits of entropy
    return secrets.token_urlsafe(32)


async def create_authorization_code(
    application_id: str,
    user_id: str,
    scopes: list[APIPermission],
    redirect_uri: str,
    code_challenge: Optional[str] = None,
    code_challenge_method: Optional[Literal["S256", "plain"]] = None,
) -> OAuthAuthorizationCodeInfo:
    """
    Create a new authorization code.
    Expires in 10 minutes and can only be used once.
    """
    code = _generate_authorization_code()
    now = datetime.now(timezone.utc)
    expires_at = now + AUTHORIZATION_CODE_TTL
    await _mark_registered_client_used(application_id, now)

    saved_code = await PrismaOAuthAuthorizationCode.prisma().create(
        data={
            "id": str(uuid.uuid4()),
            "code": code,
            "expiresAt": expires_at,
            "applicationId": application_id,
            "userId": user_id,
            "scopes": [s for s in scopes],
            "redirectUri": redirect_uri,
            "codeChallenge": code_challenge,
            "codeChallengeMethod": code_challenge_method,
        }
    )

    return OAuthAuthorizationCodeInfo.from_db(saved_code)


async def consume_authorization_code(
    code: str,
    application_id: str,
    redirect_uri: str,
    code_verifier: Optional[str] = None,
) -> tuple[str, list[APIPermission]]:
    """
    Consume an authorization code and return (user_id, scopes).

    This marks the code as used and validates:
    - Code exists and matches application
    - Code is not expired
    - Code has not been used
    - Redirect URI matches
    - PKCE code verifier matches (if code challenge was provided)

    Raises:
        InvalidGrantError: If code is invalid, expired, used, or PKCE fails
    """
    async with transaction() as tx:
        delegate = PrismaOAuthAuthorizationCode.prisma(tx)
        auth_code = await delegate.find_unique(where={"code": code})
        if not auth_code:
            raise InvalidGrantError("authorization code not found")

        if auth_code.applicationId != application_id:
            raise InvalidGrantError(
                "authorization code does not belong to this application"
            )
        if auth_code.usedAt is not None:
            raise InvalidGrantError(
                f"authorization code already used at {auth_code.usedAt}"
            )

        now = datetime.now(timezone.utc)
        if auth_code.expiresAt < now:
            raise InvalidGrantError("authorization code expired")
        if auth_code.redirectUri != redirect_uri:
            raise InvalidGrantError("redirect_uri mismatch")
        if auth_code.codeChallenge:
            if not code_verifier:
                raise InvalidGrantError("code_verifier required but not provided")
            if not _verify_pkce(
                code_verifier,
                auth_code.codeChallenge,
                auth_code.codeChallengeMethod,
            ):
                raise InvalidGrantError("PKCE verification failed")

        consumed = await delegate.update_many(
            where={
                "code": code,
                "applicationId": application_id,
                "redirectUri": redirect_uri,
                "usedAt": None,
                "expiresAt": {"gte": now},
            },
            data={"usedAt": now},
        )
        if consumed != 1:
            raise InvalidGrantError("authorization code already used or expired")
    # After the commit, so recording use neither holds the client's row in the
    # exchange's transaction nor can roll the exchange back.
    await _mark_registered_client_used(application_id, now)
    return auth_code.userId, [APIPermission(s) for s in auth_code.scopes]


async def confirm_code_still_granted(code: str, family_id: str) -> None:
    """Revoke the family minted for a code that a grant revoke deleted meanwhile.

    Raises:
        InvalidGrantError: If the code is gone
    """
    if await PrismaOAuthAuthorizationCode.prisma().find_unique(where={"code": code}):
        return
    await _revoke_refresh_family(family_id, datetime.now(timezone.utc))
    raise InvalidGrantError("authorization was revoked")


def _verify_pkce(
    code_verifier: str, code_challenge: str, code_challenge_method: Optional[str]
) -> bool:
    """
    Verify PKCE code verifier against code challenge.

    Supports:
    - S256: SHA256(code_verifier) == code_challenge
    - plain: code_verifier == code_challenge

    RFC 7636 verifiers and challenges are ASCII, so one that is not cannot
    match. It fails the check rather than the encoding or the comparison.
    """
    if not (code_verifier.isascii() and code_challenge.isascii()):
        return False
    if code_challenge_method == "S256":
        # Hash the verifier with SHA256 and base64url encode
        hashed = hashlib.sha256(code_verifier.encode("ascii")).digest()
        computed_challenge = (
            base64.urlsafe_b64encode(hashed).decode("ascii").rstrip("=")
        )
        return secrets.compare_digest(computed_challenge, code_challenge)
    elif code_challenge_method == "plain" or code_challenge_method is None:
        # Plain comparison
        return secrets.compare_digest(code_verifier, code_challenge)
    else:
        logger.warning(f"Unsupported code challenge method: {code_challenge_method}")
        return False


# ============================================================================
# Access Token Management
# ============================================================================


async def create_access_token(
    application_id: str,
    user_id: str,
    scopes: list[APIPermission],
    *,
    tx: Prisma | None = None,
    refresh_family_id: str | None = None,
) -> OAuthAccessToken:
    """
    Create a new access token.
    Returns OAuthAccessToken (with plaintext token).
    """
    plaintext_token = ACCESS_TOKEN_PREFIX + _generate_token()
    token_hash = _hash_token(plaintext_token)
    now = datetime.now(timezone.utc)
    expires_at = now + ACCESS_TOKEN_TTL

    delegate = (
        PrismaOAuthAccessToken.prisma(tx)
        if tx is not None
        else PrismaOAuthAccessToken.prisma()
    )
    saved_token = await delegate.create(
        data={
            "id": str(uuid.uuid4()),
            "token": token_hash,  # SHA256 hash for direct lookup
            "expiresAt": expires_at,
            "applicationId": application_id,
            "userId": user_id,
            "scopes": [s for s in scopes],
            "refreshFamilyId": refresh_family_id,
        }
    )

    return OAuthAccessToken.from_db(saved_token, plaintext_token=plaintext_token)


async def validate_access_token(
    token: str,
) -> tuple[OAuthAccessTokenInfo, OAuthApplicationInfo]:
    """
    Validate an access token and return token info.

    Raises:
        InvalidTokenError: If token is invalid, expired, or revoked
        InvalidClientError: If the client application is not marked as active
    """
    if not is_access_token(token):
        # Every access token carries the prefix, so this can't match one, and
        # an API's rate limits count only the bearers that cost a lookup.
        raise InvalidTokenError("access token not found")

    token_hash = _hash_token(token)

    # Direct lookup by hash
    access_token = await PrismaOAuthAccessToken.prisma().find_unique(
        where={"token": token_hash}, include={"Application": True}
    )

    if not access_token:
        raise InvalidTokenError("access token not found")

    if not access_token.Application:  # should be impossible
        raise InvalidClientError("Client application not found")

    if not access_token.Application.isActive:
        raise InvalidClientError("Client application is disabled")

    if access_token.revokedAt is not None:
        raise InvalidTokenError("access token has been revoked")

    if access_token.refreshFamilyId and await _is_refresh_family_revoked(
        access_token.refreshFamilyId
    ):
        raise InvalidTokenError("access token refresh family has been revoked")

    # Check expiration
    now = datetime.now(timezone.utc)
    if access_token.expiresAt < now:
        raise InvalidTokenError("access token expired")

    return (
        OAuthAccessTokenInfo.from_db(access_token),
        OAuthApplicationInfo.from_db(access_token.Application),
    )


async def revoke_access_token(
    token: str, application_id: str
) -> OAuthAccessTokenInfo | None:
    """
    Revoke an access token.

    Args:
        token: The plaintext access token to revoke
        application_id: The application ID making the revocation request.
            Only tokens belonging to this application will be revoked.

    Returns:
        OAuthAccessTokenInfo if the token belongs to the application, including
        when it had already been revoked, and None otherwise.

    Note:
        Always performs exactly 2 DB queries regardless of outcome to prevent
        timing side-channel attacks that could reveal token existence.
    """
    try:
        token_hash = _hash_token(token)

        # Use update_many to filter by both token and applicationId
        await PrismaOAuthAccessToken.prisma().update_many(
            where={
                "token": token_hash,
                "applicationId": application_id,
                "revokedAt": None,
            },
            data={"revokedAt": datetime.now(timezone.utc)},
        )

        # Always perform second query to ensure constant time
        result = await PrismaOAuthAccessToken.prisma().find_unique(
            where={"token": token_hash}
        )

        if not result or result.applicationId != application_id:
            return None

        return OAuthAccessTokenInfo.from_db(result)
    except Exception:
        logger.exception("Error revoking access token")
        raise


# ============================================================================
# Refresh Token Management
# ============================================================================


async def create_refresh_token(
    application_id: str,
    user_id: str,
    scopes: list[APIPermission],
    *,
    tx: Prisma | None = None,
    family_id: str | None = None,
) -> OAuthRefreshToken:
    """
    Create a new refresh token.
    Returns OAuthRefreshToken (with plaintext token).
    """
    plaintext_token = REFRESH_TOKEN_PREFIX + _generate_token()
    token_hash = _hash_token(plaintext_token)
    now = datetime.now(timezone.utc)
    expires_at = now + REFRESH_TOKEN_TTL

    delegate = (
        PrismaOAuthRefreshToken.prisma(tx)
        if tx is not None
        else PrismaOAuthRefreshToken.prisma()
    )
    saved_token = await delegate.create(
        data={
            "id": str(uuid.uuid4()),
            "token": token_hash,  # SHA256 hash for direct lookup
            "expiresAt": expires_at,
            "applicationId": application_id,
            "userId": user_id,
            "scopes": [s for s in scopes],
            "familyId": family_id or str(uuid.uuid4()),
        }
    )

    return OAuthRefreshToken.from_db(saved_token, plaintext_token=plaintext_token)


async def _is_refresh_family_revoked(family_id: str) -> bool:
    compromised_token = await PrismaOAuthRefreshToken.prisma().find_first(
        where={
            "familyId": family_id,
            "familyRevokedAt": {"not": None},
        }
    )
    return compromised_token is not None


async def _revoke_refresh_family(family_id: str, now: datetime) -> None:
    await PrismaOAuthRefreshToken.prisma().update_many(
        where={"familyId": family_id},
        data={"revokedAt": now, "familyRevokedAt": now},
    )
    await PrismaOAuthAccessToken.prisma().update_many(
        where={"refreshFamilyId": family_id, "revokedAt": None},
        data={"revokedAt": now},
    )


async def refresh_tokens(
    refresh_token: str,
    application_id: str,
    grantable: Optional[Collection[str]] = None,
) -> tuple[OAuthAccessToken, OAuthRefreshToken]:
    """
    Use a refresh token to create new access and refresh tokens.
    Returns (new_access_token, new_refresh_token) both with plaintext tokens included.
    With `grantable`, a token carrying a scope outside it is refused, so the
    client has to authorize again.

    Raises:
        InvalidGrantError: If refresh token is invalid, expired, or revoked
    """
    token_hash = _hash_token(refresh_token)

    rt = await PrismaOAuthRefreshToken.prisma().find_unique(where={"token": token_hash})
    if not rt:
        raise InvalidGrantError("refresh token not found")

    # NOTE: no need to check Application.isActive, this is checked by the token endpoint

    # Validate application
    if rt.applicationId != application_id:
        raise InvalidGrantError("refresh token does not belong to this application")

    if rt.familyRevokedAt is not None or await _is_refresh_family_revoked(rt.familyId):
        raise RefreshTokenFamilyRevokedError(
            "refresh token family has been revoked",
            rt.userId,
            rt.applicationId,
        )

    if rt.revokedAt is not None:
        await _revoke_refresh_family(rt.familyId, datetime.now(timezone.utc))
        raise RefreshTokenFamilyRevokedError(
            "refresh token reuse detected; family revoked",
            rt.userId,
            rt.applicationId,
        )

    # Check expiration
    now = datetime.now(timezone.utc)
    if rt.expiresAt < now:
        raise InvalidGrantError("refresh token expired")

    # Before the claim, so the app's grant still works once a ban is lifted.
    if await is_user_banned(rt.userId):
        raise InvalidGrantError("the account this token belongs to is banned")

    scopes = [APIPermission(s) for s in rt.scopes]
    # Before the claim: a refused token isn't spent, so a retry isn't read as reuse.
    if grantable is not None and (
        outside := {s.value for s in scopes} - set(grantable)
    ):
        raise InvalidGrantError(
            "refresh token carries permissions this application can no longer "
            f"get: {', '.join(sorted(outside))}; authorize again"
        )

    # Before the claim, so a refresh stopped here leaves its token usable.
    await _mark_registered_client_used(application_id, now)

    # The checks above read a snapshot, so two concurrent refreshes can both
    # pass them. Only the request whose conditional write flips revokedAt from
    # NULL mints new tokens, in the same transaction, so a failed mint leaves
    # the old token usable.
    async with transaction() as tx:
        consumed = await PrismaOAuthRefreshToken.prisma(tx).update_many(
            where={
                "token": token_hash,
                "applicationId": application_id,
                "revokedAt": None,
                "familyRevokedAt": None,
                "expiresAt": {"gte": now},
            },
            data={"revokedAt": now},
        )
        if consumed == 1:
            scopes = [APIPermission(s) for s in rt.scopes]
            new_refresh_token = await create_refresh_token(
                rt.applicationId, rt.userId, scopes, family_id=rt.familyId, tx=tx
            )
            new_access_token = await create_access_token(
                rt.applicationId,
                rt.userId,
                scopes,
                refresh_family_id=rt.familyId,
                tx=tx,
            )
    if consumed != 1:
        await _revoke_refresh_family(rt.familyId, now)
        raise RefreshTokenFamilyRevokedError(
            "refresh token reuse detected; family revoked", rt.userId, rt.applicationId
        )

    if await _is_refresh_family_revoked(rt.familyId):
        await _revoke_refresh_family(rt.familyId, datetime.now(timezone.utc))
        raise RefreshTokenFamilyRevokedError(
            "refresh token family was revoked during rotation",
            rt.userId,
            rt.applicationId,
        )

    return new_access_token, new_refresh_token


async def _mark_registered_client_used(application_id: str, now: datetime) -> None:
    """Stamp a self-registered client's last use, for the idle-client cleanup:
    only a stamp older than `REGISTERED_CLIENT_USE_RESOLUTION`, and only on
    clients that registered themselves, the only ones the cleanup deletes.

    Every v1 request made with the client's tokens holds its row FOR SHARE
    until the request ends (`backend.api.external.middleware`), and one row
    serves all the client's users, so the write skips a row that is held
    rather than wait; a later sign-in or refresh writes it. A failure is
    logged: recording use never fails a sign-in or a refresh."""
    try:
        await prisma.execute_raw(
            """
            WITH available AS (
                SELECT "id" FROM "OAuthApplication"
                WHERE "id" = $1
                  AND "ownerId" IS NULL
                  AND "lastUsedAt" <= ($3::timestamptz AT TIME ZONE 'UTC')
                FOR NO KEY UPDATE SKIP LOCKED
            )
            UPDATE "OAuthApplication" AS app
            SET "lastUsedAt" = ($2::timestamptz AT TIME ZONE 'UTC')
            FROM available WHERE app."id" = available."id"
            """,
            application_id,
            now,
            now - REGISTERED_CLIENT_USE_RESOLUTION,
        )
    except Exception as e:
        logger.warning(f"Failed to record use of OAuth client #{application_id}: {e}")


async def revoke_refresh_token(
    token: str, application_id: str
) -> OAuthRefreshTokenInfo | None:
    """
    Revoke a refresh token.

    Args:
        token: The plaintext refresh token to revoke
        application_id: The application ID making the revocation request.
            Only tokens belonging to this application will be revoked.

    Returns:
        OAuthRefreshTokenInfo if the token belongs to the application, including
        when its family had already been revoked, and None otherwise.

    Revoking one refresh token revokes its full rotation family and every access
    token issued from that family.
    """
    try:
        token_hash = _hash_token(token)

        # Use update_many to filter by both token and applicationId
        await PrismaOAuthRefreshToken.prisma().update_many(
            where={
                "token": token_hash,
                "applicationId": application_id,
                "revokedAt": None,
            },
            data={"revokedAt": datetime.now(timezone.utc)},
        )

        # Always perform second query to ensure constant time
        result = await PrismaOAuthRefreshToken.prisma().find_unique(
            where={"token": token_hash}
        )

        if not result or result.applicationId != application_id:
            return None

        await _revoke_refresh_family(result.familyId, datetime.now(timezone.utc))
        return OAuthRefreshTokenInfo.from_db(result)
    except Exception:
        logger.exception("Error revoking refresh token")
        raise


# ============================================================================
# User-wide Revocation
# ============================================================================


async def revoke_user_oauth_tokens(user_id: str) -> dict[str, int]:
    """
    Revoke every OAuth grant issued for a user, across all applications.

    In one transaction: deletes the user's unused authorization codes (a code
    has no revoked state, and a used one is already spent) and revokes every
    access and refresh token that isn't revoked yet. Tokens revoked earlier
    keep their original ``revokedAt``. Applications the user owns as a
    developer, and tokens other users granted them, are left alone.

    Returns a dict with counts by type, like ``cleanup_expired_oauth_tokens``.
    """
    now = datetime.now(timezone.utc)
    async with transaction() as tx:
        codes = await PrismaOAuthAuthorizationCode.prisma(tx).delete_many(
            where={"userId": user_id, "usedAt": None}
        )
        refresh = await PrismaOAuthRefreshToken.prisma(tx).update_many(
            where={"userId": user_id, "revokedAt": None},
            data={"revokedAt": now},
        )
        access = await PrismaOAuthAccessToken.prisma(tx).update_many(
            where={"userId": user_id, "revokedAt": None},
            data={"revokedAt": now},
        )
    return {
        "authorization_codes": codes,
        "access_tokens": access,
        "refresh_tokens": refresh,
    }


# ============================================================================
# Token Introspection
# ============================================================================


async def introspect_token(
    token: str,
    token_type_hint: Optional[Literal["access_token", "refresh_token"]] = None,
) -> TokenIntrospectionResult:
    """
    Introspect a token and return its metadata (RFC 7662).

    Returns TokenIntrospectionResult with active=True and metadata if valid,
    or active=False if the token is invalid/expired/revoked.
    """
    # Try as access token first (or if hint says "access_token")
    if token_type_hint != "refresh_token":
        try:
            token_info, app = await validate_access_token(token)
            if await is_user_banned(token_info.user_id):
                return TokenIntrospectionResult(active=False)
            return TokenIntrospectionResult(
                active=True,
                scopes=list(s.value for s in token_info.scopes),
                client_id=app.client_id if app else None,
                user_id=token_info.user_id,
                exp=int(token_info.expires_at.timestamp()),
                token_type="access_token",
            )
        except (InvalidTokenError, InvalidClientError):
            pass  # Try as refresh token

    # Try as refresh token
    token_hash = _hash_token(token)
    refresh_token = await PrismaOAuthRefreshToken.prisma().find_unique(
        where={"token": token_hash}
    )

    if (
        refresh_token
        and refresh_token.revokedAt is None
        and refresh_token.familyRevokedAt is None
        and not await _is_refresh_family_revoked(refresh_token.familyId)
    ):
        # Check if valid (not expired)
        now = datetime.now(timezone.utc)
        if refresh_token.expiresAt > now and not await is_user_banned(
            refresh_token.userId
        ):
            app = await get_oauth_application_by_id(refresh_token.applicationId)
            if app and app.is_active:
                return TokenIntrospectionResult(
                    active=True,
                    scopes=list(s for s in refresh_token.scopes),
                    client_id=app.client_id,
                    user_id=refresh_token.userId,
                    exp=int(refresh_token.expiresAt.timestamp()),
                    token_type="refresh_token",
                )

    # Token not found or inactive
    return TokenIntrospectionResult(active=False)


async def get_oauth_application_by_id(app_id: str) -> Optional[OAuthApplicationInfo]:
    """Get OAuth application by ID"""
    app = await PrismaOAuthApplication.prisma().find_unique(where={"id": app_id})
    if not app:
        return None
    return OAuthApplicationInfo.from_db(app)


async def list_user_oauth_applications(user_id: str) -> list[OAuthApplicationInfo]:
    """Get all OAuth applications owned by a user"""
    apps = await PrismaOAuthApplication.prisma().find_many(
        where={"ownerId": user_id},
        order={"createdAt": "desc"},
    )
    return [OAuthApplicationInfo.from_db(app) for app in apps]


async def update_oauth_application(
    app_id: str,
    *,
    owner_id: str,
    is_active: Optional[bool] = None,
    logo_url: Optional[str] = None,
) -> Optional[OAuthApplicationInfo]:
    """
    Update OAuth application active status.
    Only the owner can update their app's status.

    Returns the updated app info, or None if app not found or not owned by user.
    """
    # First verify ownership
    app = await PrismaOAuthApplication.prisma().find_first(
        where={"id": app_id, "ownerId": owner_id}
    )
    if not app:
        return None

    patch: OAuthApplicationUpdateInput = {}
    if is_active is not None:
        patch["isActive"] = is_active
    if logo_url:
        patch["logoUrl"] = logo_url
    if not patch:
        return OAuthApplicationInfo.from_db(app)  # return unchanged

    updated_app = await PrismaOAuthApplication.prisma().update(
        where={"id": app_id},
        data=patch,
    )
    return OAuthApplicationInfo.from_db(updated_app) if updated_app else None


# ============================================================================
# Token Cleanup
# ============================================================================


async def cleanup_expired_oauth_tokens() -> dict[str, int]:
    """
    Delete expired OAuth tokens from the database.

    This removes:
    - Expired authorization codes (10 min TTL)
    - Expired access tokens (1 hour TTL)
    - Expired refresh tokens (30 day TTL)
    - Clients that registered themselves and went 30 days without an authorization
      or a token (never the deployment's own Local PC app)

    Returns a dict with counts of deleted tokens by type.
    """
    # Imported here: the copilot config pulls in far more than this module.
    from backend.copilot.config import ChatConfig

    now = datetime.now(timezone.utc)

    # Delete expired authorization codes
    codes_result = await PrismaOAuthAuthorizationCode.prisma().delete_many(
        where={"expiresAt": {"lt": now}}
    )

    # Delete expired access tokens
    access_result = await PrismaOAuthAccessToken.prisma().delete_many(
        where={"expiresAt": {"lt": now}}
    )

    # Delete expired refresh tokens
    refresh_result = await PrismaOAuthRefreshToken.prisma().delete_many(
        where={"expiresAt": {"lt": now}}
    )

    unused_clients_result = await PrismaOAuthApplication.prisma().delete_many(
        where={
            "ownerId": None,
            # The deployment's own Local PC app has no owner when an install
            # registers it before any account exists. A computer may not sign
            # in for months, and the app must still be there when it does.
            "clientId": {"not": ChatConfig().local_pc_executor_oauth_client_id},
            "lastUsedAt": {"lt": now - IDLE_REGISTERED_CLIENT_TTL},
            "AuthorizationCodes": {"none": {}},
            "AccessTokens": {"none": {}},
            "RefreshTokens": {"none": {}},
        }
    )

    deleted = {
        "authorization_codes": codes_result,
        "access_tokens": access_result,
        "refresh_tokens": refresh_result,
        "unused_registered_clients": unused_clients_result,
    }

    total = sum(deleted.values())
    if total > 0:
        logger.info(f"Cleaned up {total} expired OAuth tokens: {deleted}")

    return deleted
