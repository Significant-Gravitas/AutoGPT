"""Backend endpoint for Better Auth transactional emails.

Better Auth runs in the Next.js frontend (Vercel), which deliberately holds no
email/Postmark credentials. Rather than a frontend SMTP transport, its
``sendResetPassword`` / ``sendVerificationEmail`` hooks POST here with a
short-lived frontend service token — signed with the same Better Auth JWKS
key the backend already trusts for user tokens — and this endpoint forwards
the message to the notification service, which owns the Postmark credential
(the REST API pod holds none). The subject/body are built server-side from a
fixed set of ``type``s (never free-form input), so even a captured token can
only trigger our own templated auth emails, and the action link is restricted
to our own hosts.
"""

import asyncio
import hashlib
import logging
import re
from typing import Self, get_args
from urllib.parse import urlparse

from autogpt_libs.auth import requires_frontend_service
from fastapi import APIRouter, HTTPException, Security, status
from pydantic import BaseModel, EmailStr, Field, model_validator

from backend.api.utils.rate_limit import RateLimiter
from backend.data.account_erasure.ban_record import is_banned_address
from backend.notifications.auth import AuthLinkEmailType, render_auth_email
from backend.notifications.sign_in_email import (
    SIGN_IN_CODE_PATTERN,
    AuthSignInEmailType,
    SignInProvider,
)
from backend.util.clients import get_notification_manager_client
from backend.util.exceptions import EmailUndeliverableError
from backend.util.settings import Settings

logger = logging.getLogger(__name__)
settings = Settings()

auth_email_router = APIRouter()

# Module-level so tests can override the exact dependency instance.
requires_auth_email_service = requires_frontend_service("auth-email:send")
requires_sign_up_check_service = requires_frontend_service("auth-sign-up:check")

# Per recipient, then across everyone, so a spread of addresses is bounded too.
# 20 an hour sits above every legitimate flow to one address added together
# (verification, password reset, sign-in codes and their resends), and both
# fail open when Redis is unreachable, so a Redis blip never stops these emails.
_per_recipient_limiter = RateLimiter(
    "auth-email:to", max_requests=20, window_seconds=3600
)
_overall_limiter = RateLimiter("auth-email", max_requests=300, window_seconds=60)


class AuthEmailRequest(BaseModel):
    # Link and sign-in emails only: the account-deleted confirmation is sent by
    # the deletion service, never on a service token's say-so.
    type: AuthLinkEmailType | AuthSignInEmailType
    to: EmailStr
    # The action link, which every link email has and no sign-in email does.
    url: str | None = None
    # For change_email: the address the account is moving to, shown to the
    # current address so its owner can check the request before approving it.
    new_email: EmailStr | None = None
    # For sign_in_code: the code to type into the page that asked for it.
    code: str | None = Field(default=None, pattern=SIGN_IN_CODE_PATTERN)
    # For the sign-in emails: the provider the sign-in is with.
    provider: SignInProvider | None = None

    @model_validator(mode="after")
    def _fields_match_type(self) -> Self:
        if self.type in get_args(AuthLinkEmailType):
            if self.url is None:
                raise ValueError(f"A {self.type} email needs a url")
            if self.code is not None or self.provider is not None:
                raise ValueError(f"A {self.type} email takes no code or provider")
            return self
        if self.url is not None:
            raise ValueError(f"A {self.type} email has no link")
        if self.provider is None:
            raise ValueError(f"A {self.type} email needs a provider")
        if self.type == "sign_in_code" and self.code is None:
            raise ValueError("A sign_in_code email needs a code")
        if self.type != "sign_in_code" and self.code is not None:
            raise ValueError(f"A {self.type} email takes no code")
        return self


class AuthEmailSuppressionRequest(BaseModel):
    to: EmailStr


class AuthEmailSuppressionResponse(BaseModel):
    suppressed: bool


class AuthEmailBanRecordRequest(BaseModel):
    email: EmailStr = Field(max_length=320)


class AuthEmailBanRecordResponse(BaseModel):
    banned: bool


@auth_email_router.post(
    "/send",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Security(requires_auth_email_service)],
    summary="Send a Better Auth transactional email via the backend mailer",
    # Without an explicit id the generated client name is derived from the
    # summary, which produces an unreadable mouthful.
    operation_id="sendAuthTransactionalEmail",
    responses={
        400: {"description": "url does not point at a trusted frontend origin"},
        403: {"description": "Service token is missing the required scope"},
        422: {
            "description": "Invalid request, or detail `email_undeliverable`: "
            "the mail provider won't deliver to this address"
        },
        429: {"description": "Too many emails to this address, or in total"},
        503: {"description": "Service-token verification is not configured"},
    },
    # The tag comes from the router include in rest_api.py; repeating it here
    # duplicates it in the generated spec.
)
async def send_auth_email(request: AuthEmailRequest) -> None:
    if request.url is not None and not _url_origin_allowed(request.url):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="url must point at a trusted frontend origin.",
        )

    await _per_recipient_limiter.check(_recipient_key(request.to))
    await _overall_limiter.check("all")

    email = render_auth_email(
        request.type,
        request.url,
        request.to,
        request.new_email,
        code=request.code,
        provider=request.provider,
    )
    # The sign-in emails ask their reader to reply if it wasn't them, so a
    # reply reaches the shared inbox, as the account-closed confirmation's does.
    reply_to = (
        {"reply_to": settings.config.billing_reply_to_email}
        if request.type in get_args(AuthSignInEmailType)
        else {}
    )

    # The blocking RPC to the notification service runs off the event loop; a
    # delivery failure there surfaces as a 5xx so a misconfigured mailer fails
    # loudly instead of dropping the auth email.
    try:
        await asyncio.to_thread(
            get_notification_manager_client().send_email_or_raise,
            request.to,
            email.subject,
            email.html,
            email.text,
            **reply_to,
        )
    except EmailUndeliverableError:
        # The global ValueError handler would make this a 400 the frontend throws on.
        logger.warning(f"Mail provider won't deliver {request.type} auth email")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="email_undeliverable",
        )
    # Don't log the recipient address — auth emails go to arbitrary users and
    # the address is PII we don't want in application logs.
    logger.info(f"Sent {request.type} auth email")


@auth_email_router.post(
    "/suppression",
    dependencies=[Security(requires_auth_email_service)],
    summary="Check whether the mailer has suppressed an address",
    operation_id="checkAuthEmailSuppression",
    responses={
        403: {"description": "Service token is missing the required scope"},
        503: {"description": "Service-token verification is not configured"},
    },
)
async def check_auth_email_suppression(
    request: AuthEmailSuppressionRequest,
) -> AuthEmailSuppressionResponse:
    """Asked by sign-up and the resend button before they email an address, so
    one Postmark won't deliver to is refused up front. Not suppressed when the
    mailer can't tell."""
    suppressed = await asyncio.to_thread(
        get_notification_manager_client().is_email_suppressed, request.to
    )
    return AuthEmailSuppressionResponse(suppressed=suppressed)


@auth_email_router.post(
    "/ban-record",
    dependencies=[Security(requires_sign_up_check_service)],
    summary="Check whether an address belongs to an erased, banned account",
    operation_id="checkAuthEmailBanRecord",
    responses={
        403: {"description": "Service token is missing the required scope"},
        503: {"description": "Service-token verification is not configured"},
    },
)
async def check_auth_email_ban_record(
    request: AuthEmailBanRecordRequest,
) -> AuthEmailBanRecordResponse:
    """Asked by sign-up before it creates an account: an address whose banned
    account was erased can't sign up again while its ban record lasts
    (`account_erasure/ban_record.py`)."""
    return AuthEmailBanRecordResponse(banned=await is_banned_address(request.email))


_DOTLESS_MAIL_DOMAINS = {"gmail.com", "googlemail.com"}


def _recipient_key(address: str) -> str:
    """A hash of the mailbox an address delivers to, so no address lands in
    Redis keys or logs. A `+tag` (and, on Gmail, a dot) still reaches the same
    inbox, so those spellings share one count; merging two real addresses only
    makes the cap stricter for them."""
    local, _, domain = address.strip().lower().rpartition("@")
    local = local.split("+", 1)[0]
    if domain in _DOTLESS_MAIL_DOMAINS:
        local = local.replace(".", "")
    return hashlib.sha256(f"{local}@{domain}".encode()).hexdigest()


def _url_origin_allowed(url: str) -> bool:
    """Only send links pointing at a trusted frontend origin (frontend_base_url
    or an entry in trusted_frontend_origins). Blocks a token-holder from
    sending phishing links to arbitrary domains. Self-hosting works with just
    frontend_base_url; there is no hardcoded provider wildcard."""
    origin = _origin_of(url)
    if origin is None:
        return False
    exact, patterns = _trusted_frontend_origins()
    if origin in exact:
        return True
    return any(re.fullmatch(pattern, origin) for pattern in patterns)


def _trusted_frontend_origins() -> tuple[set[str], list[str]]:
    """The set of frontend origins auth-email links may target: the configured
    frontend_base_url plus any trusted_frontend_origins. Returns (exact origins,
    regex patterns)."""
    entries: list[str] = []
    frontend_origin = _origin_of(settings.config.frontend_base_url)
    if frontend_origin:
        entries.append(frontend_origin)
    entries.extend(settings.config.trusted_frontend_origins)

    # Normalize configured origins through the same parser as the incoming URL,
    # so an explicit default port on either side can't cause a false mismatch.
    exact = {_origin_of(e) or e for e in entries if not e.startswith("regex:")}
    patterns = [e[len("regex:") :] for e in entries if e.startswith("regex:")]
    return exact, patterns


_DEFAULT_PORTS = {"http": 80, "https": 443}


def _origin_of(url: str) -> str | None:
    """Return the scheme://host[:port] origin of an http(s) URL, or None.
    Built from hostname/port (not netloc) so embedded credentials in a crafted
    URL can't smuggle a different effective host past the allowlist.

    A port that is the scheme's default is dropped, because urlparse keeps an
    explicit one: without this, `https://app.example:443/reset` and
    `https://app.example` produce different origins and the comparison below
    fails closed, refusing to send a legitimate auth email."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    port = parsed.port
    suffix = "" if port is None or port == _DEFAULT_PORTS[parsed.scheme] else f":{port}"
    return f"{parsed.scheme}://{parsed.hostname}{suffix}"
