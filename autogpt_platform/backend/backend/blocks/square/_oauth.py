"""Square OAuth 2.0 (authorization code flow with the app's secret).

https://developer.squareup.com/docs/oauth-api/overview
Square offers PKCE only as a separate flow for apps that can't keep a secret,
with refresh tokens that work once and end after 90 days. In the flow used here
the refresh token is reusable and has no end date of its own.
"""

import logging
from asyncio import timeout
from datetime import datetime
from time import time
from typing import ClassVar
from urllib.parse import urlencode

from aiohttp import ClientError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.integrations.oauth.refresh_failure import (
    OAuthTokenRequestError,
    reconnect_required,
)
from backend.sdk import (
    BaseOAuthHandler,
    OAuth2Credentials,
    ProviderName,
    Requests,
    SecretStr,
)
from backend.util.request import HTTPServerError, Response

from ._api import (
    API_VERSION,
    HOSTS,
    TIMEOUT,
    Environment,
    SquareAPI,
    configured_environment,
    connected_environment,
)

logger = logging.getLogger(__name__)

SCOPES = [
    "MERCHANT_PROFILE_READ",
    "CUSTOMERS_READ",
    "CUSTOMERS_WRITE",
    "PAYMENTS_READ",
    "ITEMS_READ",
    "ORDERS_READ",
    "ORDERS_WRITE",
    "INVOICES_READ",
    "INVOICES_WRITE",
]
# Access tokens last 30 days, and Square asks apps to renew them every 7. A
# refresh token stops working 15 days after its access token expires, so
# renewing early also keeps a rarely used connection alive for longer.
RENEW_WITH_SECONDS_LEFT = 23 * 24 * 3600
# An early renewal that fails waits this long, so that an outage at Square does
# not slow every run down with another try.
PUT_OFF_SECONDS = 3600
_RENEW_AFTER = "renew_after"
NAME_LOOKUP_SECONDS = 10


def _known(scopes: list[str]) -> list[str]:
    """Never more than the blocks use, whatever the sign-in was asked for."""
    if not scopes:
        return SCOPES
    known = [scope for scope in SCOPES if scope in scopes]
    if not known:
        raise ValueError("Square has none of the permissions asked for.")
    return known


class SquareOAuthHandler(BaseOAuthHandler):
    PROVIDER_NAME = ProviderName("square")
    DEFAULT_SCOPES: ClassVar[list[str]] = SCOPES

    def __init__(self, client_id: str, client_secret: str, redirect_uri: str):
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri

    def get_login_url(
        self, scopes: list[str], state: str, code_challenge: str | None
    ) -> str:
        environment = configured_environment()
        params = {
            "client_id": self.client_id,
            "response_type": "code",
            "scope": " ".join(_known(scopes)),
            "redirect_uri": self.redirect_uri,
            "state": state,
        }
        if environment == "production":
            # Makes the seller sign in, so someone with several Square accounts
            # picks one. The sandbox does not support it.
            params["session"] = "false"
        return f"{HOSTS[environment]}/oauth2/authorize?{urlencode(params)}"

    async def exchange_code_for_tokens(
        self, code: str, scopes: list[str], code_verifier: str | None
    ) -> OAuth2Credentials:
        environment = configured_environment()
        tokens = await self._request_tokens(
            environment,
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": self.redirect_uri,
            },
        )
        credentials = OAuth2Credentials(
            provider=self.PROVIDER_NAME,
            # Sign-ins with the same username merge; business names collide.
            username=tokens.merchant_id,
            metadata={"environment": environment, "merchant_id": tokens.merchant_id},
            access_token=tokens.access_token,
            access_token_expires_at=int(tokens.expires_at.timestamp()),
            refresh_token=tokens.refresh_token,
            scopes=_known(scopes),
        )
        credentials.title = await _business_name(credentials)
        return credentials

    def needs_refresh(self, credentials: OAuth2Credentials) -> bool:
        expires_at = credentials.access_token_expires_at
        if expires_at is None or expires_at - time() >= RENEW_WITH_SECONDS_LEFT:
            return False
        if reconnect_required(credentials):
            # The platform asks for a reconnect only once a refresh is due.
            return True
        put_off = time() < credentials.metadata.get(_RENEW_AFTER, 0)
        return not (put_off and _still_works(credentials))

    async def _refresh_tokens(
        self, credentials: OAuth2Credentials
    ) -> OAuth2Credentials:
        environment = connected_environment(credentials)
        if credentials.refresh_token is None:
            raise ValueError("This Square connection has no refresh token")
        try:
            # No `scopes` field: naming a subset would drop the rest for good.
            tokens = await self._request_tokens(
                environment,
                {
                    "grant_type": "refresh_token",
                    "refresh_token": credentials.refresh_token.get_secret_value(),
                },
            )
        except (HTTPServerError, OAuthTokenRequestError) as e:
            if _is_final(e) or not _still_works(credentials):
                raise
            # An early renewal can wait: the access token has days left.
            logger.warning(f"Square token renewal put off: {e}")
            renew_after = int(time()) + PUT_OFF_SECONDS
            return credentials.model_copy(
                update={"metadata": {**credentials.metadata, _RENEW_AFTER: renew_after}}
            )
        if tokens.merchant_id != credentials.metadata.get("merchant_id"):
            raise ValueError("Square returned a token for a different business.")
        return credentials.model_copy(
            update={
                "access_token": tokens.access_token,
                "access_token_expires_at": int(tokens.expires_at.timestamp()),
                "refresh_token": tokens.refresh_token,
                "metadata": {
                    key: value
                    for key, value in credentials.metadata.items()
                    if key != _RENEW_AFTER
                },
            }
        )

    async def revoke_tokens(self, credentials: OAuth2Credentials) -> bool:
        """Ends this connection's access token and no other.

        Without `revoke_only_access_token`, Square ends the app's whole
        authorization for the business, which would disconnect everyone else
        connected to it. Square has no way to end one refresh token; ours is
        deleted with the connection."""
        # The connection is being deleted, so no failure here may stop that.
        try:
            response = await self._post(
                f"{HOSTS[connected_environment(credentials)]}/oauth2/revoke",
                {
                    "client_id": self.client_id,
                    "access_token": credentials.access_token.get_secret_value(),
                    "revoke_only_access_token": True,
                },
                {"Authorization": f"Client {self.client_secret}"},
            )
        except Exception as e:
            logger.warning(f"Square token revocation failed: {type(e).__name__}")
            return False
        if not response.ok:
            logger.warning(f"Square token revocation failed (HTTP {response.status})")
        return response.ok

    async def _request_tokens(
        self, environment: Environment, grant: dict[str, str]
    ) -> "_Tokens":
        try:
            response = await self._post(
                f"{HOSTS[environment]}/oauth2/token",
                {
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    **grant,
                },
            )
        except (ClientError, TimeoutError):
            raise HTTPServerError(
                "Square's sign-in service did not answer. Try again.", 504
            ) from None
        _raise_for_token_error(response)
        try:
            return _Tokens.model_validate_json(response.content)
        except ValidationError:
            # Fixed wording: the reply may carry tokens, and the sign-in route
            # logs the error's text and shows it to the user.
            raise HTTPServerError(
                "Square sent a sign-in reply without usable tokens. Try again.", 502
            ) from None

    @staticmethod
    async def _post(
        url: str, body: dict[str, str | bool], headers: dict[str, str] | None = None
    ) -> Response:
        return await Requests(raise_for_status=False, retry_max_attempts=1).post(
            url,
            headers={"Square-Version": API_VERSION, **(headers or {})},
            json=body,
            timeout=TIMEOUT,
            # The body carries a secret or a token; a redirect would resend it.
            allow_redirects=False,
        )


class _Tokens(BaseModel):
    # A malformed reply must not copy its tokens into a validation error.
    model_config = ConfigDict(hide_input_in_errors=True)

    access_token: SecretStr = Field(min_length=1)
    refresh_token: SecretStr = Field(min_length=1)
    expires_at: datetime
    merchant_id: str = Field(min_length=1)


class _Merchant(BaseModel):
    business_name: str | None = None


class _MerchantReply(BaseModel):
    merchant: _Merchant


async def _business_name(credentials: OAuth2Credentials) -> str | None:
    try:
        # Someone is waiting on this sign-in, so the retries get little time.
        async with timeout(NAME_LOOKUP_SECONDS):
            reply = await SquareAPI(credentials).get(_MerchantReply, "/v2/merchants/me")
    except Exception as e:
        # The code is spent by now, so this costs the label, not the sign-in.
        logger.warning(f"Square business name lookup failed: {type(e).__name__}")
        return None
    return reply.merchant.business_name or None


def _is_final(error: HTTPServerError | OAuthTokenRequestError) -> bool:
    return isinstance(error, OAuthTokenRequestError) and (
        error.error_code == "invalid_grant"
    )


def _still_works(credentials: OAuth2Credentials) -> bool:
    expires_at = credentials.access_token_expires_at
    return expires_at is None or expires_at - time() > 300


class _RefusalItem(BaseModel):
    code: str = ""
    detail: str = ""


class _Refusal(BaseModel):
    message: str = ""
    error: str = ""
    error_description: str = ""
    errors: list[_RefusalItem] = Field(default_factory=list)

    def text(self) -> str:
        parts = [self.message, self.error, self.error_description]
        for item in self.errors:
            parts += [item.code, item.detail]
        return " ".join(parts).lower()


def _raise_for_token_error(response: Response) -> None:
    """Never quotes the reply, which reaches the user and the logs: only the
    status and an OAuth error code leave here. The platform reads the code to
    ask for a reconnect when the grant is dead."""
    if response.ok:
        return
    if response.status >= 500:
        raise HTTPServerError(
            f"Square's sign-in service failed (HTTP {response.status}). "
            "Try again in a few minutes.",
            response.status,
        )
    code = _oauth_code(response.content)
    if code == "invalid_client":
        logger.error(
            "Square rejected this platform's app keys; check SQUARE_CLIENT_ID, "
            "SQUARE_CLIENT_SECRET and SQUARE_USE_SANDBOX"
        )
    raise OAuthTokenRequestError("square", status_code=response.status, error_code=code)


def _oauth_code(body: bytes) -> str | None:
    """Square answers a refusal as `{"message": "Invalid refresh token", "type":
    "service.not_authorized"}`, with the same type and the message "Not
    Authorized" when it is the app's keys that are wrong."""
    try:
        text = _Refusal.model_validate_json(body).text()
    except ValidationError:
        text = body.decode(errors="replace").lower()
    if any(sign in text for sign in ("invalid refresh token", "invalid_grant")):
        return "invalid_grant"
    if any(sign in text for sign in ("not authorized", "invalid_client")):
        return "invalid_client"
    return None
