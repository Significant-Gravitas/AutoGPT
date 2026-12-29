"""Business Login for Instagram.

https://developers.facebook.com/docs/instagram-platform/instagram-api-with-instagram-login/business-login

Instagram has no refresh tokens. A sign-in gives a one-hour token, traded at once
for one that lasts 60 days, and that one renews itself for another 60 while it is
still valid. An expired one can't be renewed. So the token is also stored as its
own refresh token, whose expiry is the real one, and `access_token_expires_at`
says when to renew it: long before the end, so that a connection used once in a
while, or only reached by the platform's sweep of idle connections, stays alive.
"""

import logging
import time
from enum import Enum
from typing import ClassVar
from urllib.parse import urlencode

from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
)

from backend.integrations.oauth.base import parse_granted_scopes
from backend.integrations.oauth.refresh_failure import OAuthTokenRequestError
from backend.sdk import BaseOAuthHandler, OAuth2Credentials, ProviderName
from backend.util.request import HTTPServerError, Response

from ._api import GRAPH_HOST, GRAPH_URL, parse_reply, send_request
from ._errors import MAX_QUOTED_MESSAGE, InstagramError, raise_for_error, read_error

logger = logging.getLogger(__name__)

AUTHORIZE_URL = "https://www.instagram.com/oauth/authorize"
CODE_EXCHANGE_URL = "https://api.instagram.com/oauth/access_token"
LONG_LIVED_TOKEN_URL = f"{GRAPH_HOST}/access_token"
RENEW_TOKEN_URL = f"{GRAPH_HOST}/refresh_access_token"
PROFILE_URL = f"{GRAPH_URL}/me"

# Instagram renews no token younger than 24 hours.
RENEW_AFTER_SECONDS = 7 * 24 * 60 * 60
RETRY_RENEWAL_SECONDS = 60 * 60


class InstagramScope(str, Enum):
    BASIC = "instagram_business_basic"
    MANAGE_COMMENTS = "instagram_business_manage_comments"
    MANAGE_MESSAGES = "instagram_business_manage_messages"


SCOPES = [scope.value for scope in InstagramScope]


class InstagramOAuthHandler(BaseOAuthHandler):
    PROVIDER_NAME = ProviderName("instagram")
    DEFAULT_SCOPES: ClassVar[list[str]] = SCOPES

    def __init__(self, client_id: str, client_secret: str, redirect_uri: str):
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri

    def get_login_url(
        self, scopes: list[str], state: str, code_challenge: str | None
    ) -> str:
        params = {
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "response_type": "code",
            "scope": ",".join(self._with_basic(scopes)),
            "state": state,
        }
        return f"{AUTHORIZE_URL}?{urlencode(params)}"

    async def exchange_code_for_tokens(
        self, code: str, scopes: list[str], code_verifier: str | None
    ) -> OAuth2Credentials:
        response = await send_request(
            "POST",
            CODE_EXCHANGE_URL,
            data={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "grant_type": "authorization_code",
                "redirect_uri": self.redirect_uri,
                # Instagram appends "#_" to the redirect; it is not part of the code.
                "code": code.removesuffix("#_"),
            },
        )
        _raise_for_code_error(response)
        short_lived = parse_reply(_ShortLivedToken, response)
        token = await self._long_lived_token(short_lived.access_token)
        profile = await _get_profile(token.access_token)
        return OAuth2Credentials(
            provider=self.PROVIDER_NAME,
            title=f"@{profile.username}",
            # The account's ID, as a handle can change. Sign-ins with the same
            # username merge into one connection.
            username=profile.account_id,
            scopes=parse_granted_scopes(
                short_lived.granted, fallback=self._with_basic(scopes)
            ),
            metadata={"account_id": profile.account_id, "username": profile.username},
            **_token_fields(token),
        )

    async def _refresh_tokens(
        self, credentials: OAuth2Credentials
    ) -> OAuth2Credentials:
        if credentials.refresh_token is None:
            raise ValueError("This Instagram connection has no token to renew")
        try:
            token = await self._renewed_token(credentials.refresh_token)
        except (HTTPServerError, OAuthTokenRequestError) as error:
            if not _still_works(credentials, error):
                raise
            logger.warning(
                f"Instagram token renewal failed ({type(error).__name__}); "
                "keeping the current token, which is still valid"
            )
            return credentials.model_copy(
                update={
                    "access_token_expires_at": int(time.time()) + RETRY_RENEWAL_SECONDS
                }
            )
        return credentials.model_copy(update=_token_fields(token))

    async def revoke_tokens(self, credentials: OAuth2Credentials) -> bool:
        """Instagram Login has no way to revoke a token. The owner removes the app
        in Instagram under Settings, Website permissions, Apps and websites."""
        return False

    def _with_basic(self, scopes: list[str]) -> list[str]:
        # Every call, and renewing the token, needs the basic permission.
        return list(
            dict.fromkeys(
                [InstagramScope.BASIC.value, *self.handle_default_scopes(scopes)]
            )
        )

    async def _long_lived_token(self, short_lived: SecretStr) -> "_LongLivedToken":
        response = await send_request(
            "GET",
            LONG_LIVED_TOKEN_URL,
            params={
                "grant_type": "ig_exchange_token",
                "client_secret": self.client_secret,
                "access_token": short_lived.get_secret_value(),
            },
        )
        raise_for_error(response)
        return parse_reply(_LongLivedToken, response)

    async def _renewed_token(self, current: SecretStr) -> "_LongLivedToken":
        response = await send_request(
            "GET",
            RENEW_TOKEN_URL,
            params={
                "grant_type": "ig_refresh_token",
                "access_token": current.get_secret_value(),
            },
        )
        if response.status >= 500:
            raise HTTPServerError(
                "Instagram's sign-in service failed. Try again in a few minutes.",
                response.status,
            )
        if not response.ok:
            raise OAuthTokenRequestError(
                "Instagram",
                status_code=response.status,
                # The code that makes the platform ask for a reconnect.
                error_code=(
                    "invalid_grant" if read_error(response).refuses_token else None
                ),
            )
        return parse_reply(_LongLivedToken, response)


class _Reply(BaseModel):
    # A malformed reply must not copy its tokens into a validation error.
    model_config = ConfigDict(hide_input_in_errors=True)


class _ShortLivedToken(_Reply):
    """Meta documents this reply wrapped in `data`, but also sends it bare, with
    `permissions` as a list."""

    access_token: SecretStr = Field(
        min_length=1,
        validation_alias=AliasChoices(
            "access_token", AliasPath("data", 0, "access_token")
        ),
    )
    permissions: str | list[str] = Field(
        default="",
        validation_alias=AliasChoices(
            "permissions", AliasPath("data", 0, "permissions")
        ),
    )

    @property
    def granted(self) -> str:
        if isinstance(self.permissions, list):
            return ",".join(self.permissions)
        return self.permissions


class _LongLivedToken(_Reply):
    access_token: SecretStr = Field(min_length=1)
    expires_in: int = Field(gt=0)


class _Profile(_Reply):
    # `id` is another number, which means nothing outside this app; `user_id` is
    # the account's own, which messages are sent from and webhooks name.
    account_id: str = Field(
        min_length=1,
        coerce_numbers_to_str=True,
        validation_alias=AliasChoices("user_id", AliasPath("data", 0, "user_id")),
    )
    username: str = Field(
        min_length=1,
        validation_alias=AliasChoices("username", AliasPath("data", 0, "username")),
    )


class _CodeError(BaseModel):
    error_message: str = ""


async def _get_profile(access_token: SecretStr) -> _Profile:
    response = await send_request(
        "GET",
        PROFILE_URL,
        headers={"Authorization": f"Bearer {access_token.get_secret_value()}"},
        params={"fields": "user_id,username"},
    )
    raise_for_error(response)
    return parse_reply(_Profile, response)


def _token_fields(token: _LongLivedToken) -> dict:
    now = int(time.time())
    return {
        "access_token": token.access_token,
        "refresh_token": token.access_token,
        "access_token_expires_at": now + min(RENEW_AFTER_SECONDS, token.expires_in),
        "refresh_token_expires_at": now + token.expires_in,
    }


def _still_works(credentials: OAuth2Credentials, error: Exception) -> bool:
    refused = isinstance(error, OAuthTokenRequestError) and error.error_code is not None
    expires_at = credentials.refresh_token_expires_at or 0
    return not refused and expires_at > time.time() + RETRY_RENEWAL_SECONDS


def _raise_for_code_error(response: Response) -> None:
    """The code exchange has an error format of its own."""
    if response.ok:
        return
    if response.status >= 500:
        raise HTTPServerError(
            "Instagram's sign-in service failed. Try again in a few minutes.",
            response.status,
        )
    try:
        message = _CodeError.model_validate_json(response.content).error_message
    except ValidationError:
        message = ""
    reason = message[:MAX_QUOTED_MESSAGE] or f"HTTP {response.status}"
    raise InstagramError(f"Instagram refused the sign-in: {reason}", response.status)
