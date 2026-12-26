"""Deputy OAuth 2.0 (authorization code with the app's secret).

https://developer.deputy.com/docs/using-oauth-20
The first tokens come from once.deputy.com, and name the address of the one
Deputy account they work for. Renewals and API calls go to that address.
"""

import logging
import re
from asyncio import timeout
from time import time
from typing import ClassVar
from urllib.parse import urlencode

from aiohttp import ClientError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.integrations.oauth.refresh_failure import OAuthTokenRequestError
from backend.sdk import (
    BaseOAuthHandler,
    OAuth2Credentials,
    ProviderName,
    Requests,
    SecretStr,
)
from backend.util.request import HTTPServerError, Response, UnresolvableHostError

from ._api import TIMEOUT, DeputyAPI, account_host, connected_host

logger = logging.getLogger(__name__)

AUTHORIZE_URL = "https://once.deputy.com/my/oauth/login"
TOKEN_URL = "https://once.deputy.com/my/oauth/access_token"
# Deputy's only scope. What a connection can see and do is what the person who
# signed in can see and do in Deputy.
SCOPES = ["longlife_refresh_token"]
WHO_AM_I_SECONDS = 20


class DeputyOAuthHandler(BaseOAuthHandler):
    PROVIDER_NAME = ProviderName("deputy")
    # Using a refresh token cancels it and returns the next one.
    ROTATES_REFRESH_TOKEN: ClassVar[bool] = True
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
            "scope": " ".join(SCOPES),
            "state": state,
        }
        return f"{AUTHORIZE_URL}?{urlencode(params)}"

    async def exchange_code_for_tokens(
        self, code: str, scopes: list[str], code_verifier: str | None
    ) -> OAuth2Credentials:
        tokens = await self._request_tokens(
            TOKEN_URL, {"grant_type": "authorization_code", "code": code}
        )
        try:
            host = account_host(tokens.endpoint)
        except ValueError:
            raise HTTPServerError(
                "Deputy signed you in but did not say which Deputy account to "
                "use. Try again.",
                502,
            ) from None
        credentials = OAuth2Credentials(
            provider=self.PROVIDER_NAME,
            access_token=tokens.access_token,
            access_token_expires_at=int(time()) + tokens.expires_in,
            refresh_token=tokens.refresh_token,
            scopes=SCOPES,
            metadata={"endpoint": host},
        )
        person = await _who_signed_in(credentials)
        # Sign-ins with the same username merge. User numbers start again in
        # every Deputy account, so only the pair is unique.
        credentials.username = f"{host}/{person.number}"
        account = host.removesuffix(".deputy.com")
        credentials.title = f"{person.name} ({account})" if person.name else account
        return credentials

    async def _refresh_tokens(
        self, credentials: OAuth2Credentials
    ) -> OAuth2Credentials:
        if credentials.refresh_token is None:
            raise ValueError("This Deputy connection has no refresh token")
        tokens = await self._request_tokens(
            f"https://{connected_host(credentials)}/oauth/access_token",
            {
                "grant_type": "refresh_token",
                "refresh_token": credentials.refresh_token.get_secret_value(),
            },
        )
        return credentials.model_copy(
            update={
                "access_token": tokens.access_token,
                "access_token_expires_at": int(time()) + tokens.expires_in,
                "refresh_token": tokens.refresh_token,
            }
        )

    async def revoke_tokens(self, credentials: OAuth2Credentials) -> bool:
        """Deputy documents no way to end a token: the person removes the app
        in Deputy themselves."""
        return False

    async def _request_tokens(self, url: str, grant: dict[str, str]) -> "_Tokens":
        try:
            # Once: a code or a refresh token works a single time.
            response = await Requests(
                raise_for_status=False, retry_max_attempts=1
            ).post(
                url,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                data={
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "redirect_uri": self.redirect_uri,
                    "scope": " ".join(SCOPES),
                    **grant,
                },
                timeout=TIMEOUT,
                # The form carries the app's secret; a redirect would resend it.
                allow_redirects=False,
            )
        except (ClientError, TimeoutError, UnresolvableHostError):
            raise HTTPServerError(
                "Deputy's sign-in service did not answer. Try again.", 504
            ) from None
        _raise_for_token_error(response)
        try:
            return _Tokens.model_validate_json(response.content)
        except ValidationError:
            # Fixed wording: the reply may carry tokens, and the sign-in route
            # logs the error's text and shows it to the user.
            raise HTTPServerError(
                "Deputy sent a sign-in reply without usable tokens. Try again.", 502
            ) from None


class _Tokens(BaseModel):
    # A malformed reply must not copy its tokens into a validation error.
    model_config = ConfigDict(hide_input_in_errors=True)

    access_token: SecretStr = Field(min_length=1)
    refresh_token: SecretStr = Field(min_length=1)
    expires_in: int = Field(gt=0)
    endpoint: str = ""


class _Person(BaseModel):
    # Deputy's own number for the person, not an AutoGPT user.
    number: int = Field(gt=0, alias="UserId")
    name: str | None = Field(default=None, alias="Name")


async def _who_signed_in(credentials: OAuth2Credentials) -> _Person:
    try:
        # Someone is waiting on this sign-in, so the retries get little time.
        async with timeout(WHO_AM_I_SECONDS):
            return await DeputyAPI(credentials).get(_Person, "/v1/me")
    except Exception as e:
        # Without the person there is nothing to tell this connection apart by.
        # Deputy has no call to hand the unused tokens back with.
        logger.warning(f"Deputy sign-in lookup failed: {type(e).__name__}")
        raise HTTPServerError(
            "Deputy signed you in but did not say who you are. Try again.", 502
        ) from None


_OAUTH_ERROR_CODE = re.compile(r"[A-Za-z0-9_.:-]{1,64}")


class _TokenRefusal(BaseModel):
    error: str = ""


def _raise_for_token_error(response: Response) -> None:
    """Only the status and the OAuth error code leave here: a refusal repeats
    the form it was sent, app secret included. The platform reads the code to
    ask for a reconnect when the grant is dead."""
    if response.ok:
        return
    if response.status >= 500:
        raise HTTPServerError(
            f"Deputy's sign-in service failed (HTTP {response.status}). "
            "Try again in a few minutes.",
            response.status,
        )
    try:
        # Labelled text/html, but JSON.
        code = _TokenRefusal.model_validate_json(response.content).error
    except ValidationError:
        code = ""
    if code == "invalid_client":
        logger.error(
            "Deputy rejected this platform's app keys; check DEPUTY_CLIENT_ID "
            "and DEPUTY_CLIENT_SECRET"
        )
    raise OAuthTokenRequestError(
        "deputy",
        status_code=response.status,
        error_code=code if _OAUTH_ERROR_CODE.fullmatch(code) else None,
    )
