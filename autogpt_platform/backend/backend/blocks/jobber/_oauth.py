"""Jobber OAuth 2.0 (authorization code with PKCE).

https://developer.getjobber.com/docs/building_your_app/app_authorization/
https://developer.getjobber.com/docs/building_your_app/refresh_token_rotation/

Jobber takes no scope parameter: a connection gets the scopes ticked on the
app in Jobber's Developer Center, and the token reply does not list them.
"""

import logging
from time import time
from typing import ClassVar
from urllib.parse import urlencode

from aiohttp import ClientError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.integrations.oauth.base import BaseOAuthHandler
from backend.integrations.oauth.refresh_failure import OAuthTokenRequestError
from backend.sdk import OAuth2Credentials, ProviderName, Requests, SecretStr
from backend.util.request import HTTPServerError, Response

from ._api import JobberAPI
from ._records import parse

logger = logging.getLogger(__name__)

AUTHORIZE_URL = "https://api.getjobber.com/api/oauth/authorize"
TOKEN_URL = "https://api.getjobber.com/api/oauth/token"


class _Tokens(BaseModel):
    # A malformed reply must not copy its tokens into a validation error.
    model_config = ConfigDict(hide_input_in_errors=True)

    access_token: str = Field(min_length=1)
    refresh_token: str | None = None
    expires_in: int = Field(default=3600, gt=0)
    # Jobber sends one when rotation is off or a rotated token was replayed.
    warning: str | None = None


class _Account(BaseModel):
    id: str = Field(min_length=1)
    name: str = ""


class _AccountReply(BaseModel):
    account: _Account


class JobberOAuthHandler(BaseOAuthHandler):
    PROVIDER_NAME = ProviderName("jobber")
    # With rotation on (required for Jobber's App Marketplace), each refresh
    # makes the previous refresh token invalid; refresh under the lock.
    ROTATES_REFRESH_TOKEN: ClassVar[bool] = True
    DEFAULT_SCOPES: ClassVar[list[str]] = []

    def __init__(self, client_id: str, client_secret: str, redirect_uri: str):
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri

    def get_login_url(
        self, scopes: list[str], state: str, code_challenge: str | None
    ) -> str:
        if not code_challenge:
            raise ValueError("Jobber sign-in requires a PKCE code challenge.")
        params = {
            "response_type": "code",
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        return f"{AUTHORIZE_URL}?{urlencode(params)}"

    async def exchange_code_for_tokens(
        self, code: str, scopes: list[str], code_verifier: str | None
    ) -> OAuth2Credentials:
        if not code_verifier:
            raise ValueError("Jobber sign-in requires a PKCE code verifier.")
        tokens = await self._request_tokens(
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": self.redirect_uri,
                "code_verifier": code_verifier,
            }
        )
        if not tokens.refresh_token:
            raise HTTPServerError(
                "Jobber signed you in without a refresh token. Try again.", 502
            )
        access_token = SecretStr(tokens.access_token)
        # The account query works whatever scopes the app has, and its id is
        # what ties the tokens to one Jobber account.
        try:
            data = await JobberAPI(access_token).read("query { account { id name } }")
            account = parse(_AccountReply, data).account
        except Exception:
            # The tokens are dropped, so leave no connected app behind in Jobber.
            await _disconnect(access_token)
            raise
        return OAuth2Credentials(
            provider=self.PROVIDER_NAME,
            title=account.name or None,
            # Sign-ins with the same username merge; names change and collide.
            username=account.id,
            metadata={"account_id": account.id},
            access_token=access_token,
            access_token_expires_at=int(time()) + tokens.expires_in,
            refresh_token=SecretStr(tokens.refresh_token),
            scopes=[],
        )

    async def _refresh_tokens(
        self, credentials: OAuth2Credentials
    ) -> OAuth2Credentials:
        if credentials.refresh_token is None:
            raise ValueError("This Jobber connection has no refresh token")
        tokens = await self._request_tokens(
            {
                "grant_type": "refresh_token",
                "refresh_token": credentials.refresh_token.get_secret_value(),
            }
        )
        return credentials.model_copy(
            update={
                "access_token": SecretStr(tokens.access_token),
                "access_token_expires_at": int(time()) + tokens.expires_in,
                "refresh_token": (
                    SecretStr(tokens.refresh_token)
                    if tokens.refresh_token
                    else credentials.refresh_token
                ),
            }
        )

    async def revoke_tokens(self, credentials: OAuth2Credentials) -> bool:
        """Disconnects the app from the Jobber account with `appDisconnect`,
        which ends every connection to that account, not only this one. Runs
        when a connection is removed, before or after its row is deleted, so
        it never raises."""
        try:
            if self.needs_refresh(credentials):
                credentials = await self.refresh_tokens(credentials)
        except Exception as e:
            logger.warning(f"Jobber disconnect failed: {type(e).__name__}")
            return False
        return await _disconnect(credentials.access_token)

    async def _request_tokens(self, form: dict[str, str]) -> _Tokens:
        try:
            # Once: a code is single-use and a refresh rotates the refresh
            # token, so a retry after a lost reply would fail anyway.
            response = await Requests(
                raise_for_status=False, retry_max_attempts=1
            ).post(
                TOKEN_URL,
                data={
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    **form,
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                # The form carries the secret and a grant; a redirect would resend them.
                allow_redirects=False,
            )
        except (ClientError, TimeoutError):
            raise HTTPServerError(
                "Jobber's sign-in service did not answer. Try again.", 504
            ) from None
        _raise_for_token_error(response)
        try:
            tokens = _Tokens.model_validate_json(response.content)
        except ValidationError:
            # Fixed wording: the reply may carry tokens, and the sign-in route
            # logs the error's text and shows it to the user.
            raise HTTPServerError(
                "Jobber sent a sign-in reply without usable tokens. Try again.", 502
            ) from None
        if tokens.warning:
            # Rotation turned off on the app, or a replayed refresh token.
            logger.warning(f"Jobber token endpoint warning: {tokens.warning[:200]}")
        return tokens


async def _disconnect(access_token: SecretStr) -> bool:
    """Best effort: whether Jobber confirmed the app is disconnected."""
    try:
        await JobberAPI(access_token).write(
            "mutation { appDisconnect { userErrors { message } } }",
            {},
            "appDisconnect",
        )
    except Exception as e:
        logger.warning(f"Jobber disconnect failed: {type(e).__name__}")
        return False
    return True


class _TokenRefusal(BaseModel):
    error: str = ""
    error_description: str = ""
    message: str = ""


def _raise_for_token_error(response: Response) -> None:
    """Never quotes the reply, which reaches the user and the logs: only the
    status and an OAuth error code leave here, which the platform's refresh
    handling reads to ask for a reconnect when the grant is dead."""
    if response.ok:
        return
    if response.status >= 500:
        raise HTTPServerError(
            f"Jobber's sign-in service failed (HTTP {response.status}). "
            "Try again in a few minutes.",
            response.status,
        )
    try:
        refusal = _TokenRefusal.model_validate_json(response.content)
    except ValidationError:
        refusal = _TokenRefusal()
    text = f"{refusal.error_description} {refusal.message}".lower()
    if refusal.error == "invalid_grant" or "refresh token is not valid" in text:
        # An expired, revoked or already-rotated grant: only a new sign-in helps.
        code = "invalid_grant"
    elif refusal.error == "invalid_client" or "client id and secret" in text:
        code = "invalid_client"
    else:
        code = None
    if code == "invalid_client":
        logger.error(
            "Jobber rejected this platform's app keys; check JOBBER_CLIENT_ID "
            "and JOBBER_CLIENT_SECRET"
        )
    raise OAuthTokenRequestError("jobber", status_code=response.status, error_code=code)
