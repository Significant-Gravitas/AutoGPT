"""Intuit OAuth 2.0 (authorization code) for QuickBooks Online.

Endpoints are Intuit's discovery document's
(https://developer.api.intuit.com/.well-known/openid_configuration); sandbox
and production share them, and differ only in the accounting API's host.
"""

import base64
import logging
import re
import time
from typing import Any, ClassVar
from urllib.parse import urlencode

import jwt
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError

from backend.integrations.oauth.base import parse_granted_scopes
from backend.sdk import BaseOAuthHandler, OAuth2Credentials, ProviderName, SecretStr
from backend.util.request import AUTH_STATUS_CODES, HTTPServerError, Response
from backend.util.settings import Config

from ._api import QuickBooksClient, QuickBooksError

logger = logging.getLogger(__name__)

AUTHORIZE_URL = "https://appcenter.intuit.com/connect/oauth2"
TOKEN_URL = "https://oauth.platform.intuit.com/oauth2/v1/tokens/bearer"
REVOKE_URL = "https://developer.api.intuit.com/v2/oauth2/tokens/revoke"
# `openid` makes Intuit return an ID token, whose `realmid` claim names the
# company the user picked; the token endpoint says nothing else about it.
SCOPES = ["com.intuit.quickbooks.accounting", "openid"]


class _TokenResponse(BaseModel):
    # A malformed reply must not copy its tokens into a validation error.
    model_config = ConfigDict(hide_input_in_errors=True)

    access_token: str
    refresh_token: str
    expires_in: int
    x_refresh_token_expires_in: int | None = None
    id_token: str | None = None
    # RFC 6749 sends it when the grant differs from the request; Intuit's
    # replies seen so far leave it out.
    scope: str | None = None


class _IDTokenClaims(BaseModel):
    # The discovery document lists realmid; realmId is accepted in case a token uses it.
    realmid: str = Field(validation_alias=AliasChoices("realmid", "realmId"))


class QuickBooksOAuthHandler(BaseOAuthHandler):
    PROVIDER_NAME = ProviderName("quickbooks")
    # Each refresh hands back a new refresh token; refresh under the lock.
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
            "response_type": "code",
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "scope": " ".join(self.handle_default_scopes(scopes)),
            "state": state,
        }
        return f"{AUTHORIZE_URL}?{urlencode(params)}"

    async def exchange_code_for_tokens(
        self, code: str, scopes: list[str], code_verifier: str | None
    ) -> OAuth2Credentials:
        tokens = await self._request_tokens(
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": self.redirect_uri,
            }
        )
        environment = "sandbox" if Config().quickbooks_use_sandbox else "production"
        realm_id = _realm_id(tokens.id_token)
        credentials = self._credentials(
            tokens,
            parse_granted_scopes(tokens.scope, self.handle_default_scopes(scopes)),
            {"realm_id": realm_id, "environment": environment},
        )
        # Sign-ins with the same username merge, and two companies can share a name.
        credentials.username = f"{environment}:{realm_id}"
        credentials.title = await self._company_name(credentials)
        return credentials

    async def _refresh_tokens(
        self, credentials: OAuth2Credentials
    ) -> OAuth2Credentials:
        if credentials.refresh_token is None:
            raise ValueError("This QuickBooks connection has no refresh token")
        tokens = await self._request_tokens(
            {
                "grant_type": "refresh_token",
                "refresh_token": credentials.refresh_token.get_secret_value(),
            }
        )
        refreshed = self._credentials(
            tokens,
            parse_granted_scopes(tokens.scope, credentials.scopes),
            credentials.metadata,
        )
        refreshed.id = credentials.id
        refreshed.title = credentials.title
        refreshed.username = credentials.username
        return refreshed

    async def revoke_tokens(self, credentials: OAuth2Credentials) -> bool:
        token = credentials.refresh_token or credentials.access_token
        # The credential is already deleted on our side by the time this runs,
        # so no failure here may turn the deletion into an error.
        try:
            response = await QuickBooksClient.raw_requests(attempts=1).post(
                REVOKE_URL,
                headers={**self._basic_auth(), "Accept": "application/json"},
                json={"token": token.get_secret_value()},
                allow_redirects=False,
            )
        except Exception as e:
            logger.warning(f"QuickBooks token revocation failed: {e}")
            return False
        return response.ok

    async def _request_tokens(self, form: dict[str, str]) -> _TokenResponse:
        # Once: an authorization code is single-use, and a refresh rotates
        # the refresh token, so a retry after a lost reply would fail anyway.
        response = await QuickBooksClient.raw_requests(attempts=1).post(
            TOKEN_URL,
            headers={
                **self._basic_auth(),
                "Accept": "application/json",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data=form,
            # The form carries a code or a refresh token; a redirect would resend it.
            allow_redirects=False,
        )
        _raise_for_token_error(response)
        try:
            return _TokenResponse.model_validate(response.json())
        except ValueError:
            # Fixed wording: the reply may carry tokens, and the sign-in route
            # logs the error's text and shows it to the user.
            raise HTTPServerError(
                "QuickBooks sent a sign-in reply without usable tokens. Try again.",
                502,
            ) from None

    def _basic_auth(self) -> dict[str, str]:
        pair = f"{self.client_id}:{self.client_secret}".encode()
        return {"Authorization": f"Basic {base64.b64encode(pair).decode()}"}

    def _credentials(
        self, tokens: _TokenResponse, scopes: list[str], metadata: dict[str, Any]
    ) -> OAuth2Credentials:
        now = int(time.time())
        return OAuth2Credentials(
            provider=self.PROVIDER_NAME,
            access_token=SecretStr(tokens.access_token),
            refresh_token=SecretStr(tokens.refresh_token),
            access_token_expires_at=now + tokens.expires_in,
            refresh_token_expires_at=(
                now + tokens.x_refresh_token_expires_in
                if tokens.x_refresh_token_expires_in
                else None
            ),
            scopes=scopes,
            metadata=metadata,
        )

    async def _company_name(self, credentials: OAuth2Credentials) -> str | None:
        """The company's name, so the account list says which books these are."""
        try:
            return await QuickBooksClient(credentials).company_name()
        except QuickBooksError as e:
            if e.status_code not in AUTH_STATUS_CODES:
                logger.warning(f"QuickBooks company name lookup failed: {e}")
                return None
            # The books refuse a token minted a moment ago, so every block
            # would too: a sandbox company on the production host answers 403.
            await self.revoke_tokens(credentials)
            raise QuickBooksError(_BOOKS_REFUSED, e.status_code) from e
        except Exception as e:
            # Any other failure costs only the label: the code is spent by now,
            # so a transport error or an odd reply may not cost the sign-in.
            logger.warning(f"QuickBooks company name lookup failed: {e}")
            return None


_BOOKS_REFUSED = (
    "QuickBooks signed you in but would not open the company's books. An "
    "administrator should check that QUICKBOOKS_USE_SANDBOX matches the Intuit "
    "app's keys (true for development keys, false for production keys); "
    "otherwise the company's QuickBooks subscription may have lapsed."
)

# Intuit's token endpoint gives its reason as an OAuth error code. Each message
# names the code, and the reply rides on the error's `body`, where the
# platform's refresh-failure handling reads it: invalid_grant marks the
# connection for a reconnect.
_TOKEN_ERRORS = {
    "invalid_grant": (
        "QuickBooks no longer accepts this connection (invalid_grant). "
        "Connect QuickBooks again."
    ),
    "invalid_client": (
        "QuickBooks rejected this platform's Intuit app keys (invalid_client). "
        "An administrator should check QUICKBOOKS_CLIENT_ID and "
        "QUICKBOOKS_CLIENT_SECRET."
    ),
}


_OAUTH_ERROR_CODE = re.compile(r"[A-Za-z0-9_.:-]{1,64}")


class _TokenError(BaseModel):
    error: str = ""


def _raise_for_token_error(response: Response) -> None:
    """Never quote the reply in the message, which reaches the user and the
    logs. It goes on `body`, which str() and Sentry leave out and only
    refresh_failure reads, for the OAuth error code."""
    if response.ok:
        return
    if response.status >= 500:
        raise HTTPServerError(
            f"QuickBooks' sign-in service failed (HTTP {response.status}). "
            "Try again in a few minutes.",
            response.status,
            body=response.content,
        )
    try:
        code = _TokenError.model_validate_json(response.content).error
    except ValidationError:
        code = ""
    if not _OAUTH_ERROR_CODE.fullmatch(code):
        code = ""
    message = _TOKEN_ERRORS.get(
        code, f"QuickBooks refused the sign-in ({code or response.status})."
    )
    raise QuickBooksError(message, response.status, body=response.content)


def _realm_id(id_token: str | None) -> str:
    """The company the user connected, from the ID token's `realmid` claim."""
    try:
        # Received straight from Intuit's token endpoint over TLS, which OpenID
        # Connect Core 3.1.3.7 accepts in place of checking the signature.
        claims = jwt.decode(id_token or "", options={"verify_signature": False})
        return _IDTokenClaims.model_validate(claims).realmid
    except (jwt.PyJWTError, ValidationError) as e:
        raise QuickBooksError(
            "QuickBooks did not say which company was connected. Connect again.",
            400,
        ) from e
