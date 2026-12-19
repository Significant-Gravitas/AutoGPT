"""Asana OAuth 2.0 (https://developers.asana.com/docs/oauth)."""

import re
import time
from enum import Enum
from typing import ClassVar
from urllib.parse import urlencode

from pydantic import BaseModel, ConfigDict, ValidationError

from backend.sdk import (
    BaseOAuthHandler,
    OAuth2Credentials,
    ProviderName,
    SecretStr,
    parse_granted_scopes,
)
from backend.util.request import HTTPClientError, HTTPServerError, Requests

AUTHORIZE_URL = "https://app.asana.com/-/oauth_authorize"
TOKEN_URL = "https://app.asana.com/-/oauth_token"
REVOKE_URL = "https://app.asana.com/-/oauth_revoke"
# An RFC 6749 error code, the only text of a refused token request an error
# quotes: the rest of the reply may repeat a credential that was sent.
_OAUTH_ERROR_CODE = re.compile(r"[a-z_]{1,64}")


class AsanaScope(str, Enum):
    """Asana's granular OAuth scopes; none implies another."""

    TASKS_READ = "tasks:read"
    TASKS_WRITE = "tasks:write"
    STORIES_WRITE = "stories:write"
    PROJECTS_READ = "projects:read"
    USERS_READ = "users:read"
    WORKSPACES_READ = "workspaces:read"


class AsanaOAuthHandler(BaseOAuthHandler):
    PROVIDER_NAME = ProviderName("asana")
    # Asana does not rotate refresh tokens: a refresh reply carries none, and
    # the same token kept refreshing against the live API. Refreshes still take
    # the credential lock, because a lock-free refresh saves its copy without
    # reading storage again and would overwrite a reconnect made meanwhile.
    ROTATES_REFRESH_TOKEN: ClassVar[bool] = True
    DEFAULT_SCOPES: ClassVar[list[str]] = [scope.value for scope in AsanaScope]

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
            "state": state,
            "scope": " ".join(self._scopes(scopes)),
        }
        if code_challenge:
            params["code_challenge"] = code_challenge
            params["code_challenge_method"] = "S256"
        return f"{AUTHORIZE_URL}?{urlencode(params)}"

    async def exchange_code_for_tokens(
        self, code: str, scopes: list[str], code_verifier: str | None
    ) -> OAuth2Credentials:
        form = {
            "grant_type": "authorization_code",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "redirect_uri": self.redirect_uri,
            "code": code,
        }
        if code_verifier:
            form["code_verifier"] = code_verifier
        tokens = await self._request_tokens(form)
        if tokens.refresh_token is None:
            raise ValueError("Asana returned no refresh token for this sign-in")
        return OAuth2Credentials(
            provider=self.PROVIDER_NAME,
            access_token=SecretStr(tokens.access_token),
            refresh_token=SecretStr(tokens.refresh_token),
            access_token_expires_at=int(time.time()) + tokens.expires_in,
            refresh_token_expires_at=None,
            scopes=parse_granted_scopes(tokens.scope, fallback=self._scopes(scopes)),
            username=_username(tokens.data),
        )

    async def _refresh_tokens(
        self, credentials: OAuth2Credentials
    ) -> OAuth2Credentials:
        if credentials.refresh_token is None:
            raise ValueError("This Asana connection has no refresh token")
        tokens = await self._request_tokens(
            {
                "grant_type": "refresh_token",
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "refresh_token": credentials.refresh_token.get_secret_value(),
            }
        )
        refresh_token = (
            SecretStr(tokens.refresh_token)
            if tokens.refresh_token
            else credentials.refresh_token
        )
        return OAuth2Credentials(
            id=credentials.id,
            provider=self.PROVIDER_NAME,
            title=credentials.title,
            username=credentials.username,
            access_token=SecretStr(tokens.access_token),
            refresh_token=refresh_token,
            access_token_expires_at=int(time.time()) + tokens.expires_in,
            refresh_token_expires_at=None,
            scopes=parse_granted_scopes(tokens.scope, fallback=credentials.scopes),
        )

    async def revoke_tokens(self, credentials: OAuth2Credentials) -> bool:
        # Asana revokes a refresh token; it rejects an access token here.
        if credentials.refresh_token is None:
            return False
        response = await Requests(raise_for_status=False, retry_max_attempts=1).post(
            REVOKE_URL,
            data={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "token": credentials.refresh_token.get_secret_value(),
            },
            # A 307 or 308 would send the secret and the token on again.
            allow_redirects=False,
        )
        return response.ok

    def _scopes(self, scopes: list[str]) -> list[str]:
        # Every sign-in asks for every scope, so one connection serves all blocks.
        return sorted({*scopes, *self.DEFAULT_SCOPES})

    async def _request_tokens(self, form: dict[str, str]) -> "_TokenResponse":
        # Once: an authorization code is single-use, so a retry after a lost
        # reply would fail anyway. No redirects: a 307 or 308 would send the
        # client secret and the code or refresh token on to wherever it points.
        response = await Requests(raise_for_status=False, retry_max_attempts=1).post(
            TOKEN_URL,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data=form,
            allow_redirects=False,
        )
        if not response.ok:
            message = f"Asana sign-in failed ({response.status})"
            if code := _oauth_error_code(response.content):
                message = f"{message}: {code}"
            if response.status >= 500:
                raise HTTPServerError(message, response.status)
            raise HTTPClientError(message, response.status)
        try:
            return _TokenResponse.model_validate_json(response.content)
        except ValidationError:
            # Never quoted, nor chained: the reply holds the tokens.
            raise ValueError(
                "Asana's sign-in reply was not in the expected form"
            ) from None


def _username(user: "_TokenUser") -> str | None:
    """The platform finds a returning account's connection by its username, so
    it must name one Asana user: an email does, a display name alone may not."""
    if user.email:
        return user.email
    if user.gid:
        return f"{user.name} ({user.gid})" if user.name else user.gid
    return None


def _oauth_error_code(body: bytes) -> str:
    """The RFC 6749 ``error`` code of a refused token request, if it has one."""
    try:
        code = _OAuthError.model_validate_json(body).error
    except ValidationError:
        return ""
    return code if _OAUTH_ERROR_CODE.fullmatch(code) else ""


class _OAuthError(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    error: str = ""


class _TokenUser(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    gid: str | None = None
    name: str | None = None
    email: str | None = None


class _TokenResponse(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    access_token: str
    expires_in: int
    refresh_token: str | None = None
    scope: str | None = None
    data: _TokenUser = _TokenUser()
