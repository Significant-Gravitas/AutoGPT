"""Asana OAuth 2.0 (https://developers.asana.com/docs/oauth)."""

import time
from enum import Enum
from typing import ClassVar
from urllib.parse import urlencode

from pydantic import BaseModel

from backend.sdk import BaseOAuthHandler, OAuth2Credentials, ProviderName, SecretStr
from backend.util.request import HTTPClientError, HTTPServerError, Requests

AUTHORIZE_URL = "https://app.asana.com/-/oauth_authorize"
TOKEN_URL = "https://app.asana.com/-/oauth_token"
REVOKE_URL = "https://app.asana.com/-/oauth_revoke"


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
    # the same token keeps refreshing (checked against the live API).
    ROTATES_REFRESH_TOKEN: ClassVar[bool] = False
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
            scopes=self._scopes(scopes),
            username=tokens.data.email or tokens.data.name or None,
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
            scopes=credentials.scopes,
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
        )
        return response.ok

    def _scopes(self, scopes: list[str]) -> list[str]:
        # Every sign-in asks for every scope, so one connection serves all blocks.
        return sorted({*scopes, *self.DEFAULT_SCOPES})

    async def _request_tokens(self, form: dict[str, str]) -> "_TokenResponse":
        # Once: an authorization code is single-use, so a retry after a lost
        # reply would fail anyway.
        response = await Requests(raise_for_status=False, retry_max_attempts=1).post(
            TOKEN_URL,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data=form,
        )
        if not response.ok:
            message = (
                f"Asana sign-in failed ({response.status}): {response.text()[:300]}"
            )
            if response.status >= 500:
                raise HTTPServerError(message, response.status)
            raise HTTPClientError(message, response.status)
        return _TokenResponse.model_validate(response.json())


class _TokenUser(BaseModel):
    gid: str = ""
    name: str = ""
    email: str = ""


class _TokenResponse(BaseModel):
    access_token: str
    expires_in: int
    refresh_token: str | None = None
    data: _TokenUser = _TokenUser()
