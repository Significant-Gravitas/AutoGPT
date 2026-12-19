"""Zendesk's OAuth: the authorization code flow, on each account's own server.

https://developer.zendesk.com/documentation/authentication/oauth-migration/
https://developer.zendesk.com/api-reference/ticketing/oauth/grant_type_tokens/

Access tokens last 30 minutes by default and refresh tokens 30 days, and each
refresh returns a new pair and invalidates the old one.
"""

import json
import re
import time
from typing import Any, ClassVar, Optional, TypeVar
from urllib.parse import urlencode

from pydantic import BaseModel, ConfigDict, ValidationError

from backend.blocks.zendesk._account import account_host
from backend.integrations.oauth.server_scoped import (
    SERVER_METADATA_KEY,
    ServerScopedOAuthHandler,
)
from backend.sdk import OAuth2Credentials, ProviderName, SecretStr, parse_granted_scopes
from backend.util.request import HTTPClientError, HTTPServerError, Requests, Response

# What the blocks need: every read (search needs the general "read") and
# ticket writes (create, update, reply, note). Nothing asks for user or
# account writes.
ZENDESK_SCOPES = ["read", "tickets:write"]

_OAUTH_ERROR_CODE = re.compile(r"[A-Za-z0-9_.:-]{1,64}")


class ZendeskTokenError(Exception):
    """Zendesk refused a sign-in, refresh or revoke request.

    The message names only the status and Zendesk's OAuth error code, never
    the answer itself, which could carry a token: the callback route returns
    the message to the browser and logs it. ``status_code`` and
    ``error_code`` are what the platform reads to tell a dead refresh token
    (``invalid_grant``) from a passing failure.
    """

    def __init__(
        self, message: str, status_code: int | None, error_code: str | None = None
    ):
        self.status_code = status_code
        self.error_code = error_code
        super().__init__(message)


class ZendeskOAuthHandler(ServerScopedOAuthHandler):
    PROVIDER_NAME = ProviderName("zendesk")
    DEFAULT_SCOPES = ZENDESK_SCOPES
    # Each refresh invalidates the refresh token it used.
    ROTATES_REFRESH_TOKEN: ClassVar[bool] = True

    def __init__(self, client_id: str, client_secret: str, redirect_uri: str):
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri

    @classmethod
    def parse_server(cls, server: str) -> str:
        return account_host(server)

    def get_login_url(
        self, scopes: list[str], state: str, code_challenge: Optional[str]
    ) -> str:
        params = {
            "response_type": "code",
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "scope": " ".join(self.handle_default_scopes(scopes)),
            "state": state,
        }
        if code_challenge:
            params |= {
                "code_challenge": code_challenge,
                "code_challenge_method": "S256",
            }
        return f"https://{self.bound_server()}/oauth/authorizations/new?{urlencode(params)}"

    async def exchange_code_for_tokens(
        self, code: str, scopes: list[str], code_verifier: Optional[str]
    ) -> OAuth2Credentials:
        server = self.bound_server()
        grant = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self.redirect_uri,
            "scope": " ".join(scopes),
            **({"code_verifier": code_verifier} if code_verifier else {}),
        }
        tokens = await self._request_tokens(server, grant, "sign-in")
        me = await _signed_in_user(server, tokens.access_token)
        # The account's host makes it unique: one person can be an agent on
        # two accounts, and the router merges sign-ins by username.
        identity = me.email or f"user {me.id}"
        return self._credentials(server, tokens, scopes, f"{identity} ({server})")

    async def _refresh_tokens(
        self, credentials: OAuth2Credentials
    ) -> OAuth2Credentials:
        if not credentials.refresh_token:
            raise ValueError("This Zendesk connection has no refresh token")
        server = self.credentials_server(credentials)
        grant = {
            "grant_type": "refresh_token",
            "refresh_token": credentials.refresh_token.get_secret_value(),
        }
        tokens = await self._request_tokens(server, grant, "token refresh")
        fresh = self._credentials(
            server, tokens, credentials.scopes, credentials.username
        )
        fresh.id = credentials.id
        fresh.title = credentials.title
        fresh.metadata = {**credentials.metadata, SERVER_METADATA_KEY: server}
        return fresh

    async def revoke_tokens(self, credentials: OAuth2Credentials) -> bool:
        """Revoke the connection's token. An expired access token can't
        revoke itself, so it is refreshed first: the refresh token would
        otherwise stay valid for its 30 days."""
        server = self.credentials_server(credentials)
        if self.needs_refresh(credentials) and credentials.refresh_token:
            credentials = await self._refresh_tokens(credentials)
        try:
            response = await Requests().delete(
                f"https://{server}/api/v2/oauth/tokens/current.json",
                headers=_bearer(credentials.access_token.get_secret_value()),
                allow_redirects=False,
            )
        except (HTTPClientError, HTTPServerError) as error:
            raise _refusal("token revocation", error) from None
        if not response.ok:
            # A redirect, which is not followed: nothing was revoked.
            raise ZendeskTokenError(
                f"Zendesk did not revoke the token ({response.status})",
                response.status,
            )
        return True

    async def _request_tokens(
        self, server: str, grant: dict[str, str], what: str
    ) -> "_TokenResponse":
        try:
            response = await Requests().post(
                f"https://{server}/oauth/tokens",
                json={
                    **grant,
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                },
                headers={"Accept": "application/json"},
                # The body holds the client secret and a code or refresh
                # token, which a 307 or 308 would send on to another origin.
                allow_redirects=False,
            )
        except (HTTPClientError, HTTPServerError) as error:
            raise _refusal(what, error) from None
        return _parsed(_TokenResponse, response, what)

    def _credentials(
        self,
        server: str,
        tokens: "_TokenResponse",
        scopes: list[str],
        username: str | None,
    ) -> OAuth2Credentials:
        now = int(time.time())
        return OAuth2Credentials(
            provider=self.PROVIDER_NAME,
            title=None,
            username=username,
            access_token=SecretStr(tokens.access_token),
            refresh_token=(
                SecretStr(tokens.refresh_token) if tokens.refresh_token else None
            ),
            access_token_expires_at=(
                now + tokens.expires_in if tokens.expires_in else None
            ),
            refresh_token_expires_at=(
                now + tokens.refresh_token_expires_in
                if tokens.refresh_token_expires_in
                else None
            ),
            # What Zendesk says it granted; the request when it says nothing.
            scopes=parse_granted_scopes(tokens.scope, fallback=scopes),
            metadata={SERVER_METADATA_KEY: server},
        )


async def _signed_in_user(server: str, access_token: str) -> "_User":
    try:
        response = await Requests().get(
            f"https://{server}/api/v2/users/me.json",
            headers=_bearer(access_token),
            allow_redirects=False,
        )
    except (HTTPClientError, HTTPServerError) as error:
        raise _refusal("lookup of the signed-in user", error) from None
    return _parsed(_Me, response, "lookup of the signed-in user").user


def _bearer(access_token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {access_token}", "Accept": "application/json"}


def _refusal(what: str, error: HTTPClientError | HTTPServerError) -> ZendeskTokenError:
    code = _oauth_error_code(error.body)
    detail = f"{error.status_code}, {code}" if code else str(error.status_code)
    return ZendeskTokenError(
        f"Zendesk refused the {what} ({detail})", error.status_code, code
    )


def _oauth_error_code(body: bytes | None) -> str | None:
    """OAuth's ``error`` code from an error answer, and nothing else of it."""
    try:
        payload = json.loads(body or b"")
    except ValueError:
        return None
    code = payload.get("error") if isinstance(payload, dict) else None
    return code if isinstance(code, str) and _OAUTH_ERROR_CODE.fullmatch(code) else None


_Model = TypeVar("_Model", bound=BaseModel)


def _parsed(model: type[_Model], response: Response, what: str) -> _Model:
    """An answer read into *model*, or an error that quotes none of it: a
    malformed token answer can still hold a token."""
    try:
        payload: Any = response.json()
        return model.model_validate(payload)
    except (ValueError, ValidationError):
        raise ZendeskTokenError(
            f"Zendesk's answer to the {what} could not be read ({response.status})",
            response.status,
        ) from None


class _TokenResponse(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    access_token: str
    refresh_token: str | None = None
    scope: str | None = None
    expires_in: int | None = None
    refresh_token_expires_in: int | None = None


class _User(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    id: int
    email: str | None = None


class _Me(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    user: _User
