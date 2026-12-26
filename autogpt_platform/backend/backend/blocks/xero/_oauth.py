"""Xero OAuth 2.0 (authorization code) for the Accounting API.

https://developer.xero.com/documentation/guides/oauth2/auth-flow

A Xero sign-in picks an organisation, and each connection here is one
organisation, the way a QuickBooks connection is one company: the tenant id
goes with every call. The token itself reaches every organisation the same
Xero user ever connected to this app.
"""

import base64
import logging
import re
import time
from typing import Any, ClassVar
from urllib.parse import urlencode

import jwt
from pydantic import BaseModel, ConfigDict, ValidationError

from backend.integrations.oauth.base import parse_granted_scopes
from backend.sdk import BaseOAuthHandler, OAuth2Credentials, ProviderName, SecretStr
from backend.util.request import HTTPServerError, Response

from ._api import (
    REQUEST_TIMEOUT,
    XeroClient,
    XeroConnection,
    XeroError,
    delete_connection,
    list_connections,
)

logger = logging.getLogger(__name__)

AUTHORIZE_URL = "https://login.xero.com/identity/connect/authorize"
TOKEN_URL = "https://identity.xero.com/connect/token"
# Without it Xero sends no refresh token, and the connection dies in 30 minutes.
OFFLINE_ACCESS = "offline_access"
# The granular scopes Xero gives apps registered since March 2026, read-only
# wherever the blocks only read.
SCOPES = [
    OFFLINE_ACCESS,
    "accounting.invoices",
    "accounting.payments.read",
    "accounting.contacts.read",
    "accounting.settings.read",
]
# Xero's refresh tokens last 60 days, and each refresh starts a new one.
REFRESH_TOKEN_LIFETIME_SECONDS = 60 * 24 * 60 * 60
ORGANISATION = "ORGANISATION"


class _TokenResponse(BaseModel):
    # A malformed reply must not copy its tokens into a validation error.
    model_config = ConfigDict(hide_input_in_errors=True)

    access_token: str
    refresh_token: str
    expires_in: int
    scope: str | None = None


class _AccessTokenClaims(BaseModel):
    # Names the sign-in that connected an organisation, so /connections can
    # say which one this sign-in picked.
    authentication_event_id: str | None = None


class XeroOAuthHandler(BaseOAuthHandler):
    PROVIDER_NAME = ProviderName("xero")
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
            "scope": " ".join(self._scopes(scopes)),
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
        organisation = await _connected_organisation(tokens.access_token)
        credentials = self._credentials(
            tokens,
            parse_granted_scopes(tokens.scope, self._scopes(scopes)),
            {
                "tenant_id": organisation.tenant_id,
                "connection_id": organisation.id,
                "tenant_name": organisation.tenant_name or "",
            },
        )
        # Sign-ins with the same username merge: one connection per organisation.
        credentials.username = organisation.tenant_id
        credentials.title = organisation.tenant_name
        return credentials

    async def _refresh_tokens(
        self, credentials: OAuth2Credentials
    ) -> OAuth2Credentials:
        if credentials.refresh_token is None:
            raise ValueError("This Xero connection has no refresh token")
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
        """Disconnects this connection's organisation from the app.

        Xero's token revocation would disconnect every organisation the same
        Xero user connected, which other connections here may still use, so
        only this organisation's connection is removed. Xero keeps one
        connection per Xero user and organisation, so another account here
        signed in with the same Xero login to the same organisation loses its
        connection too. The credential is on its way out whatever happens
        here: a failure must not stop its deletion, and a token renewed for the
        call is not saved.
        """
        connection_id = (credentials.metadata or {}).get("connection_id")
        if not connection_id:
            return False
        try:
            if self.needs_refresh(credentials):
                credentials = await self._refresh_tokens(credentials)
            return await delete_connection(
                credentials.access_token.get_secret_value(), connection_id
            )
        except Exception as e:
            logger.warning(f"Xero disconnection failed: {type(e).__name__}")
            return False

    def _scopes(self, scopes: list[str]) -> list[str]:
        return list(
            dict.fromkeys([*self.handle_default_scopes(scopes), OFFLINE_ACCESS])
        )

    async def _request_tokens(self, form: dict[str, str]) -> _TokenResponse:
        # Once: an authorization code is single-use, and a refresh rotates
        # the refresh token, so a retry after a lost reply would fail anyway.
        response = await XeroClient.raw_requests().post(
            TOKEN_URL,
            headers={
                **self._basic_auth(),
                "Accept": "application/json",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data=form,
            # The form carries a code or a refresh token; a redirect would resend it.
            allow_redirects=False,
            timeout=REQUEST_TIMEOUT,
        )
        _raise_for_token_error(response)
        try:
            return _TokenResponse.model_validate(response.json())
        except ValueError:
            # Fixed wording: the reply may carry tokens, and the sign-in route
            # logs the error's text and shows it to the user.
            raise HTTPServerError(
                "Xero sent a sign-in reply without usable tokens. Try again.", 502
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
            refresh_token_expires_at=now + REFRESH_TOKEN_LIFETIME_SECONDS,
            scopes=scopes,
            metadata=metadata,
        )


async def _connected_organisation(access_token: str) -> XeroConnection:
    """The organisation this sign-in connected.

    Xero lists every organisation the user has connected to the app; the
    sign-in's own are those carrying its authentication event id. A user
    picks one at a time; should a sign-in carry no organisation of its own
    (a sign-in that only confirmed an existing connection), the user's only
    organisation is taken, and with several of those nothing is guessed.
    """
    try:
        auth_event_id = _auth_event_id(access_token)
        this_sign_in = (
            _organisations(await list_connections(access_token, auth_event_id))
            if auth_event_id
            else []
        )
        organisations = this_sign_in or _organisations(
            await list_connections(access_token, None)
        )
    except XeroError:
        raise
    except Exception as e:
        # The type only: a validation error quotes the organisations it read.
        logger.warning(f"Xero connections lookup failed: {type(e).__name__}")
        raise HTTPServerError(
            "Xero signed you in but did not say which organisation was "
            "connected. Try again.",
            502,
        ) from None
    if len(organisations) == 1:
        return organisations[0]
    if this_sign_in:
        raise XeroError(
            "Xero connected several organisations at once. Connect Xero again and "
            "pick one organisation; each organisation is its own connection here.",
            400,
        )
    if organisations:
        raise XeroError(
            "Xero did not say which of your connected organisations this sign-in "
            "was for. In Xero, disconnect this app from that organisation "
            "(Settings, Connected apps), then connect it again here.",
            400,
        )
    raise XeroError(
        "Xero did not say which organisation was connected. Connect Xero again "
        "and pick one organisation.",
        400,
    )


def _organisations(connections: list[XeroConnection]) -> list[XeroConnection]:
    # A Practice Manager account or a practice is no set of books.
    return [c for c in connections if c.tenant_type == ORGANISATION]


def _auth_event_id(access_token: str) -> str | None:
    try:
        # Received straight from Xero's token endpoint over TLS, so its claims
        # are read without checking the signature.
        claims = jwt.decode(access_token, options={"verify_signature": False})
        return _AccessTokenClaims.model_validate(claims).authentication_event_id
    except (jwt.PyJWTError, ValidationError):
        return None


# Xero's token endpoint gives its reason as an OAuth error code. Each message
# names the code, and the reply rides on the error's `body`, where the
# platform's refresh-failure handling reads it: invalid_grant marks the
# connection for a reconnect.
_TOKEN_ERRORS = {
    "invalid_grant": (
        "Xero no longer accepts this connection (invalid_grant). Connect Xero again."
    ),
    "invalid_client": (
        "Xero rejected this platform's Xero app keys (invalid_client). An "
        "administrator should check XERO_CLIENT_ID and XERO_CLIENT_SECRET."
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
            f"Xero's sign-in service failed (HTTP {response.status}). "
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
        code, f"Xero refused the sign-in ({code or response.status})."
    )
    raise XeroError(message, response.status, body=response.content)
