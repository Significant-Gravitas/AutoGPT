"""Gusto OAuth 2.0 (authorization code) for App Integrations.

Reference: https://docs.gusto.com/app-integrations/docs/oauth2
Access tokens last two hours. Each refresh token works once and comes back
replaced, so refreshes run under the platform's credential lock.
"""

import logging
from time import time
from typing import ClassVar, Literal
from urllib.parse import urlencode
from uuid import UUID

from pydantic import BaseModel, Field, ValidationError

from backend.integrations.oauth.refresh_failure import OAuthTokenRequestError
from backend.sdk import (
    BaseOAuthHandler,
    OAuth2Credentials,
    Requests,
    SecretStr,
    parse_granted_scopes,
)

from ._api import (
    API_VERSION,
    COMPANY_SCOPE,
    HOSTS,
    PAYROLL_SCOPE,
    Environment,
    connected_company,
    decode,
    environment,
    get,
    get_company,
)

logger = logging.getLogger(__name__)


class GustoOAuthHandler(BaseOAuthHandler):
    PROVIDER_NAME = "gusto"
    DEFAULT_SCOPES: ClassVar[list[str]] = [COMPANY_SCOPE, PAYROLL_SCOPE]
    ROTATES_REFRESH_TOKEN: ClassVar[bool] = True

    def __init__(self, client_id: str, client_secret: str, redirect_uri: str):
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri

    def get_login_url(
        self, scopes: list[str], state: str, code_challenge: str | None
    ) -> str:
        # Gusto assigns scopes to the app at review time, not in the login URL.
        query = urlencode(
            {
                "client_id": self.client_id,
                "redirect_uri": self.redirect_uri,
                "response_type": "code",
                "state": state,
            }
        )
        return f"{HOSTS[environment()]}/oauth/authorize?{query}"

    async def exchange_code_for_tokens(
        self, code: str, scopes: list[str], code_verifier: str | None
    ) -> OAuth2Credentials:
        env = environment()
        tokens = await self._tokens(env, grant_type="authorization_code", code=code)
        expires_at = int(time() + tokens.expires_in)
        try:
            return await self._connect(env, tokens, expires_at)
        except Exception:
            # The code is spent and the grant is live; hand it back to Gusto.
            await self._revoke(env, tokens.access_token)
            raise

    async def _connect(
        self, env: Environment, tokens: "_TokenPair", expires_at: int
    ) -> OAuth2Credentials:
        info = decode(await get(env, tokens.access_token, "token_info"), _TokenInfo)
        granted = parse_granted_scopes(info.scope, fallback=[])
        if env == "demo" and "public" in granted:
            # Gusto assigns an app its own scopes at review. Until then its demo
            # app has `public`, which reads companies and payrolls.
            granted = list(dict.fromkeys([*granted, *self.DEFAULT_SCOPES]))
        if not set(self.DEFAULT_SCOPES).issubset(granted):
            raise ValueError(
                "Gusto did not grant this app companies:read and payrolls:read. "
                "An administrator should check the app's scopes in Gusto's "
                "Developer Portal."
            )
        company_id = info.resource.uuid
        if tokens.resource_uuid and tokens.resource_uuid != company_id:
            raise ValueError("Gusto returned a token for a different company.")
        company = await get_company(env, tokens.access_token, company_id)
        return OAuth2Credentials(
            provider=self.PROVIDER_NAME,
            title=company.name if env == "production" else f"{company.name} ({env})",
            # Reconnecting must never merge two companies with the same name.
            username=f"{env}/{company.uuid}",
            metadata={"environment": env, "company_id": str(company.uuid)},
            scopes=granted,
            access_token=tokens.access_token,
            refresh_token=tokens.refresh_token,
            access_token_expires_at=expires_at,
        )

    async def _refresh_tokens(
        self, credentials: OAuth2Credentials
    ) -> OAuth2Credentials:
        env = environment(credentials)
        company_id = connected_company(credentials, COMPANY_SCOPE)
        if not credentials.refresh_token:
            raise ValueError("Reconnect Gusto to renew access.")
        tokens = await self._tokens(
            env,
            grant_type="refresh_token",
            refresh_token=credentials.refresh_token.get_secret_value(),
        )
        if tokens.resource_uuid and tokens.resource_uuid != company_id:
            raise ValueError("Gusto returned a token for a different company.")
        # A refresh keeps the grant's scopes, so the stored list stays as is.
        # Persist the rotated pair without a second, fallible network request.
        return credentials.model_copy(
            update={
                "access_token": tokens.access_token,
                "refresh_token": tokens.refresh_token,
                "access_token_expires_at": int(time() + tokens.expires_in),
            }
        )

    async def revoke_tokens(self, credentials: OAuth2Credentials) -> bool:
        # The platform revokes before it deletes the connection, so a failure
        # here reports False instead of blocking the deletion.
        try:
            env = environment(credentials)
        except ValueError:
            # The configured host never issued these tokens; never send them there.
            return False
        return await self._revoke(env, credentials.access_token)

    async def _revoke(self, env: Environment, token: SecretStr) -> bool:
        try:
            response = await Requests(
                raise_for_status=False, retry_max_attempts=1
            ).post(
                f"{HOSTS[env]}/oauth/revoke",
                headers={"X-Gusto-API-Version": API_VERSION},
                json={
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "token": token.get_secret_value(),
                },
                allow_redirects=False,
            )
        except Exception as e:
            logger.warning(f"Gusto token revocation failed: {type(e).__name__}")
            return False
        if not response.ok:
            logger.warning(f"Gusto token revocation failed (HTTP {response.status})")
        return response.ok

    async def _tokens(self, env: Environment, **grant: str) -> "_TokenPair":
        # Once: a code is single-use and a refresh token rotates, so a retry
        # after a lost reply would fail anyway.
        response = await Requests(raise_for_status=False, retry_max_attempts=1).post(
            f"{HOSTS[env]}/oauth/token",
            headers={"X-Gusto-API-Version": API_VERSION},
            json={
                **grant,
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "redirect_uri": self.redirect_uri,
            },
            # The body carries a code or a refresh token; a redirect would resend it.
            allow_redirects=False,
        )
        if not response.ok:
            try:
                error = _TokenError.model_validate_json(response.content).error
            except ValidationError:
                error = None
            raise OAuthTokenRequestError(
                "Gusto", status_code=response.status, error_code=error
            )
        return decode(response, _TokenPair)


class _TokenPair(BaseModel):
    access_token: SecretStr = Field(min_length=1)
    refresh_token: SecretStr = Field(min_length=1)
    # Gusto types this as a number, so 7200.0 is as valid as 7200.
    expires_in: float = Field(gt=0)
    # Not in Gusto's documented token schema; token_info is the binding check,
    # and this only rejects a mismatch when Gusto does send it.
    resource_uuid: UUID | None = None
    resource_type: Literal["Company"] | None = None


class _TokenError(BaseModel):
    error: Literal[
        "invalid_grant", "invalid_client", "invalid_request", "invalid_scope"
    ]


class _Resource(BaseModel):
    type: Literal["Company"]
    uuid: UUID


class _TokenInfo(BaseModel):
    scope: str
    resource: _Resource
