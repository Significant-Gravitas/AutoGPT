"""Clover OAuth 2.0 (v2, authorization code flow with the app's secret).

https://docs.clover.com/dev/docs/high-trust-app-auth-flow
https://docs.clover.com/dev/docs/refresh-access-tokens
Access tokens last about half an hour. A refresh token works once and comes
back replaced, so refreshes run under the platform's credential lock.
"""

import logging
from asyncio import timeout
from typing import ClassVar, Literal
from urllib.parse import urlencode

from aiohttp import ClientError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.integrations.oauth.refresh_failure import OAuthTokenRequestError
from backend.integrations.oauth.server_scoped import (
    SERVER_METADATA_KEY,
    ServerScopedOAuthHandler,
)
from backend.sdk import OAuth2Credentials, ProviderName, Requests, SecretStr
from backend.util.request import HTTPServerError, Response, UnresolvableHostError

from ._api import TIMEOUT, CloverAPI, CloverError, api_host
from ._business import MerchantRecord, get_merchant
from ._regions import API_HOSTS, SANDBOX, account_server

logger = logging.getLogger(__name__)

BUSINESS_LOOKUP_SECONDS = 20
# Works in place of the business's ID, though Clover's reference only shows the
# ID. Clover's redirect names the business too, but only code and state are
# passed on to this handler.
_OWN_BUSINESS = "current"


class CloverOAuthHandler(ServerScopedOAuthHandler):
    PROVIDER_NAME = ProviderName("clover")
    DEFAULT_SCOPES: ClassVar[list[str]] = []
    ROTATES_REFRESH_TOKEN: ClassVar[bool] = True

    def __init__(self, client_id: str, client_secret: str, redirect_uri: str):
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri

    @classmethod
    def parse_server(cls, server: str) -> str:
        return account_server(server)

    def get_login_url(
        self, scopes: list[str], state: str, code_challenge: str | None
    ) -> str:
        # Clover offers PKCE only to apps that can't keep a secret.
        params = {
            "client_id": self.client_id,
            "response_type": "code",
            "redirect_uri": self.redirect_uri,
            "state": state,
        }
        return f"https://{self.bound_server()}/oauth/v2/authorize?{urlencode(params)}"

    async def exchange_code_for_tokens(
        self, code: str, scopes: list[str], code_verifier: str | None
    ) -> OAuth2Credentials:
        server = self.bound_server()
        response = await self._post(
            API_HOSTS[server],
            "token",
            {
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "code": code,
            },
        )
        tokens = _tokens(response)
        credentials = OAuth2Credentials(
            provider=self.PROVIDER_NAME,
            metadata={SERVER_METADATA_KEY: server, "merchant_id": _OWN_BUSINESS},
            access_token=tokens.access_token,
            access_token_expires_at=tokens.access_token_expiration,
            refresh_token=tokens.refresh_token,
            refresh_token_expires_at=tokens.refresh_token_expiration,
            scopes=[],
        )
        merchant = await _connected_merchant(credentials)
        credentials.metadata["merchant_id"] = merchant.id
        # Sign-ins with the same username merge; business names collide.
        credentials.username = merchant.id
        name = merchant.name or "Clover business"
        credentials.title = f"{name} (sandbox)" if server == SANDBOX else name
        return credentials

    async def _refresh_tokens(
        self, credentials: OAuth2Credentials
    ) -> OAuth2Credentials:
        host = api_host(credentials)
        if credentials.refresh_token is None:
            raise ValueError("This Clover connection has no refresh token")
        refresh_token = credentials.refresh_token.get_secret_value()
        response = await self._post(
            host,
            "refresh",
            {"client_id": self.client_id, "refresh_token": refresh_token},
        )
        if response.status == 401 and _can_recover(response):
            # An earlier refresh worked, but its reply never got here. For two
            # weeks Clover trades the spent token for another new pair.
            response = await self._post(
                host,
                "recovery",
                {
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "recovery_token": refresh_token,
                },
            )
        tokens = _tokens(response, refused_code="invalid_grant")
        return credentials.model_copy(
            update={
                "access_token": tokens.access_token,
                "access_token_expires_at": tokens.access_token_expiration,
                "refresh_token": tokens.refresh_token,
                "refresh_token_expires_at": tokens.refresh_token_expiration,
            }
        )

    async def revoke_tokens(self, credentials: OAuth2Credentials) -> bool:
        """Clover has no way to revoke a token. Access ends for good when the
        business removes the app in Clover's App Market."""
        return False

    @staticmethod
    async def _post(
        host: str,
        action: Literal["token", "refresh", "recovery"],
        body: dict[str, str],
    ) -> Response:
        # Once: a code and a refresh token each work a single time.
        requests = Requests(raise_for_status=False, retry_max_attempts=1)
        try:
            return await requests.post(
                f"https://{host}/oauth/v2/{action}",
                json=body,
                timeout=TIMEOUT,
                # The body carries a secret or a token; a redirect would resend it.
                allow_redirects=False,
            )
        except (ClientError, TimeoutError, UnresolvableHostError):
            raise HTTPServerError(
                "Clover's sign-in service did not answer. Try again.", 504
            ) from None


class _Tokens(BaseModel):
    # A malformed reply must not copy its tokens into a validation error.
    model_config = ConfigDict(hide_input_in_errors=True)

    access_token: SecretStr = Field(min_length=1)
    access_token_expiration: int = Field(gt=0)
    refresh_token: SecretStr = Field(min_length=1)
    refresh_token_expiration: int | None = None


async def _connected_merchant(credentials: OAuth2Credentials) -> MerchantRecord:
    """The business the person picked. The token reply does not name it."""
    try:
        async with timeout(BUSINESS_LOOKUP_SECONDS):
            return await get_merchant(CloverAPI(credentials))
    except TimeoutError:
        raise HTTPServerError(
            "Clover signed you in but did not say which business it was. Try again.",
            504,
        ) from None
    except CloverError as e:
        raise CloverError(
            "Clover signed you in but would not open the business. An "
            "administrator should check that the Clover app asks for the Read "
            "merchant permission.",
            e.status_code,
        ) from None


def _can_recover(response: Response) -> bool:
    return response.headers.get("X-Clover-Recovery-Available", "").lower() == "true"


def _tokens(response: Response, refused_code: str | None = None) -> _Tokens:
    """The new pair, or an error that never quotes the reply, which reaches the
    user and the logs. Clover gives no OAuth error code, so a 401 is reported
    under `refused_code`; "invalid_grant" makes the platform ask for a
    reconnect."""
    if response.status >= 500:
        raise HTTPServerError(
            f"Clover's sign-in service failed (HTTP {response.status}). "
            "Try again in a few minutes.",
            response.status,
        )
    if not response.ok:
        raise OAuthTokenRequestError(
            "Clover",
            status_code=response.status,
            error_code=refused_code if response.status == 401 else None,
        )
    try:
        return _Tokens.model_validate_json(response.content)
    except ValidationError:
        raise HTTPServerError(
            "Clover sent a sign-in reply without usable tokens. Try again.", 502
        ) from None
