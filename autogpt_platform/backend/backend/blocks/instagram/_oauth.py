"""Sign-in for the Instagram API with Unified Login.

https://developers.facebook.com/documentation/instagram-platform/instagram-api-with-unified-login

People log in with Instagram or Facebook, pick a business portfolio and share one or
more of its Instagram accounts. The permissions asked for are not in the login URL:
they belong to a configuration in Meta's App Dashboard, which the URL names. So does
the token's lifetime, which is forever unless the configuration says otherwise.
"""

import os
from enum import Enum
from typing import ClassVar
from urllib.parse import urlencode

from pydantic import Field, SecretStr

from backend.integrations.oauth.base import SignInAdvice
from backend.integrations.oauth.refresh_failure import OAuthTokenRequestError
from backend.sdk import BaseOAuthHandler, OAuth2Credentials, ProviderName

from ._accounts import InstagramAccount
from ._api import GRAPH_URL, MAX_SCAN_PAGES, ApiModel, Page, parse_reply, send_request
from ._errors import raise_for_error

CONFIG_ID_ENV_VAR = "INSTAGRAM_CONFIG_ID"

LOGIN_URL = "https://www.facebook.com/dialog/oauth"
CODE_EXCHANGE_URL = f"{GRAPH_URL}/oauth/access_token"
INSPECT_TOKEN_URL = f"{GRAPH_URL}/debug_token"
ACCOUNTS_URL = f"{GRAPH_URL}/me/assigned_instagram_accounts"

HANDLES_IN_TITLE = 3


class InstagramScope(str, Enum):
    BASIC = "instagram_basic"
    MANAGE_COMMENTS = "instagram_manage_comments"
    MANAGE_MESSAGES = "instagram_manage_messages"


SCOPES = [scope.value for scope in InstagramScope]


class InstagramOAuthHandler(BaseOAuthHandler):
    PROVIDER_NAME = ProviderName("instagram")
    DEFAULT_SCOPES: ClassVar[list[str]] = SCOPES

    def __init__(self, client_id: str, client_secret: str, redirect_uri: str):
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri
        self.config_id = os.getenv(CONFIG_ID_ENV_VAR, "")

    def get_login_url(
        self, scopes: list[str], state: str, code_challenge: str | None
    ) -> str:
        """`scopes` has no say: the configuration asks for all of its permissions."""
        params = {
            "client_id": self.client_id,
            "config_id": self.config_id,
            "redirect_uri": self.redirect_uri,
            "response_type": "code",
            "override_default_response_type": "true",
            "display": "popup",
            # Without it, somebody signed in to Facebook is never offered Instagram.
            "prompt": "login",
            "state": state,
        }
        return f"{LOGIN_URL}?{urlencode(params)}"

    async def exchange_code_for_tokens(
        self, code: str, scopes: list[str], code_verifier: str | None
    ) -> OAuth2Credentials:
        token = await self._exchange(code)
        details = await self._inspect(token)
        accounts = await _shared_accounts(token)
        return OAuth2Credentials(
            provider=self.PROVIDER_NAME,
            title=_title(accounts),
            # The accounts' IDs, as a handle can change. Sign-ins with the same
            # username merge into one connection, which keeps its old title, so
            # sharing other accounts has to make a new one.
            username=",".join(sorted(account.id for account in accounts)),
            access_token=token,
            access_token_expires_at=details.expires_at or None,
            scopes=[scope for scope in SCOPES if scope in details.scopes],
            metadata={"accounts": [account.model_dump() for account in accounts]},
        )

    async def _refresh_tokens(
        self, credentials: OAuth2Credentials
    ) -> OAuth2Credentials:
        """Only reached when the configuration makes tokens that expire. Renewing one
        takes the business_management permission, which the blocks don't need, so the
        platform is told to ask for a new sign-in."""
        raise OAuthTokenRequestError(
            "Instagram", status_code=401, error_code="invalid_grant"
        )

    async def revoke_tokens(self, credentials: OAuth2Credentials) -> bool:
        """Meta documents no way to revoke these tokens. The owner removes the app in
        Business settings, under Integrations, Connected apps."""
        return False

    async def _exchange(self, code: str) -> SecretStr:
        response = await send_request(
            "GET",
            CODE_EXCHANGE_URL,
            params={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "redirect_uri": self.redirect_uri,
                "code": code,
            },
        )
        raise_for_error(response)
        return parse_reply(_Token, response).access_token

    async def _inspect(self, token: SecretStr) -> "_TokenDetails":
        """What the person allowed, which the code exchange doesn't say."""
        response = await send_request(
            "GET",
            INSPECT_TOKEN_URL,
            params={
                "input_token": token.get_secret_value(),
                "access_token": f"{self.client_id}|{self.client_secret}",
            },
        )
        raise_for_error(response)
        return parse_reply(_Inspection, response).data


class _Token(ApiModel):
    access_token: SecretStr = Field(min_length=1)


class _TokenDetails(ApiModel):
    scopes: list[str]
    # 0 for a token that never expires.
    expires_at: int = 0


class _Inspection(ApiModel):
    data: _TokenDetails


async def _shared_accounts(token: SecretStr) -> list[InstagramAccount]:
    accounts: list[InstagramAccount] = []
    params = {"fields": "id,username", "limit": "100"}
    for _ in range(MAX_SCAN_PAGES):
        response = await send_request(
            "GET",
            ACCOUNTS_URL,
            headers={"Authorization": f"Bearer {token.get_secret_value()}"},
            params=params,
        )
        raise_for_error(response)
        page = parse_reply(Page[InstagramAccount], response)
        accounts += page.data
        if page.next_cursor is None:
            break
        params = {**params, "after": page.next_cursor}
    if not accounts:
        raise SignInAdvice(
            "No Instagram account was shared. Connect Instagram again, pick the "
            "business portfolio that has your business or creator account, and "
            "select the account."
        )
    return accounts


def _title(accounts: list[InstagramAccount]) -> str:
    title = ", ".join(account.handle for account in accounts[:HANDLES_IN_TITLE])
    more = len(accounts) - HANDLES_IN_TITLE
    return f"{title} and {more} more" if more > 0 else title
