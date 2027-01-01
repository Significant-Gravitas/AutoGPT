"""Sign-in with Facebook Login for Business.

https://developers.facebook.com/documentation/facebook-login/facebook-login-for-business

People log in with Facebook, pick a business portfolio and share its Pages. The
permissions asked for are not in the login URL: they belong to a configuration in
Meta's App Dashboard, which the URL names. So does the token's lifetime, which is
forever unless the configuration says otherwise.
"""

import os
from enum import Enum
from typing import ClassVar
from urllib.parse import urlencode

from pydantic import Field, SecretStr

from backend.integrations.oauth.refresh_failure import OAuthTokenRequestError
from backend.sdk import BaseOAuthHandler, OAuth2Credentials, ProviderName

from ._api import GRAPH_VERSION, ApiModel, ConnectedPage, connected_pages, get
from ._errors import FacebookError

CONFIG_ID_ENV_VAR = "FACEBOOK_CONFIG_ID"
LOGIN_URL = f"https://www.facebook.com/{GRAPH_VERSION}/dialog/oauth"
NAMES_IN_TITLE = 3


class FacebookScope(str, Enum):
    SHOW_PAGES = "pages_show_list"
    READ_PAGE = "pages_read_engagement"
    READ_COMMENTS = "pages_read_user_content"
    MANAGE_COMMENTS = "pages_manage_engagement"
    MANAGE_METADATA = "pages_manage_metadata"
    MESSAGING = "pages_messaging"
    LEADS = "leads_retrieval"
    MANAGE_ADS = "ads_management"
    MANAGE_PAGE_ADS = "pages_manage_ads"


SCOPES = [scope.value for scope in FacebookScope]


class FacebookOAuthHandler(BaseOAuthHandler):
    PROVIDER_NAME = ProviderName("facebook")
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
            "state": state,
        }
        return f"{LOGIN_URL}?{urlencode(params)}"

    async def exchange_code_for_tokens(
        self, code: str, scopes: list[str], code_verifier: str | None
    ) -> OAuth2Credentials:
        token = await self._exchange(code)
        details = await self._inspect(token)
        pages = await connected_pages(token)
        if not pages:
            raise FacebookError(
                "No Facebook Page was shared. Connect Facebook again, pick the "
                "business portfolio that has your Page, and select the Page.",
                400,
            )
        return OAuth2Credentials(
            provider=self.PROVIDER_NAME,
            title=_title(pages),
            # The Pages' IDs, as a name can change. open_page() goes by them. Sign-ins
            # with the same username merge into one connection, which keeps its old
            # title, so sharing other Pages has to make a new one.
            username=",".join(sorted(page.id for page in pages)),
            access_token=token,
            access_token_expires_at=details.expires_at or None,
            scopes=[scope for scope in SCOPES if scope in details.scopes],
        )

    async def _refresh_tokens(
        self, credentials: OAuth2Credentials
    ) -> OAuth2Credentials:
        """Only reached when the configuration makes tokens that expire. Renewing one
        takes the business_management permission, which the blocks don't use, so the
        platform is told to ask for a new sign-in."""
        raise OAuthTokenRequestError(
            "Facebook", status_code=401, error_code="invalid_grant"
        )

    async def revoke_tokens(self, credentials: OAuth2Credentials) -> bool:
        """Meta documents no way to revoke these tokens. The owner removes the app in
        Business settings, under Integrations, Connected apps."""
        return False

    async def _exchange(self, code: str) -> SecretStr:
        params = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "redirect_uri": self.redirect_uri,
            "code": code,
        }
        return (await get(_Token, "oauth/access_token", params)).access_token

    async def _inspect(self, token: SecretStr) -> "_TokenDetails":
        """What the person allowed, which the code exchange doesn't say."""
        params = {
            "input_token": token.get_secret_value(),
            "access_token": f"{self.client_id}|{self.client_secret}",
        }
        return (await get(_Inspection, "debug_token", params)).data


class _Token(ApiModel):
    access_token: SecretStr = Field(min_length=1)


class _TokenDetails(ApiModel):
    scopes: list[str]
    # 0 for a token that never expires.
    expires_at: int = 0


class _Inspection(ApiModel):
    data: _TokenDetails


def _title(pages: list[ConnectedPage]) -> str:
    title = ", ".join(page.name or page.id for page in pages[:NAMES_IN_TITLE])
    more = len(pages) - NAMES_IN_TITLE
    return f"{title} and {more} more" if more > 0 else title
