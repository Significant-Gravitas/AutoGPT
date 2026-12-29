from time import time
from typing import ClassVar, Optional
from urllib.parse import urlencode

from backend.data.model import Credentials, OAuth2Credentials
from backend.integrations.providers import ProviderName, provider_key
from backend.util.request import Requests

from .base import BaseOAuthHandler, parse_granted_scopes
from .refresh_failure import OAuthTokenRequestError

# Metadata key for the client ID of the app a stored sign-in came from.
GITHUB_CLIENT_ID_KEY = "github_client_id"
# GitHub App user tokens start with this; OAuth App and personal tokens do not.
_APP_TOKEN_PREFIX = "ghu_"


def is_github_app_token(credentials: Credentials) -> bool:
    return isinstance(credentials, OAuth2Credentials) and (
        credentials.access_token.get_secret_value().startswith(_APP_TOKEN_PREFIX)
    )


def from_another_github_app(
    new: OAuth2Credentials, existing: OAuth2Credentials
) -> bool:
    """True when *new* is a GitHub App sign-in and *existing* did not come from
    the same app. It reaches only that app's installs, so equal scope lists
    don't show that it covers *existing*."""
    if not is_github_app_token(new):
        return False
    issuer = existing.metadata.get(GITHUB_CLIENT_ID_KEY)
    if issuer is None and is_github_app_token(existing) and not existing.scopes:
        # Saved before the issuer was recorded, and offered to no block.
        return False
    return issuer != new.metadata.get(GITHUB_CLIENT_ID_KEY)


class GitHubOAuthHandler(BaseOAuthHandler):
    """
    Based on the documentation at:
    - [Authorizing OAuth apps - GitHub Docs](https://docs.github.com/en/apps/oauth-apps/building-oauth-apps/authorizing-oauth-apps)
    - [Refreshing user access tokens - GitHub Docs](https://docs.github.com/en/apps/creating-github-apps/authenticating-with-a-github-app/refreshing-user-access-tokens)

    Notes:
    - By default, token expiration is disabled on GitHub Apps. This means the access
      token doesn't expire and no refresh token is returned by the authorization flow.
    - When token expiration gets enabled, any existing tokens will remain non-expiring.
    - When token expiration gets disabled, token refreshes will return a non-expiring
      access token *with no refresh token*.
    """  # noqa

    PROVIDER_NAME = ProviderName.GITHUB
    # GitHub App refresh tokens are single-use; OAuth App tokens never refresh.
    ROTATES_REFRESH_TOKEN: ClassVar[bool] = True
    # Ending the whole grant is another endpoint (``/applications/{id}/grant``).
    REVOKES_ONE_TOKEN: ClassVar[bool] = True

    def __init__(self, client_id: str, client_secret: str, redirect_uri: str):
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri
        self.auth_base_url = "https://github.com/login/oauth/authorize"
        self.token_url = "https://github.com/login/oauth/access_token"
        self.revoke_url = "https://api.github.com/applications/{client_id}/token"

    def get_login_url(
        self, scopes: list[str], state: str, code_challenge: Optional[str]
    ) -> str:
        params = {
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "scope": " ".join(scopes),
            "state": state,
        }
        return f"{self.auth_base_url}?{urlencode(params)}"

    async def exchange_code_for_tokens(
        self, code: str, scopes: list[str], code_verifier: Optional[str]
    ) -> OAuth2Credentials:
        return await self._request_tokens(
            {"code": code, "redirect_uri": self.redirect_uri},
            requested_scopes=scopes,
        )

    async def revoke_tokens(self, credentials: OAuth2Credentials) -> bool:
        if not credentials.access_token:
            raise ValueError("No access token to revoke")

        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

        await Requests().delete(
            url=self.revoke_url.format(client_id=self.client_id),
            auth=(self.client_id, self.client_secret),
            headers=headers,
            json={"access_token": credentials.access_token.get_secret_value()},
        )
        return True

    async def _refresh_tokens(
        self, credentials: OAuth2Credentials
    ) -> OAuth2Credentials:
        if not credentials.refresh_token:
            return credentials

        return await self._request_tokens(
            {
                "refresh_token": credentials.refresh_token.get_secret_value(),
                "grant_type": "refresh_token",
            },
            current_credentials=credentials,
        )

    async def _request_tokens(
        self,
        params: dict[str, str],
        current_credentials: Optional[OAuth2Credentials] = None,
        requested_scopes: Optional[list[str]] = None,
    ) -> OAuth2Credentials:
        request_body = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            **params,
        }
        headers = {"Accept": "application/json"}
        response = await Requests().post(
            self.token_url, data=request_body, headers=headers
        )
        token_data: dict = response.json()
        if "access_token" not in token_data:
            # GitHub reports token errors (bad_refresh_token, ...) in a 200 body.
            error = token_data.get("error")
            raise OAuthTokenRequestError(
                provider_key(self.PROVIDER_NAME),
                status_code=response.status,
                error_code=error if isinstance(error, str) else None,
            )

        if not current_credentials and self._app_serves_none_of(
            token_data, requested_scopes
        ):
            raise ValueError(
                "A GitHub App sign-in can't provide the access this needs "
                f"({', '.join(requested_scopes or [])}). "
                "Use a personal access token instead."
            )

        username = await self._request_username(token_data["access_token"])

        now = int(time())
        new_credentials = OAuth2Credentials(
            provider=self.PROVIDER_NAME,
            title=current_credentials.title if current_credentials else None,
            username=username,
            access_token=token_data["access_token"],
            # GitHub App refresh responses carry an empty `scope`, so on refresh
            # the existing record is the only description of the grant.
            scopes=parse_granted_scopes(
                token_data.get("scope"),
                fallback=(
                    current_credentials.scopes
                    if current_credentials
                    else self._app_token_scopes(token_data, requested_scopes)
                ),
            ),
            # Refresh token and expiration intervals are only given if token expiration
            # is enabled in the GitHub App's settings.
            refresh_token=token_data.get("refresh_token"),
            access_token_expires_at=(
                now + expires_in
                if (expires_in := token_data.get("expires_in", None))
                else None
            ),
            refresh_token_expires_at=(
                now + expires_in
                if (expires_in := token_data.get("refresh_token_expires_in", None))
                else None
            ),
            metadata={
                **(current_credentials.metadata if current_credentials else {}),
                GITHUB_CLIENT_ID_KEY: self.client_id,
            },
        )
        if current_credentials:
            new_credentials.id = current_credentials.id
        return new_credentials

    # The scopes the installer's GitHub App grant can serve: Contents, Issues,
    # Pull requests, Webhooks, Checks, Commit statuses, Discussions and
    # Workflows (read and write), Administration and Metadata (read), and the
    # Starring account permission. Keep this in step with the permission list in
    # installer/setup-autogpt.sh and docs/platform/installer.md. A user token
    # cannot use OAuth scopes outside it (notifications, …).
    _APP_TOKEN_SCOPES = frozenset(
        {"repo", "public_repo", "repo:status", "read:user", "user:email"}
    )

    @staticmethod
    def _app_token_scopes(
        token_data: dict, requested_scopes: Optional[list[str]]
    ) -> list[str]:
        """The scopes to record for a first-time GitHub App sign-in.

        A GitHub App user token (`ghu_...`) comes back with no scopes at all:
        what it can reach is set by the app's permissions and by the repos the
        app is installed on. Recording only the requested scopes the app can
        serve keeps a credential from being offered to a block it cannot run.
        A sign-in that asks for none (from Settings) reaches just as much, so
        it records all the app serves. An OAuth App token reports its real
        scopes, which are kept.
        """
        if not GitHubOAuthHandler._is_app_token(token_data):
            return []
        return [
            scope
            for scope in (
                requested_scopes or sorted(GitHubOAuthHandler._APP_TOKEN_SCOPES)
            )
            if scope in GitHubOAuthHandler._APP_TOKEN_SCOPES
        ]

    @staticmethod
    def _app_serves_none_of(
        token_data: dict, requested_scopes: Optional[list[str]]
    ) -> bool:
        """True for an App token when scopes were asked for and it can serve
        none: saving it would only add an empty connection on each retry."""
        return (
            bool(requested_scopes)
            and GitHubOAuthHandler._is_app_token(token_data)
            and not GitHubOAuthHandler._app_token_scopes(token_data, requested_scopes)
        )

    @staticmethod
    def _is_app_token(token_data: dict) -> bool:
        return str(token_data.get("access_token", "")).startswith(_APP_TOKEN_PREFIX)

    async def _request_username(self, access_token: str) -> str | None:
        url = "https://api.github.com/user"
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {access_token}",
            "X-GitHub-Api-Version": "2022-11-28",
        }

        response = await Requests().get(url, headers=headers)

        if not response.ok:
            return None

        # Get the login (username)
        resp = response.json()
        return resp.get("login")
