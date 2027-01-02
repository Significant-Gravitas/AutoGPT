import logging
import re
from abc import ABC, abstractmethod
from time import time
from typing import ClassVar, Optional

from backend.data.model import OAuth2Credentials
from backend.integrations.providers import ProviderName

logger = logging.getLogger(__name__)


# What the person signing in reads, in the app. Why it went wrong is in the log.
SIGN_IN_NO_LONGER_VALID = (
    "This sign-in is no longer valid, so nothing changed. Please try again."
)
SIGN_IN_NOT_FINISHED = (
    "We couldn't finish the sign-in, so nothing changed. Please try again."
)


class SignInAdvice(ValueError):
    """Why `BaseOAuthHandler.exchange_code_for_tokens` gives no connection, when the
    person signing in can put it right themselves: the message is shown to them as it
    is, so it is a fixed sentence of ours, never a service's answer. Any other error's
    message stays in the log."""


class BaseOAuthHandler(ABC):
    PROVIDER_NAME: ClassVar[ProviderName | str]
    DEFAULT_SCOPES: ClassVar[list[str]] = []
    # True when a refresh makes the old refresh token worthless; such refreshes
    # always run under the credential lock, even for lock-free callers.
    ROTATES_REFRESH_TOKEN: ClassVar[bool] = False
    # True when `revoke_tokens` ends the one access token it is given and nothing
    # else. Elsewhere it can end every token the person's grant has, one from a newer
    # sign-in included. A provider the swap proxy serves needs it, and its old token has
    # to stop working at a refresh too (``swap_proxy/README.md``).
    REVOKES_ONE_TOKEN: ClassVar[bool] = False

    @abstractmethod
    def __init__(self, client_id: str, client_secret: str, redirect_uri: str): ...

    @abstractmethod
    def get_login_url(
        self, scopes: list[str], state: str, code_challenge: Optional[str]
    ) -> str:
        """Constructs a login URL that the user can be redirected to"""
        ...

    @abstractmethod
    async def exchange_code_for_tokens(
        self, code: str, scopes: list[str], code_verifier: Optional[str]
    ) -> OAuth2Credentials:
        """Exchanges the acquired authorization code from login for a set of tokens"""
        ...

    @abstractmethod
    async def _refresh_tokens(
        self, credentials: OAuth2Credentials
    ) -> OAuth2Credentials:
        """Implements the token refresh mechanism"""
        ...

    @abstractmethod
    async def revoke_tokens(self, credentials: OAuth2Credentials) -> bool:
        """Revokes the given token at provider,
        returns False provider does not support it"""
        ...

    async def refresh_tokens(self, credentials: OAuth2Credentials) -> OAuth2Credentials:
        if credentials.provider != self.PROVIDER_NAME:
            raise ValueError(
                f"{self.__class__.__name__} can not refresh tokens "
                f"for other provider '{credentials.provider}'"
            )
        return await self._refresh_tokens(credentials)

    async def get_access_token(self, credentials: OAuth2Credentials) -> str:
        """Returns a valid access token, refreshing it first if needed"""
        if self.needs_refresh(credentials):
            credentials = await self.refresh_tokens(credentials)
        return credentials.access_token.get_secret_value()

    def needs_refresh(self, credentials: OAuth2Credentials) -> bool:
        """Indicates whether the given tokens need to be refreshed"""
        return (
            credentials.access_token_expires_at is not None
            and credentials.access_token_expires_at < int(time()) + 300
        )

    def handle_default_scopes(self, scopes: list[str]) -> list[str]:
        """Handles the default scopes for the provider"""
        # If scopes are empty, use the default scopes for the provider
        if not scopes:
            logger.debug(f"Using default scopes for provider {str(self.PROVIDER_NAME)}")
            scopes = self.DEFAULT_SCOPES
        return scopes


def parse_granted_scopes(scope: str | None, fallback: list[str]) -> list[str]:
    """Scopes the provider says it granted, or `fallback` if it says nothing.

    Accepts either delimiter providers use: a wrong per-provider separator
    stores the whole string as one nonexistent scope.
    """
    granted = [s for s in re.split(r"[\s,]+", scope or "") if s]
    return granted or fallback
