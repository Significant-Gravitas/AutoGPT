import logging
import re
from abc import ABC, abstractmethod
from time import time
from typing import ClassVar, Optional

from backend.data.model import OAuth2Credentials
from backend.integrations.providers import ProviderName

logger = logging.getLogger(__name__)


class BaseOAuthHandler(ABC):
    # --8<-- [start:BaseOAuthHandler1]
    PROVIDER_NAME: ClassVar[ProviderName | str]
    DEFAULT_SCOPES: ClassVar[list[str]] = []
    # --8<-- [end:BaseOAuthHandler1]
    # True when a refresh makes the old refresh token worthless; such refreshes
    # always run under the credential lock, even for lock-free callers.
    ROTATES_REFRESH_TOKEN: ClassVar[bool] = False

    @abstractmethod
    # --8<-- [start:BaseOAuthHandler2]
    def __init__(self, client_id: str, client_secret: str, redirect_uri: str): ...

    # --8<-- [end:BaseOAuthHandler2]

    @abstractmethod
    # --8<-- [start:BaseOAuthHandler3]
    def get_login_url(
        self, scopes: list[str], state: str, code_challenge: Optional[str]
    ) -> str:
        # --8<-- [end:BaseOAuthHandler3]
        """Constructs a login URL that the user can be redirected to"""
        ...

    @abstractmethod
    # --8<-- [start:BaseOAuthHandler4]
    async def exchange_code_for_tokens(
        self, code: str, scopes: list[str], code_verifier: Optional[str]
    ) -> OAuth2Credentials:
        # --8<-- [end:BaseOAuthHandler4]
        """Exchanges the acquired authorization code from login for a set of tokens"""
        ...

    @abstractmethod
    # --8<-- [start:BaseOAuthHandler5]
    async def _refresh_tokens(
        self, credentials: OAuth2Credentials
    ) -> OAuth2Credentials:
        # --8<-- [end:BaseOAuthHandler5]
        """Implements the token refresh mechanism"""
        ...

    @abstractmethod
    # --8<-- [start:BaseOAuthHandler6]
    async def revoke_tokens(self, credentials: OAuth2Credentials) -> bool:
        # --8<-- [end:BaseOAuthHandler6]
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
