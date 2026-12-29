"""OAuth providers whose sign-in lives on each account's own server.

Most providers sign everyone in at one fixed URL. Some host one account per
server, as Zendesk does at ``<subdomain>.zendesk.com``, and their authorize and
token URLs are that server's. For those:

- the login names the server, and the provider's own rule (``parse_server``)
  checks it before anything is sent there;
- the route binds a copy of the handler to it (``for_server``), so the login
  URL and the code exchange keep the signatures every handler has;
- the state token carries the server to the callback, which binds it again;
- the credential keeps it in ``metadata["server"]``, where refresh and revoke
  read it back through the same rule.
"""

import copy
from abc import abstractmethod
from typing import Any, Self

from backend.data.model import OAuth2Credentials
from backend.integrations.oauth.base import BaseOAuthHandler

SERVER_METADATA_KEY = "server"


class ServerScopedOAuthHandler(BaseOAuthHandler):
    # None on the handler the registry builds; set on a copy by for_server().
    server: str | None = None

    @classmethod
    @abstractmethod
    def parse_server(cls, server: str) -> str:
        """The account's host from what a person typed or pasted, or a
        ``ValueError`` that says what to enter instead."""

    def for_server(self, server: str) -> Self:
        """A copy of this handler bound to one account's server."""
        bound = copy.copy(self)
        bound.server = self.parse_server(server)
        return bound

    def bound_server(self) -> str:
        if self.server is None:
            raise ValueError(
                f"{self.PROVIDER_NAME} sign-in needs the account's server; bind "
                "the handler with for_server() first"
            )
        return self.server

    @classmethod
    def credentials_server(cls, credentials: OAuth2Credentials) -> str:
        """The server a stored credential was granted on, checked again."""
        return cls.parse_server(stored_server(credentials.metadata) or "")


def bind_server(
    handler: BaseOAuthHandler, provider: str, server: str | None
) -> tuple[BaseOAuthHandler, str | None]:
    """The handler a login or code exchange runs with, and the server it is
    bound to. A server-scoped provider needs one, checked by its own rule;
    every other provider refuses one and runs as it always has. A
    ``ValueError`` says what to enter."""
    if not isinstance(handler, ServerScopedOAuthHandler):
        if server is not None:
            raise ValueError(f"Signing in to {provider} takes no server.")
        return handler, None
    bound = handler.for_server(server or "")
    return bound, bound.bound_server()


def stored_server(metadata: dict[str, Any] | None) -> str | None:
    value = (metadata or {}).get(SERVER_METADATA_KEY)
    return value if isinstance(value, str) else None
