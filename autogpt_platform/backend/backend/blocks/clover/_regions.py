"""Which Clover server a business is on.

https://docs.clover.com/dev/docs/use-oauth#sandbox-and-production-environment-urls
Each region has its own sign-in and API hosts, and a business exists on one of
them only. The sandbox is one more server, with its own app keys;
CLOVER_USE_SANDBOX says whether the configured keys belong to it. A connection
keeps the sign-in host it was made on, so its token never reaches another one.
"""

import os
from urllib.parse import urlsplit

from backend.integrations.oauth.server_scoped import stored_server
from backend.sdk import OAuth2Credentials

SANDBOX = "sandbox.dev.clover.com"
NORTH_AMERICA = "www.clover.com"
EUROPE = "www.eu.clover.com"
LATIN_AMERICA = "www.la.clover.com"
API_HOSTS = {
    SANDBOX: "apisandbox.dev.clover.com",
    NORTH_AMERICA: "api.clover.com",
    EUROPE: "api.eu.clover.com",
    LATIN_AMERICA: "api.la.clover.com",
}
# https://docs.clover.com/dev/docs/multiple-markets
# Mobile numbers in Argentina and Mexico can have one more digit after the code.
_COUNTRY_CODES = {
    SANDBOX: ("1",),
    NORTH_AMERICA: ("1",),
    EUROPE: ("44", "353", "43", "49", "31"),
    LATIN_AMERICA: ("54", "549", "55", "52", "521"),
}
_ENTER_ADDRESS = (
    "Leave the Clover address empty for a business in the US or Canada. For "
    "Europe enter www.eu.clover.com, and for Latin America www.la.clover.com."
)


def uses_sandbox() -> bool:
    flag = os.getenv("CLOVER_USE_SANDBOX", "").strip().lower()
    return flag in {"1", "true", "yes", "on"}


def account_server(text: str) -> str:
    """The sign-in host from what a person typed or pasted: nothing, for North
    America, or the address of any page of their Clover dashboard."""
    text = text.strip()
    try:
        host = urlsplit(text if "://" in text else f"https://{text}").hostname or ""
    except ValueError:
        raise ValueError(_ENTER_ADDRESS) from None
    if not text:
        host = NORTH_AMERICA
    server = next((known for known in API_HOSTS if host in _spellings(known)), None)
    if server is None:
        raise ValueError(_ENTER_ADDRESS)
    if uses_sandbox():
        return SANDBOX
    if server == SANDBOX:
        raise ValueError(
            f"That is Clover's test sandbox, not a real business. {_ENTER_ADDRESS}"
        )
    return server


def connected_server(credentials: OAuth2Credentials) -> str | None:
    """The server a connection was made on; None when the configured app keys
    do not belong to it."""
    server = stored_server(credentials.metadata)
    if server not in API_HOSTS or (server == SANDBOX) != uses_sandbox():
        return None
    return server


def country_codes(credentials: OAuth2Credentials) -> tuple[str, ...]:
    """The calling codes of the countries on the connection's server."""
    return _COUNTRY_CODES.get(stored_server(credentials.metadata) or "", ())


def _spellings(server: str) -> set[str]:
    return {server, server.removeprefix("www."), API_HOSTS[server]}
