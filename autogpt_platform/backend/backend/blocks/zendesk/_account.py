"""Which Zendesk account a connection is for.

One rule for every step that names the account's server: the sign-in (the
login route checks it before sending anyone to Zendesk), the connection the
callback saves, and each API request a block makes. The frontend's
``normalizeZendeskServer`` (``OAuthServerField/helpers.ts``) mirrors it for
instant feedback; ``_account_test.py`` checks that its name pattern and list
of Zendesk's own sites match these.
"""

import re
from urllib.parse import urlsplit

_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?")
_DOMAIN = ".zendesk.com"
_ENTER_ADDRESS = (
    "Enter your Zendesk account's address, like yourcompany.zendesk.com, or just "
    "yourcompany."
)

# Zendesk's own sites under zendesk.com, which are not anyone's account.
ZENDESK_OWN_SUBDOMAINS = frozenset(
    {
        "api",
        "apps",
        "assets",
        "blog",
        "community",
        "developer",
        "developers",
        "help",
        "marketplace",
        "mcp",
        "partners",
        "static",
        "status",
        "support",
        "www",
        "zis",
    }
)


def account_host(server: str | None) -> str:
    """The account's host, ``yourcompany.zendesk.com``, from what a person
    typed or pasted: ``yourcompany``, ``yourcompany.zendesk.com``, or the
    address of any page of it (``https://yourcompany.zendesk.com/agent/...``).

    Anything else is refused with a ``ValueError`` that says what to enter:
    another domain, a deeper subdomain, a port other than 443, a user or
    password in the address, ``http``, and Zendesk's own sites. The host it
    returns passes this rule again unchanged.
    """
    text = (server or "").strip()
    try:
        parts = urlsplit(text if "://" in text else f"https://{text}")
        port = parts.port
    except ValueError:  # an unparsable address or port
        raise ValueError(_ENTER_ADDRESS) from None
    label = (parts.hostname or "").removesuffix(_DOMAIN)
    if (
        parts.scheme.lower() != "https"
        or "@" in parts.netloc
        or "\\" in parts.netloc
        or port not in (None, 443)
        or not _LABEL.fullmatch(label)
    ):
        raise ValueError(_ENTER_ADDRESS)
    if label in ZENDESK_OWN_SUBDOMAINS:
        raise ValueError(
            f"{label}{_DOMAIN} is Zendesk's own site, not an account. Enter your "
            "company's Zendesk address, like yourcompany.zendesk.com."
        )
    return f"{label}{_DOMAIN}"
