"""A provider that signs in on each account's own server needs the connect
step to ask for that server first, and the frontend names those providers
itself: a backend-only addition would get no address field."""

import re
from pathlib import Path

from backend.blocks import load_every_block
from backend.integrations.oauth.server_scoped import ServerScopedOAuthHandler
from backend.integrations.providers import provider_key

CONNECT_STEP_RULES = (
    Path(__file__).resolve().parents[4]
    / "frontend/src/components/contextual/OAuthServerField/helpers.ts"
)


def _handlers(cls: type) -> set[type]:
    found: set[type] = set()
    for sub in cls.__subclasses__():
        found |= {sub, *_handlers(sub)}
    return found


def test_every_provider_with_a_server_per_account_has_an_address_step():
    load_every_block()  # imports every SDK provider's handler
    servers_per_account = {
        provider_key(handler.PROVIDER_NAME)
        for handler in _handlers(ServerScopedOAuthHandler)
        # Test modules define stand-in handlers of their own.
        if not handler.__module__.endswith("_test")
    }

    rules = re.search(
        r"const OAUTH_SERVER_RULES[^=]*= \{\n(.*?)\n\};",
        CONNECT_STEP_RULES.read_text(),
        re.DOTALL,
    )
    assert rules, "helpers.ts no longer defines OAUTH_SERVER_RULES"
    with_address_step = set(re.findall(r"^  (\w+): \{", rules.group(1), re.MULTILINE))

    assert servers_per_account == with_address_step
    assert "zendesk" in servers_per_account
