"""What this platform can connect, as prompt context: the live provider
registry and the MCP catalog.

Both LLM jobs need to know what this platform can actually connect to:
the recommender picks from the lists, and the greeting needs them so the
automations it proposes are ones we can really run. Shared here so the
two can never drift onto different views of them.
"""

import logging
from collections.abc import Iterable

from backend.api.features.integrations.models import (
    get_all_provider_names,
    get_provider_description,
)
from backend.api.features.mcp.oauth_registration import preregistered_client
from backend.blocks import load_all_blocks
from backend.integrations.mcp_catalog import MCPServerMetadata, get_mcp_catalog
from backend.integrations.service_identity import (
    service_for_catalog_entry,
    service_for_provider,
)
from backend.sdk.registry import AutoRegistry
from backend.util.settings import Settings

logger = logging.getLogger(__name__)
settings = Settings()


def known_providers() -> dict[str, str | None]:
    """The providers this environment can connect, as ``{id: description}``.

    Mirrors the ``/providers`` endpoint: block modules must be imported
    before AutoRegistry knows about SDK-registered providers.
    ``load_all_blocks`` is ``@cached``, so the two jobs that share this
    helper also share one import pass rather than each paying for it.

    Any provider AutoRegistry holds with no supported auth type is left out,
    since there is nothing for the user to connect. That covers an OAuth-only
    provider (QuickBooks and Zendesk among them) wherever its client id and
    secret are unset, whose blocks are off as well, and providers registered
    without any auth type at all, such as ``mcp`` and ``generic_webhook``.
    """
    try:
        load_all_blocks()
    except Exception as e:  # static providers still work
        logger.warning("Brain dump: block load failed: %s", e)
    return {
        name: get_provider_description(name)
        for name in get_all_provider_names()
        if _offers_a_way_to_connect(name)
    }


def _offers_a_way_to_connect(name: str) -> bool:
    """False only for a provider AutoRegistry holds with no auth type.

    A provider missing from AutoRegistry, such as Slack or Stripe, takes the
    credentials its blocks declare, so its absence says nothing about
    whether it can connect, and it stays.
    """
    provider = AutoRegistry.get_provider(name)
    return provider is None or bool(provider.supported_auth_types)


def catalog_services(built_in: Iterable[str]) -> dict[str, str]:
    """The MCP catalog's servers this environment can connect, as
    ``{entry name: display name}``.

    A service one of the *built_in* providers connects is left out: the
    connect screen shows both ways in on one card, so a second id for it
    would only take up a second pick.
    """
    covered = {service_for_provider(name).service for name in built_in}
    return {
        entry.name: entry.display_name
        for entry in get_mcp_catalog()
        if _can_sign_in(entry.mcp_server)
        and service_for_catalog_entry(entry).service not in covered
    }


def _can_sign_in(server: MCPServerMetadata) -> bool:
    """False where the connect screen alone can't connect the server.

    That is one with no address in the catalog, since each customer's is
    their own and has to be set up first; one with no sign-in, such as a
    vendor's public docs; and one that takes only an app registered with it
    in advance, where that app's client id and secret are unset.
    """
    if not server.server_url or server.auth_methods == ["none"]:
        return False
    app = preregistered_client(server.server_url, settings.secrets)
    return app is None or all(app) or "bearer" in server.auth_methods


def provider_lines(providers: dict[str, str | None]) -> str:
    """``providers`` as one ``- id: description`` line each."""
    return "\n".join(
        f"- {name}: {description}" if description else f"- {name}"
        for name, description in providers.items()
    )
