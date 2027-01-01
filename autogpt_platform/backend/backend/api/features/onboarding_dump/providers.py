"""The live integration registry, as prompt context.

Both LLM jobs need to know what this platform can actually connect to:
the recommender picks from the list, and the greeting needs it so the
automations it proposes are ones we can really run. Shared here so the
two can never drift onto different views of the registry.
"""

import logging

from backend.api.features.integrations.models import (
    get_all_provider_names,
    get_provider_description,
)
from backend.blocks import load_all_blocks
from backend.sdk.registry import AutoRegistry

logger = logging.getLogger(__name__)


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


def provider_lines(providers: dict[str, str | None]) -> str:
    """``providers`` as one ``- id: description`` line each."""
    return "\n".join(
        f"- {name}: {description}" if description else f"- {name}"
        for name, description in providers.items()
    )
