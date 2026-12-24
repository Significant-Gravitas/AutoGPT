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
    get_supported_auth_types,
)
from backend.blocks import load_all_blocks

logger = logging.getLogger(__name__)


def known_providers() -> dict[str, str | None]:
    """The providers this environment can connect, as ``{id: description}``.

    Mirrors the ``/providers`` endpoint: block modules must be imported
    before AutoRegistry knows about SDK-registered providers.
    ``load_all_blocks`` is ``@cached``, so the two jobs that share this
    helper also share one import pass rather than each paying for it.

    A provider that declares no way to connect is left out. An OAuth-only
    provider such as QuickBooks or Zendesk registers its name even where its
    client id and secret are unset, but there it offers no sign-in and its
    blocks are off, so recommending it would send the user to a dead end.
    """
    try:
        load_all_blocks()
    except Exception as e:  # static providers still work
        logger.warning("Brain dump: block load failed: %s", e)
    return {
        name: get_provider_description(name)
        for name in get_all_provider_names()
        if get_supported_auth_types(name)
    }


def provider_lines(providers: dict[str, str | None]) -> str:
    """``providers`` as one ``- id: description`` line each."""
    return "\n".join(
        f"- {name}: {description}" if description else f"- {name}"
        for name, description in providers.items()
    )
