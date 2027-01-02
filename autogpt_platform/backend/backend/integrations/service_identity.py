"""The service behind a provider, a catalog server or a stored credential.

A vendor can be reachable two ways, as a block provider ("linear") and as an
MCP server ("mcp_linear"), and a stored MCP credential names neither: it is
``provider="mcp"`` plus a server URL.  Every listing that groups, de-dupes or
draws a logo needs the same answer to "which service is this", so it is
computed here and nowhere else.
"""

import logging
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict

from backend.data.model import Credentials, OAuth2Credentials, provider_label
from backend.integrations.mcp_catalog import (
    MCPCatalogEntry,
    get_mcp_catalog_entry_for_url,
)
from backend.integrations.providers import ProviderName, canonical_provider

logger = logging.getLogger(__name__)

UNKNOWN_MCP_SERVICE = "mcp:unknown"

_warned_credential_ids: set[str] = set()

# Where ``str.title()`` gets a provider's name wrong.
_PROVIDER_NAMES = {
    "github": "GitHub",
    "gitlab": "GitLab",
    "hubspot": "HubSpot",
    "linkedin": "LinkedIn",
    "openai": "OpenAI",
    "youtube": "YouTube",
}


class ServiceIdentity(BaseModel):
    model_config = ConfigDict(frozen=True)

    service: str
    name: str | None = None
    icon: str | None = None
    # A skill names an MCP service by its catalog entry ("mcp_amplitude"),
    # which a stored sign-in's provider ("mcp") never equals.
    catalog_entry: str | None = None


def catalog_slug(entry: MCPCatalogEntry) -> str:
    return entry.name.removeprefix("mcp_")


def service_for_provider(provider: str) -> ServiceIdentity:
    """A block provider is its own service; its logo is filed under its slug."""
    slug = canonical_provider(provider)
    if slug == ProviderName.MICROSOFT_365_COPILOT.value:
        # Copilot connections made before Microsoft's were combined into one.
        return ServiceIdentity(service="microsoft", icon="microsoft")
    return ServiceIdentity(service=slug, icon=slug)


def service_for_catalog_entry(entry: MCPCatalogEntry) -> ServiceIdentity:
    server = entry.mcp_server
    return ServiceIdentity(
        service=server.provider or catalog_slug(entry),
        name=entry.display_name,
        icon=server.icon_id,
        catalog_entry=entry.name,
    )


def service_for_credential(credential: Credentials) -> ServiceIdentity:
    provider = canonical_provider(credential.provider)
    if provider != ProviderName.MCP.value or not isinstance(
        credential, OAuth2Credentials
    ):
        return service_for_provider(provider)
    url = (credential.metadata or {}).get("mcp_server_url")
    if not isinstance(url, str) or not url.strip():
        _warn_once(credential.id, "has no server URL")
        return ServiceIdentity(service=UNKNOWN_MCP_SERVICE)
    entry = get_mcp_catalog_entry_for_url(url)
    if entry is not None:
        return service_for_catalog_entry(entry)
    host = _hostname(url)
    if host is None:
        _warn_once(credential.id, "has an unparseable server URL")
        return ServiceIdentity(service=UNKNOWN_MCP_SERVICE)
    return ServiceIdentity(service=f"mcp:{host}", name=host)


def provider_name(provider: str | None) -> str:
    """What people call a block provider, for a sentence they read."""
    if not provider:
        return "a connected service"
    if (label := provider_label(provider)) != provider:
        return label
    return _PROVIDER_NAMES.get(provider, provider.replace("_", " ").title())


def credential_display_name(credential: Credentials) -> str:
    """What to call a stored credential when listing it beside others.

    Most OAuth sign-ins (Google, GitHub, Discord, Reddit, X, Todoist) store no
    title, only the account's email or handle, so falling back to the provider
    alone would list every account for that provider under the same name.
    """
    if credential.title:
        return credential.title
    if isinstance(credential, OAuth2Credentials) and credential.username:
        return credential.username
    return str(credential.provider)


def _warn_once(credential_id: str, reason: str) -> None:
    if credential_id in _warned_credential_ids:
        return
    _warned_credential_ids.add(credential_id)
    logger.warning("MCP credential %s %s", credential_id, reason)


def _hostname(url: str) -> str | None:
    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        return None
    return parsed.hostname or None
