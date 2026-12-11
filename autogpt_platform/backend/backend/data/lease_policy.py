"""Whether this process holds a lease it is asked for (`backend.data.lease_mode`).

Under ``team_orgs`` a lease is held when a resource it covers is in a team
org. Its caller names the org: a resource lease and a multi-scope lease name
theirs already, and the graph attachment, alert condition and store listing
version leases take ``organization_ids`` from callers that know them (the
run's or the chat's org, a notification's scopes). Whether an org is a team
org comes from a cache every process shares (`is_team_org`), so a lease reads
no database row to find out.
"""

import logging
from collections.abc import Iterable

from backend.data.db import prisma
from backend.data.lease_mode import is_unheld, live_lease_mode
from backend.util.cache import cached
from backend.util.settings import LiveLeaseMode

logger = logging.getLogger(__name__)

ORG_KIND_CACHE_SECONDS = 60
"""How long the shared cache keeps whether an org is a team org. An org only
turns from personal to team, by conversion, which drops its entry at once
(`forget_org_kind`)."""


async def holds_lease(
    lease_id: str | None, organization_ids: Iterable[str | None] | None
) -> bool:
    """Whether to hold the lease *lease_id*, on resources in
    *organization_ids*: never one its caller named unheld, else as this
    process's setting says. Under ``team_orgs`` a lease whose caller names no
    orgs (None) is held, as every lease was before the switch; one in no org,
    or in personal orgs only, isn't."""
    if lease_id is not None and is_unheld(lease_id):
        return False
    mode = live_lease_mode()
    if mode is not LiveLeaseMode.TEAM_ORGS:
        return mode is LiveLeaseMode.ALL
    if organization_ids is None:
        return True
    for organization_id in sorted({org for org in organization_ids if org}):
        if await is_team_org(organization_id):
            return True
    return False


def holds_platform_link_lease(lease_id: str | None) -> bool:
    """A platform link is a person's, and bot chats run in its owner's
    personal org (`backend.platform_linking.chat._default_scope`), so only
    ``all`` holds its lease."""
    if lease_id is not None and is_unheld(lease_id):
        return False
    return live_lease_mode() is LiveLeaseMode.ALL


@cached(maxsize=10_000, ttl_seconds=ORG_KIND_CACHE_SECONDS, shared_cache=True)
async def is_team_org(organization_id: str) -> bool:
    org = await prisma.organization.find_unique(where={"id": organization_id})
    return org is not None and not org.isPersonal


def forget_org_kind(organization_id: str) -> None:
    """Drop the shared entry for an org that has just stopped being personal,
    so no process treats it as personal a moment longer: a member could join
    it at once."""
    try:
        is_team_org.cache_delete(organization_id)
    except Exception:
        logger.warning(
            f"Could not drop the cached kind of org {organization_id}", exc_info=True
        )
