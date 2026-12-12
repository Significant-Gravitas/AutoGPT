"""Whether this process holds a lease it is asked for (`backend.data.lease_mode`),
and whether a request's barrier takes the locks (`request_needs_locks`).

Under ``team_orgs`` a lease is held when a resource it covers is in a team
org. Its caller names the org: a resource lease and a multi-scope lease name
theirs already, and the graph attachment, alert condition and store listing
version leases take ``organization_ids`` from callers that know them (the
run's or the chat's org, a notification's scopes). Whether an org is a team
org comes from a cache every process shares (`is_team_org`), so a lease reads
no database row to find out.

Whoever takes a lease can name it unheld (`backend.data.lease_mode`), and no
database manager holds a lease so named, whatever its own setting. So the
database manager's acquire calls must stay internal, reachable only by the
backend's own services: a caller from outside could take every lease unheld.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager

from autogpt_libs.auth.models import RequestContext

from backend.data.db import prisma
from backend.data.lease_mode import is_unheld, live_lease_mode
from backend.util.cache_redis import REDIS_OP_TIMEOUT_S, get_async_redis
from backend.util.settings import LiveLeaseMode

logger = logging.getLogger(__name__)

ORG_KIND_CACHE_SECONDS = 60
"""How long the shared cache keeps whether an org is a team org: twice the
30 s bound on the transaction that converts an org (`TRANSACTION_TIMEOUT`), so
the answer stored just before that transaction outlasts its commit
(`converting_to_team_org`)."""

TEAM_ORG = b"team"
PERSONAL_ORG = b"personal"


async def holds_lease(
    lease_id: str | None, organization_ids: Iterable[str | None] | None
) -> bool:
    """Whether to hold the lease *lease_id*, on resources in
    *organization_ids*: never one its caller named unheld, else as this
    process's setting says. Under ``team_orgs`` a lease whose caller names no
    orgs (None) is held; one in no org, or in personal orgs only, isn't. Its
    orgs are looked up together, so a cache that doesn't answer costs one
    timeout, not one per org (`is_team_org`)."""
    if lease_id is not None and is_unheld(lease_id):
        return False
    mode = live_lease_mode()
    if mode is not LiveLeaseMode.TEAM_ORGS:
        return mode is LiveLeaseMode.ALL
    if organization_ids is None:
        return True
    organizations = sorted({org for org in organization_ids if org})
    return any(await asyncio.gather(*(is_team_org(org) for org in organizations)))


def request_needs_locks(verified: RequestContext) -> bool:
    """Whether a request's live-tenancy barrier on a scope the request's own
    context verified (*verified*, `backend.data.request_scopes`) takes the
    locks (`backend.data.tenancy`).

    A personal org's owner takes none at the org's home or in its default
    team under ``off`` and ``team_orgs``: no change can end their access
    there, so none waits on their requests. That is the scope an account may
    act in with organizations off, and the rollout check answers from the same
    predicate (`RequestContext.in_own_personal_scope`). A non-default
    workspace of that org can be archived or left, so it takes the locks, as
    everyone else does in every mode, and as a personal org's owner does under
    ``all``. The membership was still read and checked for this request. A
    scope the request didn't verify isn't asked about here: it always takes
    the locks.
    """
    return scope_needs_locks(verified.in_own_personal_scope())


def scope_needs_locks(in_own_personal_scope: bool) -> bool:
    """`request_needs_locks`'s rule, for a request that verified whether its
    scope is the caller's own personal one some other way: the External
    API's check of a key or token (`backend.api.external.middleware`), which
    learns it as it binds the credential to the scope it acts in
    (`backend.api.org_rollout.resolve_credential_scope`)."""
    if live_lease_mode() is LiveLeaseMode.ALL:
        return True
    return not in_own_personal_scope


def holds_platform_link_lease(lease_id: str | None) -> bool:
    """A platform link is a person's, and bot chats run in its owner's
    personal org (`backend.platform_linking.chat._default_scope`), so only
    ``all`` holds its lease."""
    if lease_id is not None and is_unheld(lease_id):
        return False
    return live_lease_mode() is LiveLeaseMode.ALL


async def is_team_org(organization_id: str) -> bool:
    """Whether *organization_id* is a team org: the shared cache's answer, else
    its row's. The row's answer is stored only where no answer is stored yet,
    so one read before a conversion can't replace the answer the conversion
    stored (`converting_to_team_org`). A cache that doesn't answer in time
    costs a read of the row."""
    key = _org_kind_key(organization_id)
    try:
        async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
            stored = await (await get_async_redis()).get(key)
    except Exception as e:
        logger.warning(f"Org kind cache unanswered ({e!r}); reading the row instead")
        return await query_is_team_org(organization_id)
    if stored in (TEAM_ORG, PERSONAL_ORG):
        return stored == TEAM_ORG
    team = await query_is_team_org(organization_id)
    try:
        async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
            await (await get_async_redis()).set(
                key,
                TEAM_ORG if team else PERSONAL_ORG,
                ex=ORG_KIND_CACHE_SECONDS,
                nx=True,
            )
    except Exception as e:
        logger.warning(f"Could not cache the kind of org {organization_id}: {e!r}")
    return team


async def query_is_team_org(organization_id: str) -> bool:
    """The uncached read behind `is_team_org`."""
    org = await prisma.organization.find_unique(where={"id": organization_id})
    return org is not None and not org.isPersonal


@asynccontextmanager
async def converting_to_team_org(organization_id: str) -> AsyncIterator[None]:
    """Around the transaction that turns *organization_id* from a personal org
    into a team org: every process reads it as a team org from before that
    commits, since a member could join it at once.

    The answer is stored over any other before the transaction. If the shared
    cache doesn't take it, this raises there and nothing is converted, so no
    org turns into a team org while a process could still read it as personal.
    A process that read the row before the commit can't put its answer back
    (`is_team_org`). The answer is stored again after the commit, to last a
    full minute from then; a failure there is only logged, since the first
    still covers the commit (`ORG_KIND_CACHE_SECONDS`). An org never turns
    back, so the answer is never withdrawn. If the conversion fails, the org
    reads as a team org until the entry expires, and its leases are held
    meanwhile, as under ``all``."""
    await _store_team_org(organization_id)
    yield
    try:
        await _store_team_org(organization_id)
    except Exception as e:
        logger.warning(
            f"Could not cache org {organization_id} as converted ({e!r}); "
            "the answer stored before its conversion still holds"
        )


async def _store_team_org(organization_id: str) -> None:
    async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
        await (await get_async_redis()).set(
            _org_kind_key(organization_id), TEAM_ORG, ex=ORG_KIND_CACHE_SECONDS
        )


def _org_kind_key(organization_id: str) -> str:
    return f"live_leases:org_kind:{organization_id}"
