"""Resolve saved organization identities before crossing memory boundaries."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from backend.api.org_rollout import (
    RefusalReason,
    background_start_refusal,
    count_refused_background_start,
)
from backend.data.db_accessors import (
    LiveResourceAccessGuard,
    credit_db,
    experts_db,
    memory_db,
)

from .scope import MemoryScope

logger = logging.getLogger(__name__)


async def resolve_memory_scope(
    user_id: str,
    expert_id: str | None = None,
    organization_id: str | None = None,
) -> MemoryScope:
    scope = MemoryScope.build(user_id, expert_id, organization_id)
    if organization_id is None:
        return scope
    personal_org_id = await memory_db().get_personal_memory_organization(user_id)
    if personal_org_id is None:
        raise ValueError("Personal memory organization could not be resolved")
    if organization_id == personal_org_id:
        return MemoryScope.build(user_id, expert_id)
    return scope


async def scope_for_key(
    user_id: str, expert_id: str | None, scope_key: str
) -> MemoryScope:
    """The memory scope of *user_id* (and *expert_id*) whose ``scope_key`` is
    *scope_key*: the owner's personal one, else the scope of the saved
    organization the owner's memory was written in (``MemoryScopeRegistry``).
    A record that names a scope only by its key (a ``DreamPass`` row) is
    rebuilt this way, never as the owner's personal scope. Raises
    ``ValueError`` for a key no scope of the owner has."""
    scope = MemoryScope.build(user_id, expert_id)
    if scope.scope_key == scope_key:
        return scope
    for registered in await memory_db().list_memory_scopes(user_id):
        if registered.scope_key == scope_key and registered.expert_id == expert_id:
            return registered
    raise ValueError("No memory scope of its owner has this key")


async def memory_organization_id(scope: MemoryScope) -> str:
    if scope.organization_id is not None:
        return scope.organization_id
    organization_id = await memory_db().get_personal_memory_organization(
        scope.owner_user_id
    )
    if organization_id is None:
        raise ValueError("Personal memory organization could not be resolved")
    return organization_id


async def owns_memory_scope(scope: MemoryScope) -> bool:
    if scope.expert_id is None:
        return True
    expert = await experts_db().get_expert(
        scope.owner_user_id, scope.expert_id, include_workflows=False
    )
    return expert is not None and scope == await resolve_memory_scope(
        scope.owner_user_id, scope.expert_id, expert.organization_id
    )


@asynccontextmanager
async def memory_scope_access(
    scope: MemoryScope, *, starting: bool
) -> AsyncIterator[LiveResourceAccessGuard | None]:
    """Whether background work on *scope*'s memory may run, for its owner,
    who set it up to run without them: a maintenance pass, or a phase of a
    dream pass. None when they no longer own the scope, or when their access
    to its organization is gone. Otherwise the access guard to run it under
    (``run``, with ``validated=True``: it was just checked), which stops it
    once that access goes. It holds no lock, so a membership change never
    waits for it.

    Only work *starting* in a saved organization's scope asks the
    organization rollout (`background_start_refusal`), and a refusal is
    counted. A phase of a dream pass doesn't: the pass passed the rollout
    when its batch was submitted and paid for, and work already running
    finishes. A personal scope never asks: its organization is the owner's
    pinned personal memory organization, which an account that converted its
    personal org keeps, and its own maintenance is never gated. A rollout
    that can't be read refuses the start for tonight, counted as unreadable:
    nothing has been spent yet."""
    if not await owns_memory_scope(scope):
        yield None
        return
    user_id = scope.owner_user_id
    organization_id = await memory_organization_id(scope)
    if starting and scope.organization_id is not None:
        refusal = await _start_refusal(user_id, organization_id)
        if refusal is not None:
            count_refused_background_start("memory", refusal)
            yield None
            return
    access = (user_id, organization_id, None, "create")
    scope_db = credit_db()
    if not await scope_db.has_live_resource_access(*access):
        yield None
        return
    yield LiveResourceAccessGuard(scope_db, *access)


async def _start_refusal(user_id: str, organization_id: str) -> RefusalReason | None:
    """Why the organization rollout refuses background memory work starting
    in *organization_id* (`background_start_refusal`), or "unreadable" when
    that can't be read. That is logged as an error, so Sentry files it: a
    rollout that stays unreadable would skip the organization's memory work
    every night."""
    try:
        return await background_start_refusal(user_id, organization_id, None)
    except Exception:
        logger.error(
            "Memory work for ...%s in %s skipped tonight: could not read whether "
            "its owner may start work there",
            user_id[-8:],
            organization_id,
            exc_info=True,
        )
        return "unreadable"
